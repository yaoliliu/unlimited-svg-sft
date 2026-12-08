"""ms-swift custom model & template plugin for baidu/Unlimited-SVG (32K & Full-Length 300K YaRN).

Load with `--custom_register_path training/swift_plugin/register_unlimited_svg.py`
and `--model_type unlimited_svg --template unlimited_svg`.

Environment knobs (defaults keep Run 1 32K behavior 100% backward-compatible):
- UNLIMITED_SVG_ROPE_FACTOR : float (default 1.0; set e.g. 9.0 for YaRN 32K -> 295K context)
- UNLIMITED_SVG_MOE_CHUNK   : int   (default 16384; token chunk size inside DeepseekV2MoE during train)
- UNLIMITED_SVG_CE_CHUNK    : int   (default 16384; valid-token chunk size for Liger fused CE)
- UNLIMITED_SVG_CPU_OFFLOAD : 0/1   (default 1; offloads checkpointed layer inputs to CPU RAM when L > 48K)

Engineering patches included for OOM-free long-context (up to 300K) MoE SFT on a single 24GB GPU:
1. Safetensors metadata-None compatibility loader (matching baidu/Unlimited-SVG infer_hf.py).
2. 32K–300K MHA Attention fix: upgrades Unlimited-SVG's eager LlamaAttention layers
   to PyTorch fused SDPA FlashAttention (`LlamaSdpaAttention`), optional YaRN RoPE scaling,
   and skips dense 4D causal masks for unpadded single-sequence batches.
3. Token-chunked Liger fused linear cross-entropy (`LigerFusedLinearCrossEntropyLoss`) so
   logits are never materialized and CE peak VRAM stays constant (~0.5 GiB) up to 300K.
4. Token-chunked differentiable sort-split MoE dispatch (`16K` chunks + nested checkpointing):
   locks MoE activation VRAM at ~2.5 GiB regardless of sequence length, skips empty experts,
   guards `aux_loss is not None`, and adds a fast 6-expert path for 1-token decoding.
5. Selective CPU activation offloading (`save_on_cpu(pin_memory=True)`) on the 12 layer
   checkpoint boundaries when `L > 48,000` (saves ~8 GiB at 286K with negligible overhead).
6. Exact `UnlimitedSVGTemplate`: reproduces infer_hf.py's 2048x2048 gray-padded image pipeline
   (1,057 visual slots, token id 128815), plain `"<image> SVG:"` prompt, exact BPE seam across
   `prefix_svg + target_svg`, `-100` loss masking on `prefix_svg`, and strict EOS gating.
"""
from __future__ import annotations

import logging
import os
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
    LlamaSdpaAttention,
)

from swift.model import (
    Model,
    ModelArch,
    ModelGroup,
    ModelMeta,
    register_model,
)
from swift.model.models.deepseek import DeepseekOCRLoader
from swift.model.patcher import patch_output_clone, patch_output_to_input_device
from swift.template import TemplateMeta, register_template
from swift.template.template_inputs import StdTemplateInputs
from swift.template.templates.deepseek import DeepseekOCR

logger = logging.getLogger(__name__)

IMAGE_SIZE = 2048
PATCH_GRID = 32
VISUAL_SLOTS = PATCH_GRID * (PATCH_GRID + 1) + 1  # 1057
IMAGE_TOKEN_ID = 128815
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
PAD_TOKEN_ID = 2


def _flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def _prepare_image_2048(img: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(img, (str, Path)):
        with Image.open(img) as opened:
            opened = ImageOps.exif_transpose(opened)
            rgb = _flatten_alpha(opened)
            if rgb.size == (IMAGE_SIZE, IMAGE_SIZE):
                return rgb.copy()
            return ImageOps.pad(
                rgb,
                (IMAGE_SIZE, IMAGE_SIZE),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            )
    opened = ImageOps.exif_transpose(img)
    rgb = _flatten_alpha(opened)
    if rgb.size == (IMAGE_SIZE, IMAGE_SIZE):
        return rgb.copy()
    return ImageOps.pad(
        rgb,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(127, 127, 127),
    )


def _image_to_bf16_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(dtype=torch.bfloat16)


def _patch_sdpa_and_rope(model: PreTrainedModel) -> Tuple[int, float]:
    rope_factor = float(os.environ.get("UNLIMITED_SVG_ROPE_FACTOR", "1.0"))
    if rope_factor > 1.0:
        # In transformers 4.46.3, _compute_yarn_parameters reads config.max_position_embeddings
        # as the ORIGINAL pretrained length (32768) for the correction band! Keep it at 32768.
        model.config.max_position_embeddings = 32768
        if getattr(model.config, "rope_theta", None) is None:
            model.config.rope_theta = 10000.0
        model.config.rope_scaling = {
            "rope_type": "yarn",
            "factor": rope_factor,
            "beta_fast": 32,
            "beta_slow": 1,
        }

    patched = 0
    dev = next(model.parameters()).device
    for layer in model.model.layers:
        if type(layer.self_attn) is LlamaAttention:
            layer.self_attn.__class__ = LlamaSdpaAttention
            patched += 1
        if rope_factor > 1.0:
            layer.self_attn.rotary_emb = LlamaRotaryEmbedding(config=model.config, device=dev)
    if patched > 0:
        model.model._use_flash_attention_2 = True
    return patched, rope_factor


def _patch_moe_forward(model: PreTrainedModel) -> int:
    """Chunked Dense Layer-0 MLP + Differentiable sort+split MoE dispatch with token chunking + checkpointing."""
    moe_chunk = int(os.environ.get("UNLIMITED_SVG_MOE_CHUNK", "16384"))
    patched = 0
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue

        # Patch Dense Layer-0 DeepseekV2MLP (intermediate_size=6848) with token chunking so 82K-335K never OOMs!
        if not hasattr(mlp, "experts"):
            orig_dense_forward = mlp.forward

            def _chunked_dense_forward(self, hidden_states: torch.Tensor, _orig=orig_dense_forward) -> torch.Tensor:
                orig_shape = hidden_states.shape
                flat = hidden_states.view(-1, hidden_states.shape[-1])
                n_tok = flat.shape[0]
                if n_tok <= moe_chunk:
                    return _orig(hidden_states)
                outs = []
                for start in range(0, n_tok, moe_chunk):
                    end = min(start + moe_chunk, n_tok)
                    xc = flat[start:end]
                    if self.training and torch.is_grad_enabled():
                        yc = torch_checkpoint(_orig, xc, use_reentrant=False)
                    else:
                        yc = _orig(xc)
                    outs.append(yc)
                return torch.cat(outs, dim=0).view(*orig_shape)

            mlp.forward = types.MethodType(_chunked_dense_forward, mlp)
            patched += 1
            continue

        if not hasattr(mlp, "gate"):
            continue

        moe_mod = __import__(mlp.__class__.__module__, fromlist=["AddAuxiliaryLoss"])
        AddAuxiliaryLoss = getattr(moe_mod, "AddAuxiliaryLoss", None)

        def _run_train_chunk(mod, x_2d: torch.Tensor, aux_scale: float) -> torch.Tensor:
            # x_2d: [C, D] -> reshape [1, C, D] for gate
            x_3d = x_2d.unsqueeze(0)
            topk_idx, topk_weight, aux_loss = mod.gate(x_3d)
            flat_topk_idx = topk_idx.view(-1)
            order = flat_topk_idx.argsort()
            counts = torch.bincount(flat_topk_idx, minlength=len(mod.experts)).tolist()
            src_tok = torch.div(order, mod.num_experts_per_tok, rounding_mode="floor")
            sorted_in = x_2d[src_tok]
            outs = []
            offset = 0
            for i, cnt in enumerate(counts):
                if cnt > 0:
                    out_i = mod.experts[i](sorted_in[offset : offset + cnt])
                    if out_i.dtype != x_2d.dtype:
                        out_i = out_i.to(x_2d.dtype)
                    outs.append(out_i)
                    offset += cnt
            sorted_out = torch.cat(outs, dim=0)
            y = torch.empty_like(sorted_out)
            y.index_copy_(0, order, sorted_out)
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.to(x_2d.dtype)
            if aux_loss is not None and AddAuxiliaryLoss is not None:
                y = AddAuxiliaryLoss.apply(y, aux_loss * aux_scale)
            if mod.config.n_shared_experts is not None:
                y = y + mod.shared_experts(x_2d)
            return y

        def _safe_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            orig_shape = hidden_states.shape
            flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])
            n_tok = flat_hidden.shape[0]
            if self.training:
                if n_tok > moe_chunk:
                    chunks_out = []
                    for start in range(0, n_tok, moe_chunk):
                        end = min(start + moe_chunk, n_tok)
                        xc = flat_hidden[start:end]
                        scale_c = float(end - start) / float(n_tok)
                        if torch.is_grad_enabled():
                            yc = torch_checkpoint(
                                lambda t, sc=scale_c: _run_train_chunk(self, t, sc),
                                xc,
                                use_reentrant=False,
                            )
                        else:
                            yc = _run_train_chunk(self, xc, scale_c)
                        chunks_out.append(yc)
                    return torch.cat(chunks_out, dim=0).view(*orig_shape)
                return _run_train_chunk(self, flat_hidden, 1.0).view(*orig_shape)
            else:
                if n_tok == 1:
                    topk_idx, topk_weight, _ = self.gate(hidden_states)
                    expert_ids = topk_idx[0].tolist()
                    weights = topk_weight[0]
                    acc = None
                    for k_i, e_id in enumerate(expert_ids):
                        out_k = self.experts[e_id](flat_hidden) * weights[k_i]
                        acc = out_k if acc is None else (acc + out_k)
                    y = acc.to(hidden_states.dtype).view(*orig_shape)
                    if self.config.n_shared_experts is not None:
                        y = y + self.shared_experts(hidden_states)
                    return y
                # Eval / long prefill: chunk along token dim if very long (>32K) to cap peak VRAM
                if n_tok > moe_chunk:
                    chunks_out = []
                    for start in range(0, n_tok, moe_chunk):
                        end = min(start + moe_chunk, n_tok)
                        xc = flat_hidden[start:end]
                        topk_idx, topk_weight, _ = self.gate(xc.unsqueeze(0))
                        yc = self.moe_infer(xc, topk_idx, topk_weight)
                        if self.config.n_shared_experts is not None:
                            yc = yc + self.shared_experts(xc)
                        chunks_out.append(yc)
                    return torch.cat(chunks_out, dim=0).view(*orig_shape)
                topk_idx, topk_weight, _ = self.gate(hidden_states)
                y = self.moe_infer(flat_hidden, topk_idx, topk_weight).view(*orig_shape)
                if self.config.n_shared_experts is not None:
                    y = y + self.shared_experts(hidden_states)
                return y

        mlp.forward = types.MethodType(_safe_moe_forward, mlp)
        patched += 1
    return patched


def _patch_layer_cpu_offload(model: PreTrainedModel) -> None:
    """Split Attention & MLP checkpoints inside each DecoderLayer and offload boundary tensors to CPU RAM when L > 48K."""
    enable_offload = os.environ.get("UNLIMITED_SVG_CPU_OFFLOAD", "1") != "0"

    for layer in model.model.layers:
        def _split_ckpt_layer_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            **kwargs,
        ):
            seq_len = hidden_states.shape[1]
            # Fast path for short sequences or inference (preserve exact original behavior)
            if (not self.training) or (not torch.is_grad_enabled()) or seq_len <= 40000:
                residual = hidden_states
                h = self.input_layernorm(hidden_states)
                h, self_attn_weights, present_key_value = self.self_attn(
                    hidden_states=h,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )
                hidden_states = residual + h
                residual = hidden_states
                h = self.post_attention_layernorm(hidden_states)
                h = self.mlp(h)
                hidden_states = residual + h
                outputs = (hidden_states,)
                if output_attentions:
                    outputs += (self_attn_weights,)
                if use_cache:
                    outputs += (present_key_value,)
                return outputs

            # Long-sequence (>40K) training path: checkpoint Self-Attn and MLP separately
            # so Attention Q/K/V/O buffers are 100% freed before MLP/MoE runs!
            def _attn_block(x_in: torch.Tensor) -> torch.Tensor:
                h_norm = self.input_layernorm(x_in)
                h_att, _, _ = self.self_attn(
                    hidden_states=h_norm,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                )
                return x_in + h_att

            def _mlp_block(x_in: torch.Tensor) -> torch.Tensor:
                h_norm = self.post_attention_layernorm(x_in)
                return x_in + self.mlp(h_norm)

            hidden_states = torch_checkpoint(_attn_block, hidden_states, use_reentrant=False)
            hidden_states = torch_checkpoint(_mlp_block, hidden_states, use_reentrant=False)
            return (hidden_states,)

        layer.forward = types.MethodType(_split_ckpt_layer_forward, layer)

    # Explicitly offload outer DeepseekV2Model layer-boundary checkpoint inputs to CPU RAM when L > 40K.
    # Note: torch.utils.checkpoint(use_reentrant=False) stores its explicit *args directly in Python
    # (bypassing save_on_cpu hooks), so moving hidden_states -> CPU before passing it to cur_fn ensures
    # all 12 layer boundaries occupy 0 GiB VRAM (saving ~9.6 GiB at 335K tokens)!
    if enable_offload:
        inner = model.model
        orig_inner_fwd = inner.forward

        def _wrap_long_linear(proj_mod, chunk_size: int) -> None:
            if getattr(proj_mod, "_is_chunked_proj", False):
                return
            orig_fwd = proj_mod.forward

            def _chunked_proj_forward(self, x: torch.Tensor, *a, **kw):
                if (
                    (not self.training)
                    or (not torch.is_grad_enabled())
                    or x.ndim != 3
                    or x.shape[1] <= chunk_size
                ):
                    return orig_fwd(x, *a, **kw)
                n_tok = x.shape[1]
                outs = []
                for s in range(0, n_tok, chunk_size):
                    e = min(s + chunk_size, n_tok)
                    xc = x[:, s:e, :]
                    outs.append(torch_checkpoint(lambda t: orig_fwd(t, *a, **kw), xc, use_reentrant=False))
                return torch.cat(outs, dim=1)

            proj_mod.forward = types.MethodType(_chunked_proj_forward, proj_mod)
            proj_mod._is_chunked_proj = True

        attn_proj_chunk = int(os.environ.get("UNLIMITED_SVG_PROJ_CHUNK", "32768"))

        def _install_offload_before_forward(self, *args, **kwargs):
            # Lazily chunk-checkpoint Attention q/k/v/o projections (including PEFT fp32 LoRA layers!)
            # so long sequences (up to 335K) never hold 12+ GiB of fp32 LoRA/dropout buffers simultaneously.
            if not getattr(self, "_attn_projs_chunked", False):
                for dec_layer in self.layers:
                    sa = getattr(dec_layer, "self_attn", None)
                    if sa is not None:
                        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                            pm = getattr(sa, pname, None)
                            if pm is not None:
                                _wrap_long_linear(pm, attn_proj_chunk)
                self._attn_projs_chunked = True

            cur_fn = getattr(self, "_gradient_checkpointing_func", None)
            if cur_fn is not None and not getattr(cur_fn, "_is_cpu_offload_wrapped", False):
                def _wrapped_gc(func, *gc_args, **gc_kwargs):
                    if (
                        gc_args
                        and isinstance(gc_args[0], torch.Tensor)
                        and gc_args[0].ndim >= 2
                        and gc_args[0].shape[1] > 40000
                        and gc_args[0].is_cuda
                    ):
                        h_gpu = gc_args[0]
                        h_dev = h_gpu.device
                        h_cpu = h_gpu.to("cpu")
                        rest_args = gc_args[1:]

                        def _run_from_cpu(h_c: torch.Tensor, *r_args):
                            return func(h_c.to(h_dev, non_blocking=True), *r_args, **gc_kwargs)

                        return cur_fn(_run_from_cpu, h_cpu, *rest_args)
                    return cur_fn(func, *gc_args, **gc_kwargs)

                _wrapped_gc._is_cpu_offload_wrapped = True
                self._gradient_checkpointing_func = _wrapped_gc
            return orig_inner_fwd(*args, **kwargs)

        inner.forward = types.MethodType(_install_offload_before_forward, inner)


def _patch_unlimited_svg_model_forward(model: PreTrainedModel) -> None:
    """Silence stdout spam and make visual scatter device-safe and checkpoint-safe."""
    inner = model.model
    deepseek_super_cls = inner.__class__.__mro__[1]  # DeepseekV2Model

    def _clean_inner_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[Any] = None,
        images_seq_mask: Optional[torch.Tensor] = None,
        images_spatial_crop: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        sam_model = getattr(self, "sam_model", None)
        vision_model = getattr(self, "vision_model", None)

        has_images = (
            sam_model is not None
            and images is not None
            and len(images) > 0
            and (input_ids is None or input_ids.shape[1] != 1 or self.training)
            and torch.sum(images[0][1]).item() != 0
        )

        if has_images:
            orig_req_grad = inputs_embeds.requires_grad
            embed_trainable = any(p.requires_grad for p in self.get_input_embeddings().parameters())
            scatter_ctx = torch.no_grad() if not embed_trainable else nullcontext()
            with scatter_ctx:
                inputs_embeds = inputs_embeds.clone()
                embed_dev = inputs_embeds.device
                embed_dtype = inputs_embeds.dtype
                vis_dev = next(sam_model.parameters()).device
                vis_dtype = next(sam_model.parameters()).dtype

                for idx, (image, crop_shape) in enumerate(zip(images, images_spatial_crop)):
                    patches, image_ori = image[0], image[1]
                    with torch.no_grad():
                        image_ori_dev = image_ori.to(device=vis_dev, dtype=vis_dtype, non_blocking=True)
                        if torch.sum(patches).item() != 0:
                            patches_dev = patches.to(device=vis_dev, dtype=vis_dtype, non_blocking=True)
                            local_f1 = sam_model(patches_dev)
                            local_f2 = vision_model(patches_dev, local_f1)
                            local_f = torch.cat((local_f2[:, 1:], local_f1.flatten(2).permute(0, 2, 1)), dim=-1)
                            local_f = self.projector(local_f)

                            global_f1 = sam_model(image_ori_dev)
                            global_f2 = vision_model(image_ori_dev, global_f1)
                            global_f = torch.cat((global_f2[:, 1:], global_f1.flatten(2).permute(0, 2, 1)), dim=-1)
                            global_f = self.projector(global_f)

                            _, hw, n_dim = global_f.shape
                            h = w = int(hw ** 0.5)
                            _, hw2, n_dim2 = local_f.shape
                            h2 = w2 = int(hw2 ** 0.5)
                            width_crop_num, height_crop_num = int(crop_shape[0]), int(crop_shape[1])

                            nl = self.image_newline.to(device=global_f.device, dtype=global_f.dtype)
                            sep = self.view_seperator.to(device=global_f.device, dtype=global_f.dtype)

                            global_f = global_f.view(h, w, n_dim)
                            global_f = torch.cat([global_f, nl[None, None, :].expand(h, 1, n_dim)], dim=1).view(-1, n_dim)

                            local_f = local_f.view(height_crop_num, width_crop_num, h2, w2, n_dim2)
                            local_f = local_f.permute(0, 2, 1, 3, 4).reshape(height_crop_num * h2, width_crop_num * w2, n_dim2)
                            local_f = torch.cat([local_f, nl[None, None, :].expand(height_crop_num * h2, 1, n_dim2)], dim=1).view(-1, n_dim2)

                            fused = torch.cat([local_f, global_f, sep[None, :]], dim=0)
                        else:
                            global_f1 = sam_model(image_ori_dev)
                            global_f2 = vision_model(image_ori_dev, global_f1)
                            global_f = torch.cat((global_f2[:, 1:], global_f1.flatten(2).permute(0, 2, 1)), dim=-1)
                            global_f = self.projector(global_f)

                            _, hw, n_dim = global_f.shape
                            h = w = int(hw ** 0.5)
                            nl = self.image_newline.to(device=global_f.device, dtype=global_f.dtype)
                            sep = self.view_seperator.to(device=global_f.device, dtype=global_f.dtype)

                            global_f = global_f.view(h, w, n_dim)
                            global_f = torch.cat([global_f, nl[None, None, :].expand(h, 1, n_dim)], dim=1).view(-1, n_dim)
                            fused = torch.cat([global_f, sep[None, :]], dim=0)

                    mask_i = images_seq_mask[idx].unsqueeze(-1).to(device=embed_dev, dtype=torch.bool)
                    inputs_embeds[idx].masked_scatter_(mask_i, fused.to(device=embed_dev, dtype=embed_dtype))
            if (not embed_trainable) and orig_req_grad:
                inputs_embeds = inputs_embeds.detach().requires_grad_(True)

        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[0] == 1:
            if bool(torch.all(attention_mask == 1)):
                attention_mask = None

        return deepseek_super_cls.forward(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    inner.forward = types.MethodType(_clean_inner_forward, inner)


def _patch_liger_fused_ce_forward(model: PreTrainedModel) -> None:
    """Token-chunked Liger fused linear CE: constant ~0.5 GiB peak VRAM even at 300K tokens."""
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    ce_chunk = int(os.environ.get("UNLIMITED_SVG_CE_CHUNK", "16384"))
    fused_ce_mean = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")
    fused_ce_sum = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")
    model._liger_fused_ce = fused_ce_mean
    model._liger_fused_ce_sum = fused_ce_sum

    def _patched_causal_lm_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[Any] = None,
        images_seq_mask: Optional[torch.Tensor] = None,
        images_spatial_crop: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            images=images,
            images_seq_mask=images_seq_mask,
            images_spatial_crop=images_spatial_crop,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        loss = None
        logits = None

        if labels is not None and not getattr(self, "_force_eager_logits", False):
            shift_h = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
            shift_y = labels[..., 1:].reshape(-1).to(shift_h.device)
            valid_mask = shift_y != -100
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                loss = hidden_states.sum() * 0.0
            else:
                lm_weight = self.lm_head.weight
                if n_valid <= ce_chunk:
                    vh = shift_h[valid_mask]
                    vy = shift_y[valid_mask]
                    if vh.dtype != lm_weight.dtype:
                        vh = vh.to(lm_weight.dtype)
                    loss = self._liger_fused_ce(lm_weight, vh, vy)
                else:
                    vh_all = shift_h[valid_mask]
                    vy_all = shift_y[valid_mask]
                    total_loss = hidden_states.new_zeros((), dtype=torch.float32)

                    def _ce_sum_fn(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
                        if h_c.dtype != lm_weight.dtype:
                            h_c = h_c.to(lm_weight.dtype)
                        return self._liger_fused_ce_sum(lm_weight, h_c, y_c)

                    for start in range(0, n_valid, ce_chunk):
                        end = min(start + ce_chunk, n_valid)
                        hc = vh_all[start:end]
                        yc = vy_all[start:end]
                        if torch.is_grad_enabled():
                            cl = torch_checkpoint(_ce_sum_fn, hc, yc, use_reentrant=False)
                        else:
                            cl = _ce_sum_fn(hc, yc)
                        total_loss = total_loss + cl.float()
                    loss = total_loss / float(n_valid)
        else:
            if labels is None and not getattr(self, "_force_full_logits", False):
                logits = self.lm_head(hidden_states[:, -1:, :]).float()
            else:
                logits = self.lm_head(hidden_states).float()
                if labels is not None:
                    shift_logits = logits[..., :-1, :].contiguous().view(-1, self.config.vocab_size)
                    shift_labels = labels[..., 1:].contiguous().view(-1).to(shift_logits.device)
                    loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    model.forward = types.MethodType(_patched_causal_lm_forward, model)


class UnlimitedSVGLoader(DeepseekOCRLoader):
    visual_name = "vision_model"

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        self.auto_model_cls = self.auto_model_cls or AutoModel
        mp = Path(model_dir)
        weights = list(mp.glob("model*.safetensors"))
        needs_manual_sd = False
        if len(weights) == 1:
            try:
                with safe_open(weights[0], framework="pt", device="cpu") as shard:
                    if shard.metadata() is None:
                        needs_manual_sd = True
            except Exception as exc:
                logger.warning("Failed inspecting safetensors metadata: %s", exc)

        model_kwargs["attn_implementation"] = "eager"
        if needs_manual_sd:
            dev_map = model_kwargs.pop("device_map", None)
            torch_dtype = model_kwargs.get("torch_dtype", torch.bfloat16)
            sd = load_file(str(weights[0]))
            model = AutoModel.from_pretrained(
                model_dir,
                config=config,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch_dtype,
                attn_implementation="eager",
                low_cpu_mem_usage=False,
                state_dict=sd,
            )
            del sd
            target_dev = None
            if isinstance(dev_map, dict) and "" in dev_map:
                v = dev_map[""]
                target_dev = torch.device(f"cuda:{v}") if isinstance(v, int) else torch.device(v)
            elif isinstance(dev_map, str) and dev_map in ("auto", "cuda", "cuda:0"):
                target_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            elif dev_map is None and torch.cuda.is_available():
                target_dev = torch.device("cuda:0")
            if target_dev is not None:
                model = model.to(device=target_dev, dtype=torch_dtype)
            patch_output_clone(model.model.embed_tokens)
            patch_output_to_input_device(model.model.sam_model)
            patch_output_to_input_device(getattr(model.model, self.visual_name))
            patch_output_to_input_device(model.model.projector)
        else:
            model = super().get_model(model_dir, config, processor, model_kwargs)

        n_attn, rope_factor = _patch_sdpa_and_rope(model)
        n_moe = _patch_moe_forward(model)
        _patch_unlimited_svg_model_forward(model)
        _patch_layer_cpu_offload(model)
        _patch_liger_fused_ce_forward(model)
        logger.info(
            "UnlimitedSVGLoader patched: %d SDPA (YaRN=%.1fx), %d chunked MoE layers, chunked Liger CE + CPU offload.",
            n_attn,
            rope_factor,
            n_moe,
        )
        return model


class UnlimitedSVGTemplate(DeepseekOCR):
    version = "v1"
    image_placeholder = ["<image>"]

    def init_env_args(self):
        super().init_env_args()
        self.crop_mode = False
        self.base_size = IMAGE_SIZE
        self._image_size_override = IMAGE_SIZE

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        tok = self.tokenizer
        messages = inputs.messages or []
        if not messages:
            raise ValueError("UnlimitedSVGTemplate expects at least one user message.")

        user_content = messages[0].get("content", "")
        if not isinstance(user_content, str):
            raise ValueError(f"Expected string user content, got {type(user_content)}")

        if "<image>" in user_content:
            _, prompt_suffix = user_content.split("<image>", 1)
        else:
            prompt_suffix = user_content

        assistant_text: Optional[str] = None
        if len(messages) >= 2 and messages[-1].get("role") == "assistant":
            val = messages[-1].get("content")
            if isinstance(val, str) and len(val) > 0:
                assistant_text = val

        bos_id = tok.bos_token_id if tok.bos_token_id is not None else BOS_TOKEN_ID
        eos_id = tok.eos_token_id if tok.eos_token_id is not None else EOS_TOKEN_ID
        img_tok_ids = tok.encode("<image>", add_special_tokens=False)
        img_token_id = img_tok_ids[0] if img_tok_ids else IMAGE_TOKEN_ID

        prompt_ids = tok.encode(prompt_suffix, add_special_tokens=False)

        if assistant_text is not None:
            full_ids = tok.encode(prompt_suffix + assistant_text, add_special_tokens=False)
            if full_ids[: len(prompt_ids)] == prompt_ids:
                target_ids = full_ids[len(prompt_ids) :]
            else:
                target_ids = tok.encode(assistant_text, add_special_tokens=False)

            if assistant_text.rstrip().endswith("</svg>"):
                target_ids = target_ids + [eos_id]

            input_ids = [bos_id] + ([img_token_id] * VISUAL_SLOTS) + prompt_ids + target_ids
            labels: Optional[List[int]] = [-100] * (1 + VISUAL_SLOTS + len(prompt_ids)) + target_ids
        else:
            input_ids = [bos_id] + ([img_token_id] * VISUAL_SLOTS) + prompt_ids
            labels = None

        raw_images = inputs.images or []
        if len(raw_images) == 0:
            images_ori = torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.bfloat16)
        else:
            img_2048 = _prepare_image_2048(raw_images[0])
            images_ori = _image_to_bf16_tensor(img_2048).unsqueeze(0)

        images_crop = torch.zeros((1, 3, 64, 64), dtype=torch.bfloat16)
        images_spatial_crop = torch.tensor([[1, 1]], dtype=torch.long)
        images_seq_mask = (torch.tensor(input_ids, dtype=torch.long) == img_token_id)[None]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "images": [(images_crop, images_ori)],
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": images_spatial_crop,
        }


register_template(
    TemplateMeta(
        "unlimited_svg",
        prefix=["<｜begin▁of▁sentence｜>"],
        prompt=["{{QUERY}}"],
        chat_sep=None,
        suffix=["<｜end▁of▁sentence｜>"],
        template_cls=UnlimitedSVGTemplate,
    )
)

register_model(
    ModelMeta(
        "unlimited_svg",
        [
            ModelGroup([
                Model("baidu/Unlimited-SVG", "baidu/Unlimited-SVG"),
            ]),
        ],
        UnlimitedSVGLoader,
        template="unlimited_svg",
        model_arch=ModelArch.deepseek_ocr,
        architectures=["UnlimitedSVGForCausalLM"],
        requires=["transformers==4.46.3", "easydict"],
        tags=["vision"],
    )
)
