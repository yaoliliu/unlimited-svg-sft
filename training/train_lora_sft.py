"""LoRA Supervised Fine-Tuning script tailored specifically for baidu/Unlimited-SVG on a single 24GB GPU (e.g. RTX 4090).

Includes 3 critical 32K-context memory optimizations verified against modeling_unlimitedsvg.py & modeling_deepseekv2.py:
1. Swaps LlamaAttention (eager, 43GB @ 32K) -> LlamaSdpaAttention (PyTorch 2.6 fused FlashAttention-2 SDPA, O(L) VRAM).
2. Sets `model.model._use_flash_attention_2 = True` for unpadded batch_size=1 so DeepseekV2Model skips building
   the dense [1, 1, 32768, 32768] 4D causal mask and lets SDPA run its fast `is_causal=True` kernel.
3. Chunked Cross-Entropy Loss (default 2,048 supervised tokens/chunk via gradient checkpointing) instead of
   materializing [1, 32768, 129280] fp32 logits (which alone takes ~34GB forward+backward).

Expected peak VRAM @ 32,768 tokens (BF16, batch_size=1, LoRA r=32): ~13-16 GB on RTX 4090 (24 GB).

Example usage on GPU-Node:
    CUDA_VISIBLE_DEVICES=0 .venv-svg-hf/bin/python training/train_lora_sft.py \
      --model-path /path/to/baidu/Unlimited-SVG \
      --dataset-root ~/unlimited-svg-portrait-sft \
      --train-jsonl datasets/train_32k.jsonl \
      --val-jsonl datasets/val_32k.jsonl \
      --output-dir checkpoints/unlimited-svg-portraits-lora \
      --max-seq-len 32768 \
      --epochs 3 --grad-accum 8 --lr 1e-4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaSdpaAttention

from dataset_loader import UnlimitedSVGDataCollator, UnlimitedSVGPortraitDataset


def patch_sdpa_attention_for_32k(model) -> int:
    """Upgrade Unlimited-SVG's MHA LlamaAttention layers in-place to PyTorch fused SDPA FlashAttention."""
    patched = 0
    for layer in model.model.layers:
        if type(layer.self_attn) is LlamaAttention:
            layer.self_attn.__class__ = LlamaSdpaAttention
            patched += 1
    if patched > 0:
        # Skip constructing dense [B, 1, L, L] 4D causal mask in DeepseekV2Model.forward;
        # for unpadded batch_size=1, LlamaSdpaAttention automatically uses is_causal=True when mask is None.
        model.model._use_flash_attention_2 = True
    return patched


def load_unlimited_svg_model(model_path: str, device: torch.device, enable_sdpa: bool = True):
    """Load baidu/Unlimited-SVG with the safetensors metadata workaround from infer_hf.py."""
    mp = Path(model_path)
    options = {"low_cpu_mem_usage": True}
    weights = list(mp.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            if shard.metadata() is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **options,
    )
    if enable_sdpa:
        n = patch_sdpa_attention_for_32k(model)
        print(f"Patched {n} LlamaAttention layers -> LlamaSdpaAttention (fused SDPA FlashAttention).")

    # modeling_unlimitedsvg.py runs sam_model / vision_model / projector inside torch.no_grad(),
    # so freezing all base weights keeps optimizer state tiny (~0.3 GB for LoRA).
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)
    return model, tokenizer


def attach_lora(model, r: int = 32, alpha: int = 64, dropout: float = 0.05, include_routed_experts: bool = False):
    from peft import LoraConfig, get_peft_model

    if include_routed_experts:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        # Focus LoRA capacity on attention + dense layer 0 + shared experts across all MoE layers.
        target_modules = (
            r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
            r"|.*\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)$"
            r"|.*\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)$"
        )

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {
        "input_ids": batch["input_ids"].to(device, non_blocking=True),
        "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        "labels": batch["labels"].to(device, non_blocking=True),
        "images": [
            (patches.to(device, non_blocking=True), ori.to(device, non_blocking=True))
            for patches, ori in batch["images"]
        ],
        "images_seq_mask": batch["images_seq_mask"].to(device, non_blocking=True),
        "images_spatial_crop": batch["images_spatial_crop"],
    }


def chunked_lm_head_loss(
    model,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, int]:
    """Compute exact CausalLM cross-entropy without materializing [B, 32768, 129280] fp32 logits."""
    # Shift so hidden_states[:, :-1] predicts labels[:, 1:]
    shift_h = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
    shift_y = labels[..., 1:].reshape(-1)
    valid_mask = shift_y != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return hidden_states.sum() * 0.0, 0

    valid_h = shift_h[valid_mask]
    valid_y = shift_y[valid_mask]

    # Locate lm_head through PEFT wrapper if wrapped
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.lm_head

    def _chunk_sum_loss(h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
        logits = lm_head(h_chunk).float()
        return F.cross_entropy(logits, y_chunk, reduction="sum")

    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        hc = valid_h[start:end]
        yc = valid_y[start:end]
        if torch.is_grad_enabled():
            chunk_loss = checkpoint(_chunk_sum_loss, hc, yc, use_reentrant=False)
        else:
            chunk_loss = _chunk_sum_loss(hc, yc)
        total_loss = total_loss + chunk_loss

    return total_loss / n_valid, n_valid


def forward_loss(model, batch: dict, loss_chunk_size: int = 2048) -> tuple[torch.Tensor, int]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    # For batch_size == 1 without padding, pass attention_mask=None so SDPA uses fast is_causal=True kernel.
    attn_mask = batch["attention_mask"]
    if attn_mask.shape[0] == 1 and bool(torch.all(attn_mask == 1)):
        attn_mask = None

    outputs = base.model(
        input_ids=batch["input_ids"],
        attention_mask=attn_mask,
        use_cache=False,
        images=batch["images"],
        images_seq_mask=batch["images_seq_mask"],
        images_spatial_crop=batch["images_spatial_crop"],
        return_dict=True,
    )
    hidden_states = outputs[0]
    return chunked_lm_head_loss(model, hidden_states, batch["labels"], chunk_size=loss_chunk_size)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, loss_chunk_size: int = 2048) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, sup_tokens = forward_loss(model, batch, loss_chunk_size=loss_chunk_size)
        if sup_tokens > 0:
            total_loss += float(loss.item()) * sup_tokens
            total_tokens += sup_tokens
    model.train()
    mean_loss = total_loss / max(1, total_tokens)
    return {"val_loss": mean_loss, "val_ppl": math.exp(min(mean_loss, 20.0)), "val_tokens": total_tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Local snapshot dir or HF id for baidu/Unlimited-SVG")
    parser.add_argument("--dataset-root", required=True, help="Path to unlimited-svg-portrait-sft directory")
    parser.add_argument("--train-jsonl", default="datasets/train_32k.jsonl")
    parser.add_argument("--val-jsonl", default="datasets/val_32k.jsonl")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional filter: full_portrait process_progressive process_continuation")
    parser.add_argument("--output-dir", default="checkpoints/unlimited-svg-lora")
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--loss-chunk-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--include-routed-experts", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.batch_size != 1:
        print("Warning: batch_size=1 is strongly recommended on 24GB GPUs at 32K sequence length.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_unlimited_svg_model(args.model_path, device, enable_sdpa=True)
    if args.gradient_checkpointing:
        model.model.gradient_checkpointing = True
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model = attach_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        include_routed_experts=args.include_routed_experts,
    )

    ds_root = Path(args.dataset_root)
    train_ds = UnlimitedSVGPortraitDataset(
        ds_root / args.train_jsonl, ds_root, tokenizer, max_seq_len=args.max_seq_len, task_filter=args.tasks
    )
    val_ds = UnlimitedSVGPortraitDataset(
        ds_root / args.val_jsonl, ds_root, tokenizer, max_seq_len=args.max_seq_len, task_filter=args.tasks
    )
    collator = UnlimitedSVGDataCollator()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collator, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collator, pin_memory=True
    )
    print(f"Loaded train={len(train_ds)} samples, val={len(val_ds)} samples (max_seq_len={args.max_seq_len})")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * args.warmup_ratio)), num_training_steps=total_steps
    )

    best_val = float("inf")
    global_step = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        accum_count = 0
        t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, 1):
            batch = move_batch_to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, sup_tokens = forward_loss(model, batch, loss_chunk_size=args.loss_chunk_size)
                scaled = loss / args.grad_accum
            if sup_tokens > 0:
                scaled.backward()
                running_loss += float(loss.item())
                accum_count += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == total_steps:
                    avg_l = running_loss / max(1, accum_count)
                    lr_now = scheduler.get_last_lr()[0]
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"epoch={epoch} step={global_step}/{total_steps} loss={avg_l:.4f} "
                        f"lr={lr_now:.2e} peak_vram={peak_gb:.2f}GB ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                running_loss = 0.0
                accum_count = 0

        val_metrics = evaluate(model, val_loader, device, loss_chunk_size=args.loss_chunk_size)
        val_metrics["epoch"] = epoch
        val_metrics["step"] = global_step
        history.append(val_metrics)
        print(f"[VAL] epoch={epoch} loss={val_metrics['val_loss']:.4f} ppl={val_metrics['val_ppl']:.3f}", flush=True)

        ckpt_dir = out_dir / f"epoch-{epoch}"
        model.save_pretrained(ckpt_dir)
        if val_metrics["val_loss"] < best_val:
            best_val = val_metrics["val_loss"]
            model.save_pretrained(out_dir / "best")

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done. Best val_loss={best_val:.4f} saved at {out_dir / 'best'}")


if __name__ == "__main__":
    main()
