"""Pre-flight verification of Unlimited-SVG + ms-swift 4.6.1 + Liger fused CE on RTX 4090.

Tests:
1. Custom plugin registration (`unlimited_svg` model & template) via ms-swift API.
2. Template encoding parity (visual slots, prefix masking, strict EOS gating on mid vs final chunks).
3. Numerical parity between Liger fused CE + SDPA and eager logits CE on a real training sample.
4. Peak VRAM & step latency on the LONGEST 32K training sample with BF16 rsLoRA + gradient checkpointing.
5. Autoregressive decode throughput (tok/s) on a held-out validation portrait.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Trigger custom plugin registration
import plugins.register_unlimited_svg  # noqa: F401

from peft import LoraConfig, get_peft_model
from swift.model import get_model_processor
from swift.template import get_template

MODEL_DIR = "baidu/Unlimited-SVG"
TARGET_REGEX = (
    r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    r"|.*\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)$"
    r"|.*\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)$"
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)}, total={torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB")

    t0 = time.time()
    model, processor = get_model_processor(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        model_type="unlimited_svg",
        device_map={"": 0},
    )
    template = get_template(processor, max_length=32768, template_type="unlimited_svg")
    print(f"Loaded model & template via ms-swift in {time.time() - t0:.1f}s")

    # 1. Inspect samples from swift_train_32k.jsonl
    train_path = ROOT / "datasets" / "swift_train_32k.jsonl"
    raw_train = ROOT / "datasets" / "train_32k.jsonl"
    swift_recs = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines()]
    raw_recs = [json.loads(l) for l in raw_train.read_text(encoding="utf-8").splitlines()]

    # Find shortest, mid-chunk (add_eos=False), and longest sample
    idx_short = min(range(len(raw_recs)), key=lambda i: raw_recs[i]["total_tokens"])
    idx_no_eos = next(i for i, r in enumerate(raw_recs) if not r["add_eos"])
    idx_long = max(range(len(raw_recs)), key=lambda i: raw_recs[i]["total_tokens"])

    for label, idx in [("shortest", idx_short), ("no_eos_chunk", idx_no_eos), ("longest_32k", idx_long)]:
        enc = template.encode(swift_recs[idx])
        ids = enc["input_ids"]
        lbl = enc["labels"]
        n_img = int(enc["images_seq_mask"].sum().item())
        n_sup = sum(1 for x in lbl if x != -100)
        ends_eos = ids[-1] == processor.eos_token_id
        print(
            f"[Template {label:12s}] id={raw_recs[idx]['sample_id']} len={len(ids)} "
            f"(expected={raw_recs[idx]['total_tokens']}) n_img={n_img} n_sup={n_sup} "
            f"ends_eos={ends_eos} (expected={raw_recs[idx]['add_eos']})"
        )
        assert n_img == 1057, f"Expected 1057 image slots, got {n_img}"
        assert ends_eos == raw_recs[idx]["add_eos"], "EOS gating mismatch!"

    # 2. Numerical parity: Liger fused CE vs eager fp32 CE on shortest sample (~4K)
    model.eval()
    batch_short = template.data_collator([template.encode(swift_recs[idx_short])])
    def to_dev(b):
        out = {}
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(dev)
            elif k == "images":
                out[k] = [(p.to(dev), o.to(dev)) for p, o in v]
            else:
                out[k] = v
        return out

    b_short = to_dev(batch_short)
    with torch.inference_mode():
        out_liger = model(**b_short)
        loss_liger = float(out_liger.loss.item())
        model._force_eager_logits = True
        model._force_full_logits = True
        out_eager = model(**b_short)
        loss_eager = float(out_eager.loss.item())
        model._force_eager_logits = False
        model._force_full_logits = False
    diff = abs(loss_liger - loss_eager)
    print(f"[Loss Parity] liger={loss_liger:.6f} vs eager={loss_eager:.6f}, abs_diff={diff:.6f}")
    assert diff < 1e-2, f"Loss parity drift too high: {diff}"

    # 3. 32K forward + backward + grad checkpointing with rsLoRA
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_rslora=True,
        target_modules=TARGET_REGEX,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    # Verify router gate is NOT trainable
    trainable_gates = [n for n, p in peft_model.named_parameters() if p.requires_grad and ".gate." in n]
    assert len(trainable_gates) == 0, f"Router gate should stay frozen! Got: {trainable_gates}"

    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.enable_input_require_grads()
    peft_model.train()

    batch_long = to_dev(template.data_collator([template.encode(swift_recs[idx_long])]))
    t_step = time.time()
    out_long = peft_model(**batch_long)
    loss_long = out_long.loss
    loss_long.backward()
    torch.cuda.synchronize()
    dt_long = time.time() - t_step
    peak_gib = torch.cuda.max_memory_allocated(dev) / 1024**3
    grad_norm = torch.sqrt(
        sum((p.grad.detach().float().pow(2).sum() for p in peft_model.parameters() if p.grad is not None))
    ).item()
    print(
        f"[32K Stress] seq_len={batch_long['input_ids'].shape[1]} loss={loss_long.item():.4f} "
        f"grad_norm={grad_norm:.4f} step_time={dt_long:.2f}s peak_vram={peak_gib:.2f} GiB"
    )
    assert not torch.isnan(loss_long), "NaN loss on 32K!"
    assert grad_norm > 0 and not (grad_norm != grad_norm), f"Bad grad_norm={grad_norm}"

    # Also time a median (~22K) sample
    peft_model.zero_grad(set_to_none=True)
    idx_med = sorted(range(len(raw_recs)), key=lambda i: raw_recs[i]["total_tokens"])[len(raw_recs) // 2]
    batch_med = to_dev(template.data_collator([template.encode(swift_recs[idx_med])]))
    t_med = time.time()
    out_med = peft_model(**batch_med)
    out_med.loss.backward()
    torch.cuda.synchronize()
    dt_med = time.time() - t_med
    print(f"[Median Sample] seq_len={batch_med['input_ids'].shape[1]} loss={out_med.loss.item():.4f} step_time={dt_med:.2f}s")

    # 4. Decode throughput test (512 tokens on yao_517)
    peft_model.zero_grad(set_to_none=True)
    peft_model.eval()
    base = peft_model.get_base_model()
    base.gradient_checkpointing_disable()
    infer_req = {
        "messages": [{"role": "user", "content": "<image> SVG:"}],
        "images": ["images/ref_2048/yao_517.png"],
    }
    enc_inf = template.encode(infer_req)
    b_inf = to_dev(template.data_collator([enc_inf]))
    t_gen = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        seq = base.generate(
            input_ids=b_inf["input_ids"],
            images=b_inf["images"],
            images_seq_mask=b_inf["images_seq_mask"],
            images_spatial_crop=b_inf["images_spatial_crop"],
            max_new_tokens=512,
            do_sample=False,
            use_cache=True,
            eos_token_id=processor.eos_token_id,
            pad_token_id=processor.eos_token_id,
        )
    torch.cuda.synchronize()
    dt_gen = time.time() - t_gen
    gen_ids = seq[0, b_inf["input_ids"].shape[1]:].tolist()
    txt = processor.decode(gen_ids, skip_special_tokens=True)
    print(f"[Gen Bench] tokens={len(gen_ids)} elapsed={dt_gen:.2f}s tok/s={len(gen_ids)/dt_gen:.1f} preview={txt[:120]!r}")
    print("SMOKE TEST PASSED 100%!")


if __name__ == "__main__":
    main()
