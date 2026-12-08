"""End-to-End Orchestrator for Full-Length Native Semantic v2 Fine-Tuning (up to 335K tokens on a single 24GB GPU).

Stages:
  0. Epoch 0 Baseline Validation on full-length held-out val set + pure greedy SVG generation
  1. Continuous multi-epoch `swift sft` MoE LoRA fine-tuning (YaRN RoPE + 16K chunked MoE/Dense/CE + CPU boundary offload)
  2. Per-epoch validation (token-weighted Val Loss, MoE routing entropy, unified 256K greedy generation with exact-loop fuse)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TARGET_REGEX = (
    r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    r"|.*\.layers\.0\.mlp\.(gate_proj|up_proj|down_proj)$"
    r"|.*\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)$"
)
DEFAULT_VAL_PORTRAITS = ["yao_517", "mengya_830", "xuance_728", "aoyin_495"]


def write_status(run_dir: Path, stage: str, message: str, extra: dict | None = None) -> None:
    payload = {
        "stage": stage,
        "message": message,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
    }
    if extra:
        payload.update(extra)
    tmp = run_dir / "pipeline_status.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, run_dir / "pipeline_status.json")


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], log_file: Path) -> None:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Command exited with code {rc}: {' '.join(cmd)}")


def discover_epoch_checkpoints(run_dir: Path) -> list[tuple[int, int, Path]]:
    ckpts = []
    for p in run_dir.glob("checkpoint-*"):
        if not p.is_dir():
            continue
        try:
            step = int(p.name.split("-")[-1])
        except ValueError:
            continue
        ckpts.append((step, p))
    ckpts.sort(key=lambda x: x[0])
    return [(idx, step, p) for idx, (step, p) in enumerate(ckpts, start=1)]


def is_eval_complete(summary_path: Path, expected_portraits: int) -> bool:
    if not summary_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return len(data.get("generations", [])) >= expected_portraits
    except Exception:
        return False


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("UNLIMITED_SVG_MODEL", "baidu/Unlimited-SVG"))
    ap.add_argument("--data-dir", default=str(repo_root / "data"), help="Directory prepared by data_prep/prepare_from_hf.py")
    ap.add_argument("--output-dir", default=str(repo_root / "runs" / "ms_swift_v2_full_5ep"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=8)
    ap.add_argument("--lr", default="2.5e-5")
    ap.add_argument("--lorap-lr-ratio", default="2.0")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=350000)
    ap.add_argument("--max-new-tokens", type=int, default=262144)
    ap.add_argument("--rope-factor", default="10.5")
    ap.add_argument("--portraits", nargs="+", default=DEFAULT_VAL_PORTRAITS)
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    swift_bin = shutil.which("swift") or str(Path(sys.executable).parent / "swift")
    data_dir = Path(args.data_dir).resolve()
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "pipeline.log"

    train_jsonl = data_dir / "swift_ready" / "unlimited_svg_train.jsonl"
    val_jsonl = data_dir / "swift_ready" / "unlimited_svg_validation.jsonl"
    raw_val_jsonl = data_dir / "v2_full_val.jsonl"

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "UNLIMITED_SVG_ROPE_FACTOR": str(args.rope_factor),
        "UNLIMITED_SVG_MOE_CHUNK": "16384",
        "UNLIMITED_SVG_CE_CHUNK": "16384",
        "UNLIMITED_SVG_PROJ_CHUNK": "16384",
        "UNLIMITED_SVG_CPU_OFFLOAD": "1",
        "PYTHONUNBUFFERED": "1",
    })

    portrait_budgets = [f"{p}:{args.max_new_tokens}" for p in args.portraits]

    run_meta = {
        "run_name": run_dir.name,
        "framework": "ms-swift + Liger Kernel + PEFT",
        "model": f"{args.model_dir} + YaRN {args.rope_factor}x RoPE",
        "tuner": f"BF16 rsLoRA (r={args.lora_rank}, alpha={args.lora_alpha}, dropout=0.05) + LoRA+ ({args.lorap_lr_ratio}x)",
        "num_train_epochs": args.epochs,
        "val_portraits": args.portraits,
        "portrait_budgets": portrait_budgets,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        ep0_summary = run_dir / "eval_epoch_0" / "eval_summary.json"
        if not args.skip_baseline and not is_eval_complete(ep0_summary, len(args.portraits)):
            write_status(run_dir, "baseline_eval", "Evaluating Epoch 0 base model...")
            run_cmd(
                [
                    sys.executable, str(repo_root / "training" / "eval_checkpoint.py"),
                    "--model-dir", args.model_dir,
                    "--epoch", "0", "--step", "0",
                    "--max-length", str(args.max_length),
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--val-raw-jsonl", str(raw_val_jsonl),
                    "--val-swift-jsonl", str(val_jsonl),
                    "--output-dir", str(run_dir / "eval_epoch_0"),
                    "--portraits", *args.portraits,
                    "--portrait-budgets", *portrait_budgets,
                ],
                data_dir, env, log_file,
            )

        if not args.skip_train:
            write_status(run_dir, "training", f"Training {args.epochs} epochs via ms-swift...")
            run_cmd(
                [
                    swift_bin, "sft",
                    "--custom_register_path", str(repo_root / "plugins" / "register_unlimited_svg.py"),
                    "--model", args.model_dir,
                    "--model_type", "unlimited_svg",
                    "--template", "unlimited_svg",
                    "--dataset", str(train_jsonl),
                    "--val_dataset", str(val_jsonl),
                    "--tuner_type", "lora",
                    "--torch_dtype", "bfloat16",
                    "--lora_rank", str(args.lora_rank),
                    "--lora_alpha", str(args.lora_alpha),
                    "--lora_dropout", "0.05",
                    "--use_rslora", "true",
                    "--lorap_lr_ratio", str(args.lorap_lr_ratio),
                    "--target_regex", TARGET_REGEX,
                    "--freeze_vit", "true",
                    "--freeze_aligner", "true",
                    "--max_length", str(args.max_length),
                    "--per_device_train_batch_size", "1",
                    "--per_device_eval_batch_size", "1",
                    "--gradient_accumulation_steps", str(args.grad_accum),
                    "--num_train_epochs", str(args.epochs),
                    "--learning_rate", str(args.lr),
                    "--lr_scheduler_type", "cosine",
                    "--warmup_ratio", "0.10",
                    "--weight_decay", "0.01",
                    "--max_grad_norm", "1.0",
                    "--gradient_checkpointing", "true",
                    "--gradient_checkpointing_kwargs", '{"use_reentrant": false}',
                    "--lazy_tokenize", "true",
                    "--dataloader_num_workers", "2",
                    "--logging_steps", "1",
                    "--eval_strategy", "epoch",
                    "--save_strategy", "epoch",
                    "--save_total_limit", str(args.epochs + 1),
                    "--seed", "42",
                    "--data_seed", "42",
                    "--add_version", "false",
                    "--output_dir", str(run_dir),
                ],
                data_dir, env, log_file,
            )

        ckpts = discover_epoch_checkpoints(run_dir)
        for ep_idx, step, ckpt_path in ckpts:
            ep_out = run_dir / f"eval_epoch_{ep_idx}"
            if is_eval_complete(ep_out / "eval_summary.json", len(args.portraits)):
                continue
            write_status(run_dir, f"eval_epoch_{ep_idx}", f"Evaluating Epoch {ep_idx} (step {step})...")
            run_cmd(
                [
                    sys.executable, str(repo_root / "training" / "eval_checkpoint.py"),
                    "--model-dir", args.model_dir,
                    "--adapter-dir", str(ckpt_path),
                    "--epoch", str(ep_idx), "--step", str(step),
                    "--lora-scale", "1.0",
                    "--max-length", str(args.max_length),
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--val-raw-jsonl", str(raw_val_jsonl),
                    "--val-swift-jsonl", str(val_jsonl),
                    "--output-dir", str(ep_out),
                    "--portraits", *args.portraits,
                    "--portrait-budgets", *portrait_budgets,
                ],
                data_dir, env, log_file,
            )

        write_status(run_dir, "completed", f"Completed all {args.epochs} epochs & evaluations!")
    except Exception as exc:
        write_status(run_dir, "failed", str(exc))
        raise


if __name__ == "__main__":
    main()
