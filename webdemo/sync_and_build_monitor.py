"""Sync ms-swift training logs & per-epoch validation SVGs from GPU-Node, render SVGs via
headless Chrome, compute RGB MAE / PSNR against Reference & GT SVG, and build
`experiments/<run>/monitor_data.json` for the interactive Training & Validation Web Demo.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(".")
NODE_BIN = "node"
RENDER_SCRIPT = ROOT / "scripts" / "render_svgs.mjs"
SSH_CMD = "ssh -T -o RemoteCommand=none -o RequestTTY=no -o ConnectTimeout=6 -o BatchMode=yes"
VAL_PORTRAITS = ["yao_517", "mengya_830", "xuance_728", "aoyin_495"]


def compute_image_metrics(pred_png: Path, ref_png: Path) -> dict:
    a = np.asarray(Image.open(pred_png).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32)
    b = np.asarray(Image.open(ref_png).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32)
    diff = np.abs(a - b)
    mae = float(diff.mean())
    mse = float(np.mean((a - b) ** 2))
    rmse = math.sqrt(mse)
    psnr = 99.0 if mse < 1e-8 else 20.0 * math.log10(255.0 / rmse)
    # Non-white ink coverage (detects blank/collapsed SVG generations)
    non_white = float(((a < 248).any(axis=-1)).mean())
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "psnr": round(psnr, 2),
        "non_white_ratio": round(non_white, 4),
    }


def parse_ms_swift_logs(run_dir: Path) -> tuple[list[dict], list[dict], dict]:
    """Parse ms-swift logging.jsonl (checking versioned subdirs) and trainer_state.json."""
    log_files = sorted(run_dir.rglob("logging.jsonl"), key=lambda p: p.stat().st_mtime)
    train_steps: list[dict] = []
    swift_evals: list[dict] = []
    seen_steps = set()

    if log_files:
        for line in log_files[-1].read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            step_raw = rec.get("global_step/max_steps", "")
            step = None
            max_steps = None
            if isinstance(step_raw, str) and "/" in step_raw:
                try:
                    s0, s1 = step_raw.split("/", 1)
                    step, max_steps = int(s0), int(s1)
                except ValueError:
                    pass
            elif "step" in rec:
                step = int(rec["step"])

            if "eval_loss" in rec:
                swift_evals.append({
                    "step": step,
                    "epoch": float(rec.get("epoch", 0.0)),
                    "eval_loss": float(rec["eval_loss"]),
                    "eval_runtime": rec.get("eval_runtime"),
                })
            elif "loss" in rec and step is not None:
                if step in seen_steps:
                    continue
                seen_steps.add(step)
                train_steps.append({
                    "step": step,
                    "max_steps": max_steps,
                    "epoch": float(rec.get("epoch", 0.0)),
                    "loss": float(rec["loss"]),
                    "grad_norm": float(rec["grad_norm"]) if rec.get("grad_norm") is not None else None,
                    "learning_rate": float(rec["learning_rate"]) if rec.get("learning_rate") is not None else None,
                    "memory_gib": float(rec["memory(GiB)"]) if rec.get("memory(GiB)") is not None else None,
                    "train_speed_s_it": float(rec["train_speed(s/it)"]) if rec.get("train_speed(s/it)") is not None else None,
                    "train_speed_it_s": float(rec["train_speed(iter/s)"]) if rec.get("train_speed(iter/s)") is not None else None,
                    "elapsed_time": rec.get("elapsed_time"),
                    "remaining_time": rec.get("remaining_time"),
                })

    # Compute EMA-smoothed loss
    ema = None
    alpha = 0.15
    for row in train_steps:
        v = row["loss"]
        ema = v if ema is None else (alpha * v + (1.0 - alpha) * ema)
        row["loss_ema"] = round(ema, 5)

    meta_file = run_dir / "run_meta.json"
    run_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    return train_steps, swift_evals, run_meta


def query_remote_status(remote_run_dir: str) -> dict:
    cmd = [
        "ssh", "-T", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
        "-o", "ConnectTimeout=5", "-o", "BatchMode=yes",
        "your-gpu-host",
        (
            "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu "
            "--format=csv,noheader -i 2 && echo '---PROC---' && "
            f"(ps -ef | grep -E 'swift|eval_checkpoint|run_3epoch|run_v2_full' | grep -v grep | head -n 5 || true) && "
            f"echo '---STATUS---' && (cat '{remote_run_dir}/pipeline_status.json' 2>/dev/null || echo '{{}}')"
        ),
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
        parts = out.split("---PROC---")
        gpu_line = parts[0].strip()
        rest = parts[1].split("---STATUS---") if len(parts) > 1 else ["", "{}"]
        proc_lines = [l.strip() for l in rest[0].splitlines() if l.strip()]
        status_json = {}
        try:
            status_json = json.loads(rest[1].strip() or "{}")
        except Exception:
            pass
        gpu_fields = [x.strip() for x in gpu_line.split(",")]
        return {
            "gpu_index": gpu_fields[0] if len(gpu_fields) > 0 else "2",
            "gpu_name": gpu_fields[1] if len(gpu_fields) > 1 else "RTX 4090",
            "vram_used": gpu_fields[2] if len(gpu_fields) > 2 else "",
            "vram_total": gpu_fields[3] if len(gpu_fields) > 3 else "",
            "gpu_util": gpu_fields[4] if len(gpu_fields) > 4 else "",
            "gpu_temp": gpu_fields[5] if len(gpu_fields) > 5 else "",
            "active_processes": len(proc_lines),
            "pipeline": status_json,
        }
    except Exception as exc:
        return {"error": str(exc), "pipeline": {}}


def sync_from_remote(remote_run_dir: str, local_run_dir: Path) -> None:
    local_run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync", "-az",
        "--exclude=*.safetensors",
        "--exclude=*.pt",
        "--exclude=*.bin",
        "--exclude=optimizer.pt",
        "--exclude=scheduler.pt",
        "--exclude=rng_state.pth",
        "--exclude=events.out.tfevents*",
        "-e", SSH_CMD,
        f"your-gpu-host:{remote_run_dir}/",
        f"{local_run_dir}/",
    ]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30)


def render_needed_svgs(local_run_dir: Path, is_v2: bool = False) -> None:
    jobs = []
    # 1. Ensure GT canonical SVGs for val portraits are rendered once
    gt_dir = local_run_dir / "gt_renders"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_svg_folder = "canonical_svgs_v2_1024" if is_v2 else "canonical_svgs_1024"
    for key in VAL_PORTRAITS:
        gt_svg = ROOT / gt_svg_folder / f"{key}.svg"
        gt_png = gt_dir / f"{key}.png"
        if gt_svg.exists() and not gt_png.exists():
            jobs.append({"svg": str(gt_svg), "png": str(gt_png), "size": 512, "bg": "#ffffff"})

    # 2. Ensure every eval_epoch_<int>/{key}.svg is rendered
    for ep_dir in sorted(p for p in local_run_dir.glob("eval_epoch_*") if p.is_dir() and p.name.split("_")[-1].isdigit()):
        for key in VAL_PORTRAITS:
            svg_p = ep_dir / f"{key}.svg"
            png_p = ep_dir / f"{key}.png"
            if svg_p.exists() and svg_p.stat().st_size > 20:
                if (not png_p.exists()) or (svg_p.stat().st_mtime > png_p.stat().st_mtime):
                    jobs.append({"svg": str(svg_p), "png": str(png_p), "size": 512, "bg": "#ffffff"})

    if jobs:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(jobs, tf)
            tmp_path = tf.name
        try:
            subprocess.run([NODE_BIN, str(RENDER_SCRIPT), tmp_path, "4"], check=True)
        finally:
            os.unlink(tmp_path)


def build_monitor_json(local_run_dir: Path, remote_status: dict, is_v2: bool = False) -> dict:
    catalog = {
        p["key"]: p for p in json.loads((ROOT / "datasets" / "portraits_catalog.json").read_text(encoding="utf-8"))
    }
    v2_val_map = {}
    v2_val_path = ROOT / "datasets" / "v2_full_val.jsonl"
    if is_v2 and v2_val_path.exists():
        for line in v2_val_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                v2_val_map[r["portrait_key"]] = r
    train_steps, swift_evals, run_meta = parse_ms_swift_logs(local_run_dir)
    rel_run = local_run_dir.relative_to(ROOT).as_posix()

    epochs = []
    ep_dirs = [p for p in local_run_dir.glob("eval_epoch_*") if p.is_dir() and p.name.split("_")[-1].isdigit()]
    for ep_dir in sorted(ep_dirs, key=lambda p: int(p.name.split("_")[-1])):
        summary_p = ep_dir / "eval_summary.json"
        if not summary_p.exists():
            continue
        ep_data = json.loads(summary_p.read_text(encoding="utf-8"))
        ep_num = ep_data["epoch"]
        rel_ep = ep_dir.relative_to(ROOT).as_posix()

        enriched_gens = []
        ref_maes, gt_maes, ref_psnrs, valid_cnt, eos_cnt = [], [], [], 0, 0
        for g in ep_data.get("generations", []):
            key = g["portrait_key"]
            png_p = ep_dir / f"{key}.png"
            svg_p = ep_dir / f"{key}.svg"
            ref_p = ROOT / catalog[key]["ref_2048"]
            gt_p = local_run_dir / "gt_renders" / f"{key}.png"

            m_ref = compute_image_metrics(png_p, ref_p) if png_p.exists() else None
            m_gt = compute_image_metrics(png_p, gt_p) if (png_p.exists() and gt_p.exists()) else None
            if m_ref:
                ref_maes.append(m_ref["mae"])
                ref_psnrs.append(m_ref["psnr"])
            if m_gt:
                gt_maes.append(m_gt["mae"])
            if g.get("raw_xml_valid"):
                valid_cnt += 1
            if g.get("finished_eos"):
                eos_cnt += 1

            enriched_gens.append({
                **g,
                "png_url": f"../{rel_ep}/{key}.png" if png_p.exists() else None,
                "svg_url": f"../{rel_ep}/{key}.svg" if svg_p.exists() and svg_p.stat().st_size > 20 else None,
                "metrics_vs_ref": m_ref,
                "metrics_vs_gt": m_gt,
            })

        n_gen = len(enriched_gens)
        ep_data["generations"] = enriched_gens
        ep_data["gen_aggregate"] = {
            "count": n_gen,
            "raw_xml_valid_rate": round(valid_cnt / n_gen, 4) if n_gen else 0.0,
            "eos_closed_rate": round(eos_cnt / n_gen, 4) if n_gen else 0.0,
            "mean_mae_vs_ref": round(sum(ref_maes) / len(ref_maes), 3) if ref_maes else None,
            "mean_psnr_vs_ref": round(sum(ref_psnrs) / len(ref_psnrs), 2) if ref_psnrs else None,
            "mean_mae_vs_gt": round(sum(gt_maes) / len(gt_maes), 3) if gt_maes else None,
            "mean_strokes": round(sum(g["stroke_count"] for g in enriched_gens) / n_gen, 1) if n_gen else 0.0,
            "mean_tokens": round(sum(g.get("tokens_generated", 0) for g in enriched_gens) / n_gen, 0) if n_gen else 0.0,
        }
        # Backfill approximate step if missing
        if ep_num == 0:
            ep_data["step"] = 0
        epochs.append(ep_data)

    # Also surface intermediate ms-swift eval_loss records for epochs whose detailed eval hasn't run yet
    known_eps = {e["epoch"] for e in epochs}
    for se in swift_evals:
        ep_round = int(round(se["epoch"]))
        if ep_round >= 1 and ep_round not in known_eps:
            known_eps.add(ep_round)
            ev_loss = se["eval_loss"]
            epochs.append({
                "epoch": ep_round,
                "step": se.get("step"),
                "source": "swift_live_eval",
                "val_metrics": {
                    "overall_loss": round(ev_loss, 5),
                    "overall_ppl": round(math.exp(min(ev_loss, 20.0)), 4),
                    "by_track": {},
                },
                "moe_routing": None,
                "generations": [],
                "gen_aggregate": {},
            })
    epochs.sort(key=lambda x: x["epoch"])

    portraits_meta = []
    for key in VAL_PORTRAITS:
        c = catalog[key]
        v2_rec = v2_val_map.get(key)
        gt_tokens = v2_rec["v2_total_tokens"] if v2_rec else c["full_total_tokens"]
        gt_svg_rel = f"canonical_svgs_v2_1024/{key}.svg" if is_v2 else c["canonical_svg"]
        portraits_meta.append({
            "key": key,
            "title": c["title"],
            "description": c["description"],
            "gt_strokes": c["strokes"],
            "gt_tokens": gt_tokens,
            "fits_32k_full": c["fits_32k_full"],
            "ref_url": f"../{c['ref_2048']}",
            "gt_svg_url": f"../{gt_svg_rel}",
            "gt_png_url": f"../{rel_run}/gt_renders/{key}.png",
        })

    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "run_name": local_run_dir.name,
        "run_meta": run_meta,
        "remote_status": remote_status,
        "train_steps": train_steps,
        "swift_evals": swift_evals,
        "epochs": epochs,
        "val_portraits": portraits_meta,
    }
    out_file = local_run_dir / "monitor_data.json"
    tmp_file = local_run_dir / "monitor_data.json.tmp"
    tmp_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_file, out_file)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="ms_swift_rslora_3ep")
    ap.add_argument("--remote-dir", default="./runs/ms_swift_rslora_3ep")
    ap.add_argument("--no-ssh", action="store_true")
    args = ap.parse_args()

    local_run_dir = ROOT / "experiments" / args.run_name
    local_run_dir.mkdir(parents=True, exist_ok=True)
    is_v2 = "v2" in args.run_name.lower()
    remote_status = {}
    if not args.no_ssh:
        sync_from_remote(args.remote_dir, local_run_dir)
        remote_status = query_remote_status(args.remote_dir)
    render_needed_svgs(local_run_dir, is_v2=is_v2)
    payload = build_monitor_json(local_run_dir, remote_status, is_v2=is_v2)
    print(
        f"Built {local_run_dir / 'monitor_data.json'}: "
        f"train_steps={len(payload['train_steps'])}, epochs={[e['epoch'] for e in payload['epochs']]}"
    )


if __name__ == "__main__":
    main()
