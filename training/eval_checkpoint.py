"""Evaluate a base (epoch 0) or LoRA checkpoint on val_32k.jsonl + generate held-out val SVGs.

Produces:
- Exact token-weighted overall & per-track validation loss + perplexity on all 81 val records
- MoE expert routing entropy & active-expert coverage across all 11 MoE layers (monitors MoE health)
- Deterministic greedy SVG generations on held-out validation portraits (zero training leakage!)
  with raw XML validity, repaired preview SVG, stroke count, generated token count, and decode speed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plugins.register_unlimited_svg  # noqa: F401

from peft import PeftModel
from swift.model import get_model_processor
from swift.template import get_template
from transformers import StoppingCriteria, StoppingCriteriaList


class ExactRepeatLoopStopper(StoppingCriteria):
    """Safety fuse for ultra-long (up to 256K) generation: stops ONLY if the exact same
    token span (12..512 tokens, e.g. 1-line or alternating 2-line SVG loop) repeats
    consecutively >=6 times (or >=4 times for spans >256 tokens). Never interrupts real drawing.
    """

    def __init__(self, prompt_len: int, check_every: int = 64):
        self.prompt_len = prompt_len
        self.check_every = check_every
        self.triggered = False
        self.repeat_period = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len < 128 or (gen_len % self.check_every) != 0:
            return False
        window = min(gen_len, 2560)
        tail = input_ids[0, -window:].tolist()
        n = len(tail)
        # Check periods 12..256 with >=6 consecutive exact repeats, and 257..512 with >=4 repeats
        for p in range(12, min(513, n // 4 + 1)):
            reps = 6 if p <= 256 else 4
            need = p * reps
            if n < need:
                continue
            unit = tail[n - p :]
            ok = True
            for k in range(2, reps + 1):
                if tail[n - k * p : n - (k - 1) * p] != unit:
                    ok = False
                    break
            if ok:
                self.triggered = True
                self.repeat_period = p
                return True
        return False

DEFAULT_VAL_PORTRAITS = ["yao_517", "mengya_830", "xuance_728", "aoyin_495"]
DRAW_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}


def extract_and_repair_svg(raw_text: str) -> tuple[str, bool, int]:
    """Return (renderable_svg, is_raw_xml_valid, draw_element_count)."""
    text = raw_text.strip()
    start = text.find("<svg")
    if start < 0:
        return "", False, 0
    text = text[start:]
    end = text.rfind("</svg>")
    if end >= 0:
        candidate = text[: end + 6]
        try:
            root = ET.fromstring(candidate)
            strokes = sum(1 for el in root.iter() if el.tag.split("}")[-1] in DRAW_TAGS)
            return candidate, True, strokes
        except ET.ParseError:
            pass

    # Repair truncated / unclosed SVG cleanly for visual inspection (while marking raw_valid=False)
    # Trim any incomplete trailing tag
    last_gt = text.rfind(">")
    if last_gt < 0:
        return "", False, 0
    body = text[: last_gt + 1]
    # Remove trailing unclosed <defs> block if truncated inside <defs>
    if body.rfind("<defs") > body.rfind("</defs>"):
        body = body[: body.rfind("<defs")]
    # Close open <g> tags
    open_g = len(re.findall(r"<g(?:\s|>)", body))
    close_g = len(re.findall(r"</g>", body))
    repaired = body
    if open_g > close_g:
        repaired += "</g>" * (open_g - close_g)
    if "</svg>" not in repaired:
        repaired += "</svg>"

    try:
        root = ET.fromstring(repaired)
        strokes = sum(1 for el in root.iter() if el.tag.split("}")[-1] in DRAW_TAGS)
        return repaired, False, strokes
    except ET.ParseError:
        # Fallback: strip lines/tags from the end until valid
        parts = repaired.split("<")
        for cut in range(len(parts) - 1, 1, -1):
            sub = "<".join(parts[:cut])
            if not sub.endswith(">"):
                sub = sub[: sub.rfind(">") + 1]
            og = len(re.findall(r"<g(?:\s|>)", sub))
            cg = len(re.findall(r"</g>", sub))
            if sub.rfind("<defs") > sub.rfind("</defs>"):
                sub = sub[: sub.rfind("<defs")]
            cand = sub + ("</g>" * max(0, og - cg)) + "</svg>"
            try:
                root = ET.fromstring(cand)
                strokes = sum(1 for el in root.iter() if el.tag.split("}")[-1] in DRAW_TAGS)
                return cand, False, strokes
            except ET.ParseError:
                continue
        return "", False, 0


def to_device(batch: dict, dev: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev)
        elif k == "images":
            out[k] = [(p.to(dev), o.to(dev)) for p, o in v]
        else:
            out[k] = v
    return out


def compute_moe_entropy(counts: torch.Tensor) -> dict:
    probs = counts.float() / counts.float().sum().clamp_min(1.0)
    nz = probs[probs > 0]
    entropy = float(-(nz * nz.log()).sum().item())
    max_ent = math.log(len(counts))
    active = int((counts > 0).sum().item())
    return {
        "entropy": round(entropy, 4),
        "normalized_entropy": round(entropy / max_ent, 4),
        "active_experts": active,
        "total_experts": int(len(counts)),
        "top_expert_share": round(float(probs.max().item()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="baidu/Unlimited-SVG")
    ap.add_argument("--adapter-dir", default=None, help="Path to LoRA checkpoint dir; omit for base epoch 0")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=12288)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--val-raw-jsonl", default="datasets/val_32k.jsonl")
    ap.add_argument("--val-swift-jsonl", default="datasets/swift_val_32k.jsonl")
    ap.add_argument("--portrait-budgets", nargs="*", default=None, help="Optional per-portrait budgets like yao_517:32768 mengya_830:40960")
    ap.add_argument("--portraits", nargs="+", default=DEFAULT_VAL_PORTRAITS)
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy; >0 enables sampling")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--lora-scale", type=float, default=1.0, help="Multiply LoRA scaling factor before merge")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-val-loss", action="store_true")
    ap.add_argument("--preserve-existing-val", action="store_true", help="Keep val_metrics & moe_routing from existing eval_summary.json")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")

    t0 = time.time()
    model, processor = get_model_processor(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        model_type="unlimited_svg",
        device_map={"": 0},
    )
    if args.adapter_dir:
        print(f"Loading LoRA adapter from {args.adapter_dir} (lora_scale={args.lora_scale})")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        if args.lora_scale != 1.0:
            for mod in model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = mod.scaling[k] * args.lora_scale
        model = model.merge_and_unload()
    model.eval()
    template = get_template(processor, max_length=args.max_length, template_type="unlimited_svg")
    print(f"Loaded epoch={args.epoch} model in {time.time() - t0:.1f}s")

    existing_summary = out_dir / "eval_summary.json"
    prev = json.loads(existing_summary.read_text(encoding="utf-8")) if (args.preserve_existing_val and existing_summary.exists()) else {}

    result: dict = {
        "epoch": args.epoch,
        "step": args.step if args.step else prev.get("step", 0),
        "adapter_dir": args.adapter_dir,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decoding": {
            "do_sample": args.temperature > 0.0,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "lora_scale": args.lora_scale,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "val_metrics": prev.get("val_metrics"),
        "moe_routing": prev.get("moe_routing"),
        "generations": [],
    }

    # 1. Quantitative validation over held-out val records + MoE routing stats
    if not args.skip_val_loss:
        raw_val = [
            json.loads(l) for l in (ROOT / args.val_raw_jsonl).read_text(encoding="utf-8").splitlines()
        ]
        swift_val = [
            json.loads(l) for l in (ROOT / args.val_swift_jsonl).read_text(encoding="utf-8").splitlines()
        ]
        n_experts = model.config.n_routed_experts
        first_moe = model.config.first_k_dense_replace
        layer_counts = [torch.zeros(n_experts, dtype=torch.long) for _ in range(first_moe, len(model.model.layers))]
        hooks = []

        def make_hook(slot: int):
            def _hook(_mod, _inp, output):
                topk_idx = output[0].detach().reshape(-1).cpu()
                layer_counts[slot] += torch.bincount(topk_idx, minlength=n_experts)
            return _hook

        for slot, layer_idx in enumerate(range(first_moe, len(model.model.layers))):
            hooks.append(model.model.layers[layer_idx].mlp.gate.register_forward_hook(make_hook(slot)))

        track_nll = defaultdict(float)
        track_toks = defaultdict(int)
        track_cnt = defaultdict(int)
        per_sample_losses = []
        t_val = time.time()

        try:
            with torch.inference_mode():
                for i, (r_raw, r_sw) in enumerate(zip(raw_val, swift_val)):
                    enc = template.encode(r_sw)
                    batch = to_device(template.data_collator([enc]), dev)
                    n_valid = int((batch["labels"][:, 1:] != -100).sum().item())
                    loss_val = float(model(**batch).loss.item())
                    bucket = r_raw["task"]
                    if bucket == "process_continuation":
                        bucket = "continuation_final" if r_raw["add_eos"] else "continuation_mid"
                    elif bucket == "full_portrait_v2":
                        tot_t = r_raw.get("v2_total_tokens", n_valid)
                        if tot_t <= 32768:
                            bucket = "len_le_32k"
                        elif tot_t <= 65536:
                            bucket = "len_32k_64k"
                        else:
                            bucket = "len_gt_64k"
                    track_nll[bucket] += loss_val * n_valid
                    track_toks[bucket] += n_valid
                    track_cnt[bucket] += 1
                    track_nll["overall"] += loss_val * n_valid
                    track_toks["overall"] += n_valid
                    track_cnt["overall"] += 1
                    per_sample_losses.append({
                        "sample_id": r_raw["sample_id"],
                        "portrait_key": r_raw["portrait_key"],
                        "task": bucket,
                        "target_tokens": n_valid,
                        "loss": round(loss_val, 5),
                    })
                    if (i + 1) % 20 == 0 or (i + 1) == len(raw_val):
                        cur_loss = track_nll["overall"] / max(1, track_toks["overall"])
                        print(f"  val {i+1}/{len(raw_val)} token_weighted_loss={cur_loss:.4f} ({time.time()-t_val:.1f}s)")
        finally:
            for h in hooks:
                h.remove()

        by_track = {}
        for k in sorted(track_nll.keys()):
            mean_loss = track_nll[k] / max(1, track_toks[k])
            by_track[k] = {
                "samples": track_cnt[k],
                "target_tokens": track_toks[k],
                "loss": round(mean_loss, 5),
                "ppl": round(math.exp(min(mean_loss, 20.0)), 4),
            }
        result["val_metrics"] = {
            "overall_loss": by_track["overall"]["loss"],
            "overall_ppl": by_track["overall"]["ppl"],
            "by_track": by_track,
            "elapsed_sec": round(time.time() - t_val, 2),
            "per_sample": per_sample_losses,
        }
        all_counts = sum(layer_counts)
        result["moe_routing"] = {
            "aggregate": compute_moe_entropy(all_counts),
            "per_layer": {
                f"layer_{first_moe + slot}": compute_moe_entropy(cnt)
                for slot, cnt in enumerate(layer_counts)
            },
        }
        print(
            f"[Epoch {args.epoch} VAL] loss={result['val_metrics']['overall_loss']:.4f} "
            f"ppl={result['val_metrics']['overall_ppl']:.3f} "
            f"moe_norm_entropy={result['moe_routing']['aggregate']['normalized_entropy']:.4f} "
            f"active={result['moe_routing']['aggregate']['active_experts']}/{n_experts}",
            flush=True,
        )
        # Write intermediate summary immediately after Val Loss + MoE stats so live Web Demo updates right away
        tmp_s = out_dir / "eval_summary.json.tmp"
        tmp_s.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_s.replace(out_dir / "eval_summary.json")

    # 2. Qualitative SVG generation on held-out validation portraits
    if not args.skip_gen:
        budget_map = {}
        for spec in (args.portrait_budgets or []):
            if ":" in spec:
                pk, pv = spec.split(":", 1)
                budget_map[pk] = int(pv)
        catalog = {
            p["key"]: p for p in json.loads((ROOT / "datasets" / "portraits_catalog.json").read_text(encoding="utf-8"))
        }
        for key in args.portraits:
            meta = catalog[key]
            cur_max_tokens = budget_map.get(key, args.max_new_tokens)
            img_rel = meta["ref_2048"]
            infer_req = {
                "messages": [{"role": "user", "content": "<image> SVG:"}],
                "images": [img_rel],
            }
            enc = template.encode(infer_req)
            batch = to_device(template.data_collator([enc]), dev)
            torch.cuda.reset_peak_memory_stats(dev)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            gen_kwargs = {
                "max_new_tokens": cur_max_tokens,
                "use_cache": True,
                "eos_token_id": processor.eos_token_id,
                "pad_token_id": processor.eos_token_id,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": 0,
            }
            if args.temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
            else:
                gen_kwargs.update({"do_sample": False})
            loop_stopper = ExactRepeatLoopStopper(prompt_len=int(batch["input_ids"].shape[1]), check_every=64)
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_stopper])
            t_g = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                seq = model.generate(
                    input_ids=batch["input_ids"],
                    images=batch["images"],
                    images_seq_mask=batch["images_seq_mask"],
                    images_spatial_crop=batch["images_spatial_crop"],
                    **gen_kwargs,
                )
            torch.cuda.synchronize()
            dt_g = time.time() - t_g
            gen_ids = seq[0, batch["input_ids"].shape[1] :].tolist()
            finished_eos = bool(gen_ids and gen_ids[-1] == processor.eos_token_id)
            loop_stopped = bool(loop_stopper.triggered)
            raw_svg = processor.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            render_svg, raw_valid, stroke_count = extract_and_repair_svg(raw_svg)

            raw_file = out_dir / f"{key}_raw.svg"
            render_file = out_dir / f"{key}.svg"
            raw_file.write_text(raw_svg, encoding="utf-8")
            render_file.write_text(render_svg, encoding="utf-8")

            peak_gib = torch.cuda.max_memory_allocated(dev) / 1024**3
            rec = {
                "portrait_key": key,
                "title": meta["title"],
                "gt_strokes": meta["strokes"],
                "gt_tokens": meta["full_total_tokens"],
                "tokens_generated": len(gen_ids),
                "max_new_tokens": cur_max_tokens,
                "finished_eos": finished_eos,
                "loop_stopped": loop_stopped,
                "loop_period_tokens": loop_stopper.repeat_period if loop_stopped else 0,
                "raw_xml_valid": raw_valid,
                "stroke_count": stroke_count,
                "elapsed_sec": round(dt_g, 2),
                "tok_per_sec": round(len(gen_ids) / max(dt_g, 1e-3), 2),
                "peak_vram_gib": round(peak_gib, 2),
                "svg_file": render_file.name,
                "raw_svg_file": raw_file.name,
            }
            result["generations"].append(rec)
            print(
                f"  [Gen {key:11s}] toks={rec['tokens_generated']:6d}/{cur_max_tokens} eos={finished_eos} "
                f"loop={loop_stopped} valid={raw_valid} strokes={stroke_count:4d} speed={rec['tok_per_sec']:.1f} tok/s ({dt_g:.1f}s) vram={peak_gib:.2f}GiB",
                flush=True,
            )
            tmp_s = out_dir / "eval_summary.json.tmp"
            tmp_s.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_s.replace(out_dir / "eval_summary.json")

    (out_dir / "eval_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary to {out_dir / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
