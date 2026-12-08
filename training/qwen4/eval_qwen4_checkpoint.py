"""Evaluate Qwen4-35B-A3B (base or fine-tuned) on all 8 full-length v2 val portraits + 300K pure greedy SVG gen."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteria, StoppingCriteriaList

DRAW_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}
DEFAULT_VAL_PORTRAITS = ["yao_517", "mengya_830", "xuance_728", "aoyin_495"]
USER_PROMPT = (
    "Convert this anime portrait into a complete, clean, high-fidelity semantic SVG illustration "
    '(viewBox="0 0 1024 1024"). Output raw SVG XML directly without markdown code fences or extra text.'
)


class ExactRepeatLoopStopper(StoppingCriteria):
    """Stops ONLY if the exact same 12..512-token span repeats consecutively >=6 times (>=4 for >256)."""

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


def count_draw_elements(root: ET.Element) -> int:
    cnt = 0
    for el in root.iter():
        tag = el.tag.split("}", 1)[-1] if "}" in el.tag else el.tag
        if tag in DRAW_TAGS:
            cnt += 1
    return cnt


def extract_and_repair_svg(raw_text: str) -> tuple[str, bool, int]:
    text = raw_text.strip()
    start = text.find("<svg")
    if start < 0:
        return "", False, 0
    text = text[start:]
    end = text.rfind("</svg>")
    if end >= 0:
        cand = text[: end + 6]
        try:
            root = ET.fromstring(cand)
            return cand, True, count_draw_elements(root)
        except ET.ParseError:
            pass
    # Repair truncated SVG cleanly
    last_close = text.rfind("/>")
    last_gt = text.rfind(">")
    cut = max(last_close + 2 if last_close >= 0 else -1, last_gt + 1 if last_gt >= 0 else -1)
    if cut <= 0:
        return "", False, 0
    frag = text[:cut]
    # Close any open <g> or <defs> tags
    open_stack = []
    for m in re.finditer(r"<(/?)([a-zA-Z0-9_:-]+)([^>]*)>", frag):
        is_close, tag, attrs = m.group(1), m.group(2), m.group(3)
        if attrs.rstrip().endswith("/") or tag.startswith("?") or tag.startswith("!"):
            continue
        if not is_close:
            open_stack.append(tag)
        else:
            if open_stack and open_stack[-1] == tag:
                open_stack.pop()
    repaired = frag + "".join(f"</{t}>" for t in reversed(open_stack))
    try:
        root = ET.fromstring(repaired)
        return repaired, False, count_draw_elements(root)
    except ET.ParseError:
        return repaired, False, len(re.findall(r"<(?:path|circle|ellipse|rect|polygon|polyline|line)\b", repaired))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--project-dir", default="/mnt/workspace/qwen4_svg_sft")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=300000)
    ap.add_argument("--portraits", nargs="+", default=DEFAULT_VAL_PORTRAITS)
    ap.add_argument("--skip-val-loss", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()

    proj = Path(args.project_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter_dir:
        print(f"Loading LoRA adapter from {args.adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = model.merge_and_unload()
    model.eval()
    print(f"Loaded Qwen4 epoch={args.epoch} in {time.time() - t0:.1f}s, vram={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    result = {
        "epoch": args.epoch,
        "step": args.step,
        "model_dir": args.model_dir,
        "adapter_dir": args.adapter_dir,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decoding": {
            "do_sample": False,
            "enable_thinking": False,
            "max_new_tokens": args.max_new_tokens,
        },
        "val_metrics": None,
        "generations": [],
    }

    from PIL import Image

    def save_summary():
        tmp = out_dir / "eval_summary.json.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out_dir / "eval_summary.json")

    if not args.skip_val_loss:
        raw_val = [json.loads(l) for l in (proj / "datasets" / "v2_full_val.jsonl").read_text().splitlines() if l.strip()]
        track_nll = defaultdict(float)
        track_toks = defaultdict(int)
        track_cnt = defaultdict(int)
        per_sample = []
        t_v = time.time()
        dev = next(model.parameters()).device
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, r in enumerate(raw_val):
                key = r["portrait_key"]
                img = Image.open(proj / "images" / "ref_1024" / f"{key}.png").convert("RGB")
                prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": USER_PROMPT}]}]
                full_msgs = prompt_msgs + [{"role": "assistant", "content": r["target_svg"]}]
                try:
                    prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                except TypeError:
                    prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
                    full_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
                p_inputs = processor(text=[prompt_txt], images=[img], return_tensors="pt")
                f_inputs = processor(text=[full_txt], images=[img], return_tensors="pt")
                prompt_len = int(p_inputs["input_ids"].shape[1])
                f_inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in f_inputs.items()}
                labels = f_inputs["input_ids"].clone()
                labels[:, :prompt_len] = -100
                n_valid = int((labels[:, 1:] != -100).sum().item())
                out = model(**f_inputs, labels=labels)
                loss_val = float(out.loss.item())
                tot_t = int(f_inputs["input_ids"].shape[1])
                bucket = "len_le_32k" if tot_t <= 32768 else ("len_32k_64k" if tot_t <= 65536 else "len_gt_64k")
                for bk in (bucket, "overall"):
                    track_nll[bk] += loss_val * n_valid
                    track_toks[bk] += n_valid
                    track_cnt[bk] += 1
                per_sample.append({"portrait_key": key, "task": bucket, "total_tokens": tot_t, "target_tokens": n_valid, "loss": round(loss_val, 5)})
                print(f"  val {i+1}/{len(raw_val)} {key:12s} toks={tot_t:6d} loss={loss_val:.4f}", flush=True)
        by_track = {}
        for k in sorted(track_nll):
            ml = track_nll[k] / max(1, track_toks[k])
            by_track[k] = {"samples": track_cnt[k], "target_tokens": track_toks[k], "loss": round(ml, 5), "ppl": round(math.exp(min(ml, 20.0)), 4)}
        result["val_metrics"] = {
            "overall_loss": by_track["overall"]["loss"],
            "overall_ppl": by_track["overall"]["ppl"],
            "by_track": by_track,
            "elapsed_sec": round(time.time() - t_v, 2),
            "per_sample": per_sample,
        }
        print(f"[Qwen4 Ep {args.epoch} VAL] loss={by_track['overall']['loss']:.4f} ppl={by_track['overall']['ppl']:.3f}", flush=True)
        save_summary()

    if not args.skip_gen:
        dev = next(model.parameters()).device
        eos_id = processor.tokenizer.eos_token_id
        for key in args.portraits:
            img = Image.open(proj / "images" / "ref_1024" / f"{key}.png").convert("RGB")
            prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": USER_PROMPT}]}]
            try:
                prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt_txt = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt_txt], images=[img], return_tensors="pt")
            inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])
            stopper = ExactRepeatLoopStopper(prompt_len=prompt_len, check_every=64)
            torch.cuda.reset_peak_memory_stats()
            t_g = time.time()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                seq = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    stopping_criteria=StoppingCriteriaList([stopper]),
                )
            torch.cuda.synchronize()
            dt_g = time.time() - t_g
            gen_ids = seq[0, prompt_len:].tolist()
            finished_eos = bool(gen_ids and (gen_ids[-1] == eos_id or (isinstance(eos_id, list) and gen_ids[-1] in eos_id)))
            raw_svg = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            render_svg, raw_valid, stroke_count = extract_and_repair_svg(raw_svg)
            (out_dir / f"{key}_raw.svg").write_text(raw_svg, encoding="utf-8")
            (out_dir / f"{key}.svg").write_text(render_svg, encoding="utf-8")
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            rec = {
                "portrait_key": key,
                "tokens_generated": len(gen_ids),
                "max_new_tokens": args.max_new_tokens,
                "finished_eos": finished_eos,
                "loop_stopped": stopper.triggered,
                "loop_period_tokens": stopper.repeat_period,
                "raw_xml_valid": raw_valid,
                "stroke_count": stroke_count,
                "elapsed_sec": round(dt_g, 2),
                "tok_per_sec": round(len(gen_ids) / max(dt_g, 1e-3), 2),
                "peak_vram_gib": round(peak_gib, 2),
            }
            result["generations"].append(rec)
            print(
                f"  [Gen {key:11s}] toks={len(gen_ids):6d}/{args.max_new_tokens} eos={finished_eos} "
                f"loop={stopper.triggered} valid={raw_valid} strokes={stroke_count:4d} "
                f"speed={rec['tok_per_sec']:.1f} tok/s ({dt_g:.1f}s) vram={peak_gib:.2f}GiB",
                flush=True,
            )
            save_summary()


if __name__ == "__main__":
    main()
