"""Convert train_32k.jsonl & val_32k.jsonl to ms-swift multimodal JSONL format.

Input schema (from scripts/build_sft_datasets.py):
    {sample_id, task, split, portrait_key, image, prompt, prefix_svg, target_svg, add_eos, ...}

Output schema (ms-swift standard messages + images):
    {
      "messages": [
        {"role": "user", "content": "<image> SVG:" + prefix_svg},
        {"role": "assistant", "content": target_svg}
      ],
      "images": ["images/ref_2048/...png"]
    }

Invariant verified for every record:
    bool(rec["add_eos"]) == rec["target_svg"].rstrip().endswith("</svg>")
so UnlimitedSVGTemplate reproduces the exact EOS masking without needing custom dataset columns.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(".")
DATASETS = ROOT / "datasets"


def convert_split(src_name: str, dst_name: str) -> dict:
    src = DATASETS / src_name
    dst = DATASETS / dst_name
    total = 0
    eos_true = 0
    eos_false = 0
    missing_images = 0

    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            target_svg = rec["target_svg"]
            prefix_svg = rec.get("prefix_svg", "")
            prompt = rec.get("prompt", "<image> SVG:")
            add_eos = bool(rec["add_eos"])
            ends_svg = target_svg.rstrip().endswith("</svg>")
            if add_eos != ends_svg:
                raise ValueError(
                    f"EOS mismatch on {rec['sample_id']}: add_eos={add_eos} vs ends_svg={ends_svg}"
                )
            img_rel = rec["image"]
            if not (ROOT / img_rel).exists():
                missing_images += 1

            swift_rec = {
                "messages": [
                    {"role": "user", "content": f"{prompt}{prefix_svg}"},
                    {"role": "assistant", "content": target_svg},
                ],
                "images": [img_rel],
            }
            fout.write(json.dumps(swift_rec, ensure_ascii=False) + "\n")
            total += 1
            if add_eos:
                eos_true += 1
            else:
                eos_false += 1

    return {
        "src": src_name,
        "dst": dst_name,
        "total": total,
        "eos_true": eos_true,
        "eos_false": eos_false,
        "missing_images": missing_images,
    }


def main() -> None:
    for src_name, dst_name in [
        ("train_32k.jsonl", "swift_train_32k.jsonl"),
        ("val_32k.jsonl", "swift_val_32k.jsonl"),
    ]:
        stats = convert_split(src_name, dst_name)
        print(json.dumps(stats, ensure_ascii=False))
        assert stats["missing_images"] == 0, f"Missing images in {src_name}"


if __name__ == "__main__":
    main()
