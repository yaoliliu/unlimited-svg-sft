"""Download the HuggingFace dataset `HF_USER/anime-portrait-svg-v2` and prepare local ms-swift JSONL files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="lsmpp/anime-portrait-svg-v2")
    ap.add_argument("--local-dir", default="./data")
    args = ap.parse_args()

    out = Path(args.local_dir).resolve()
    print(f"Downloading {args.repo_id} -> {out} ...")
    snapshot_download(repo_id=args.repo_id, repo_type="dataset", local_dir=str(out))

    # Build v2_full_val.jsonl from data/validation/metadata.jsonl for eval_checkpoint.py compatibility
    val_meta = out / "data" / "validation" / "metadata.jsonl"
    if val_meta.exists():
        raw_rows = []
        for line in val_meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            raw_rows.append({
                "sample_id": r["sample_id"],
                "task": "full_portrait_v2",
                "split": "val",
                "portrait_key": r["portrait_key"],
                "title": r["title"],
                "image": f"ref_2048/{r['portrait_key']}.png",
                "target_svg": r["svg_code"],
                "add_eos": True,
                "v2_total_tokens": r["v2_total_tokens"],
                "strokes": r["strokes"],
            })
        (out / "v2_full_val.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in raw_rows) + "\n",
            encoding="utf-8",
        )
    print(f"Ready! Use --data-dir {out} with training/run_v2_full_pipeline.py or training/qwen4/train_qwen4_35b_a3b.sh")


if __name__ == "__main__":
    main()
