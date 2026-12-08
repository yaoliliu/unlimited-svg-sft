"""End-to-end validation of all generated Unlimited-SVG SFT datasets, PyTorch DataLoader, and visual contact sheet."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "training"))

from dataset_loader import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    IMAGE_TOKEN_ID,
    VISUAL_SLOTS,
    UnlimitedSVGDataCollator,
    UnlimitedSVGPortraitDataset,
    load_unlimited_svg_tokenizer,
)

URL_RE = re.compile(r"url\(#([^)]+)\)")


def verify_jsonl(path: Path, max_ctx: int):
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert recs, f"Empty JSONL: {path}"
    for r in recs:
        img_p = ROOT / r["image"]
        assert img_p.exists(), f"Missing image: {img_p}"
        assert r["total_tokens"] <= max_ctx, f"{r['sample_id']} exceeds {max_ctx}: {r['total_tokens']}"
        assert r["prompt_tokens"] >= 1060, f"{r['sample_id']} prompt_tokens too small: {r['prompt_tokens']}"
        assert r["target_tokens"] > 0, f"{r['sample_id']} empty target!"
        # Validate combined SVG XML + self-contained url(#...) references
        comb = r["prefix_svg"] + r["target_svg"]
        if not comb.rstrip().endswith("</svg>"):
            comb = comb + "\n</svg>"
        root = ET.fromstring(comb)
        ids = {el.get("id") for el in root.iter() if el.get("id")}
        for ref in URL_RE.findall(comb):
            assert ref in ids, f"{r['sample_id']} dangling url(#{ref})"
        if r["add_eos"]:
            assert r["target_svg"].rstrip().endswith("</svg>"), f"{r['sample_id']} add_eos=True without </svg>"
        else:
            assert not r["target_svg"].rstrip().endswith("</svg>"), f"{r['sample_id']} add_eos=False WITH </svg>"
    print(f"  [OK] {path.name:40} records={len(recs):4} max_tok={max(r['total_tokens'] for r in recs):6,}")
    return recs


def build_contact_sheet(catalog: list, track2: list):
    """Build a visual sanity check image: canonical vs raw vs ref + 5-step drawing progression."""
    sample_keys = ["classic_classic", "yao_512", "mengya_825", "allain_53", "aoyin_493", "yuanliu_73", "xuance_730"]
    cell = 192
    pad = 12
    # Row 1-3: ref / raw SVG / canonical 1024 SVG across 7 diverse heroes
    # Row 4-6: 5-stage progressive snapshots for 3 diverse portraits
    prog_keys = ["yao_512", "yuanliu_73", "xuance_730"]
    by_key = {k: sorted([r for r in track2 if r["portrait_key"] == k], key=lambda x: x["milestone_idx"]) for k in prog_keys}

    w = pad * 2 + max(len(sample_keys), 5) * (cell + pad)
    h = pad * 2 + 6 * (cell + pad) + 120
    canvas = Image.new("RGB", (w, h), (248, 247, 244))
    draw = ImageDraw.Draw(canvas)

    labels_top = ["Real Reference (2048)", "Original Raw SVG", "Canonical 1024x1024 SVG"]
    y = pad
    for row_idx, title in enumerate(labels_top):
        draw.text((pad, y), title, fill=(35, 30, 45))
        y += 18
        for col_idx, k in enumerate(sample_keys):
            x = pad + col_idx * (cell + pad)
            if row_idx == 0:
                p = ROOT / "images/ref_2048" / f"{k}.png"
            elif row_idx == 1:
                p = ROOT / "tmp_render/raw" / f"{k}.png"
            else:
                p = ROOT / "tmp_render/final_canon" / f"{k}.png"
            im = Image.open(p).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))
        y += cell + pad

    y += 12
    for pk in prog_keys:
        draw.text((pad, y), f"Progressive Process Track 2: {pk} (m1 -> m5)", fill=(35, 30, 45))
        y += 18
        for col_idx, rec in enumerate(by_key[pk][:5]):
            x = pad + col_idx * (cell + pad)
            im = Image.open(ROOT / rec["image"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))
        y += cell + pad

    out_path = ROOT / "verification_contact_sheet.jpg"
    canvas.save(out_path, "JPEG", quality=92)
    print(f"  [OK] Contact sheet saved: {out_path} ({canvas.size})")


def main():
    ds_dir = ROOT / "datasets"
    print("1. Validating all JSONL files (XML, self-contained defs, EOS logic, token budgets)...")
    t1_32 = verify_jsonl(ds_dir / "track1_full_portrait_32k.jsonl", 32768)
    t1_64 = verify_jsonl(ds_dir / "track1_full_portrait_64k_ext.jsonl", 65536)
    t2 = verify_jsonl(ds_dir / "track2_process_progressive_32k.jsonl", 32768)
    t3 = verify_jsonl(ds_dir / "track3_process_continuation_32k.jsonl", 32768)
    tr = verify_jsonl(ds_dir / "train_32k.jsonl", 32768)
    va = verify_jsonl(ds_dir / "val_32k.jsonl", 32768)

    print("2. Verifying zero train/val portrait leakage & 100% 50-portrait coverage...")
    tr_keys = {r["portrait_key"] for r in tr}
    va_keys = {r["portrait_key"] for r in va}
    assert tr_keys.isdisjoint(va_keys), f"LEAKAGE DETECTED: {tr_keys & va_keys}"
    assert len(tr_keys) == 42 and len(va_keys) == 8, f"Expected 42/8, got {len(tr_keys)}/{len(va_keys)}"
    assert len({r["portrait_key"] for r in t2}) == 50, "Track 2 must cover all 50 portraits"
    assert len({r["portrait_key"] for r in t3}) == 50, "Track 3 must cover all 50 portraits"
    # Verify Track 3 covers 100% of all atomic stages for every portrait
    catalog = json.loads((ds_dir / "portraits_catalog.json").read_text(encoding="utf-8"))
    for entry in catalog:
        k = entry["key"]
        c_recs = [r for r in t3 if r["portrait_key"] == k]
        if entry["fits_32k_full"]:
            assert any(r["stage_end"] == entry["atomic_stages"] and r["add_eos"] for r in c_recs)
        else:
            covered = set()
            for r in c_recs:
                covered.update(range(r["stage_start"], r["stage_end"]))
            assert covered == set(range(entry["atomic_stages"])), f"Incomplete stage coverage for {k}"
    print("  [OK] Zero train/val leakage (42 train / 8 val) and 100% stage/stroke coverage across all 50 portraits!")

    print("3. Testing PyTorch UnlimitedSVGPortraitDataset + DataCollator on real samples...")
    tok = load_unlimited_svg_tokenizer(ROOT / "sources/unlimited_svg_meta/hf-source/tokenizer.json")
    ds = UnlimitedSVGPortraitDataset(ds_dir / "val_32k.jsonl", ROOT, tok, max_seq_len=32768)
    collator = UnlimitedSVGDataCollator()
    # Test 3 diverse items (one from each track in val)
    seen_tasks = {}
    for i, r in enumerate(ds.records):
        if r["task"] not in seen_tasks:
            seen_tasks[r["task"]] = i
    sample_indices = list(seen_tasks.values())
    items = [ds[i] for i in sample_indices]
    batch = collator(items)
    assert batch["input_ids"].shape[0] == len(items)
    assert batch["input_ids"].shape[1] <= 32768
    for row_i, item in enumerate(items):
        ids = item["input_ids"]
        lbl = item["labels"]
        mask = item["images_seq_mask"]
        assert ids[0].item() == BOS_TOKEN_ID
        assert int(mask.sum().item()) == VISUAL_SLOTS
        assert torch.all(ids[mask] == IMAGE_TOKEN_ID)
        assert torch.all(lbl[: 1 + VISUAL_SLOTS + 2] == -100)
        assert int((lbl != -100).sum().item()) > 0
        rec = ds.records[sample_indices[row_i]]
        if rec["add_eos"]:
            assert ids[-1].item() == EOS_TOKEN_ID and lbl[-1].item() == EOS_TOKEN_ID
        else:
            assert ids[-1].item() != EOS_TOKEN_ID
    assert len(batch["images"]) == len(items)
    assert batch["images"][0][0].shape == (1, 3, 1, 1)
    assert batch["images"][0][1].shape == (1, 3, 2048, 2048)
    assert batch["images_spatial_crop"].shape == (len(items), 2)
    print(f"  [OK] PyTorch DataCollator verified on {list(seen_tasks.keys())}: batch_shape={tuple(batch['input_ids'].shape)}, image_ori={tuple(batch['images'][0][1].shape)}")

    print("4. Building visual verification contact sheet...")
    build_contact_sheet(catalog, t2)
    print("ALL VALIDATIONS PASSED!")


if __name__ == "__main__":
    main()
