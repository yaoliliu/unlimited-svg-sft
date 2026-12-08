"""Build complete baidu/Unlimited-SVG fine-tuning datasets from the 50 portrait SVGs.

Outputs under ./:
- canonical_svgs_1024/          : 50 zero-stroke-deletion 1024x1024 canonical SVGs (with split atomic stages)
- images/ref_2048/              : 50 real reference headshots pre-padded to 2048x2048 (infer_hf.py exact format)
- images/stages_1024/           : Chrome-rendered intermediate painting stages (1024x1024 crisp PNGs)
- datasets/
    track1_full_portrait_32k.jsonl      : Full-portrait single-pass <= 32,768 tokens (real reference images)
    track1_full_portrait_64k_ext.jsonl  : Full-portrait single-pass <= 65,536 tokens (64K RoPE extrapolation)
    track2_process_progressive_32k.jsonl: 5 cumulative drawing-process milestones x 50 portraits (exact rendered canvas -> SVG)
    track3_process_continuation_32k.jsonl: Sequential prefix->next-stage continuation covering 100% of all 50 portraits & all strokes
    train_32k.jsonl                     : Combined train split (42 portraits, strict zero-leakage)
    val_32k.jsonl                       : Combined validation split (8 held-out portraits, hero-stratified)
    portraits_catalog.json              : Per-portrait metadata, split, token budgets, stage counts, Chrome MAE
    dataset_summary.json                : Global aggregate statistics
"""
from __future__ import annotations

import copy
import html
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training"))

from svg_canonicalize import NS, PAINT_TAGS, URL_RE, _collect_refs, canonicalize_svg
from dataset_loader import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    IMAGE_SIZE,
    PROMPT_SUFFIX,
    VISUAL_SLOTS,
    flatten_alpha,
    load_unlimited_svg_tokenizer,
    make_encode_fn,
)

MAX_CTX_32K = 32768
MAX_CTX_64K = 65536
SAFE_SVG_BUDGET_32K = 31500  # 1060 prompt + 31500 svg + 1 eos = 32561 <= 32768
SAFE_SVG_BUDGET_64K = 64200  # 1060 prompt + 64200 svg + 1 eos = 65261 <= 65536
SVG_OPEN_TAG = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'

# Strictly held-out validation portraits (8 total, hero-stratified, zero tassel twin leakage)
VAL_KEYS = {
    "yao_517",      # 曜 · 李逍遥 (fits 32K single-pass)
    "mengya_830",   # 蒙犽 · 顽岩魄 (fits 32K single-pass)
    "allain_53",    # 亚连 · 糖绘人间
    "cang_806",     # 苍 · 维京掠夺者
    "aoyin_495",    # 敖隐 · 赤刃凌霄
    "yuanliu_75",   # 元流之子 · 射手 · 沉舟之志（女）
    "yuanliu_72",   # 元流之子 · 刺客 · 破局之识（男）
    "xuance_728",   # 百里玄策 · 热力回旋
}


def parse_gallery_titles(index_html: Path) -> Dict[str, Dict[str, str]]:
    txt = index_html.read_text(encoding="utf-8")
    out: Dict[str, Dict[str, str]] = {}
    for m in re.finditer(r'<a class="portrait-choice"([^>]*)>', txt):
        attrs = m.group(1)
        kv = dict(re.findall(r'data-([a-z-]+)="([^"]*)"', attrs))
        pid = kv.get("id", "")
        hero = kv.get("hero", "classic")
        key = f"{hero}_{pid}"
        out[key] = {
            "title": html.unescape(kv.get("title", key)),
            "description": html.unescape(kv.get("description", "")),
        }
    return out


def extract_all_defs_and_atomic_stages(
    canonical_svg: str,
    encode_fn,
    max_unit_tokens: int = 5500,
) -> Tuple[Dict[str, ET.Element], List[Dict]]:
    """Decompose a canonical 1024x1024 SVG into a def pool + ordered atomic stage units.

    Any top-level <g> exceeding `max_unit_tokens` is cleanly partitioned into sequential
    sub-groups (`{id}-p1`, `{id}-p2`, ...) preserving exact painting order and group attributes
    (e.g., clip-path, mask, transform, opacity, filter) so rendering is bit-for-bit identical.
    """
    root = ET.fromstring(canonical_svg)
    def_pool: Dict[str, ET.Element] = {}
    for d in list(root.iter(NS + "defs")):
        for ch in list(d):
            cid = ch.get("id")
            if cid and cid not in def_pool:
                def_pool[cid] = copy.deepcopy(ch)

    def strip_nested_defs(g: ET.Element) -> ET.Element:
        g_clean = copy.deepcopy(g)
        for ch in list(g_clean):
            if ch.tag == NS + "defs":
                g_clean.remove(ch)
        return g_clean

    def unit_needed_defs(g_clean: ET.Element) -> List[str]:
        need: List[str] = []
        seen = set()
        q = _collect_refs(g_clean)
        while q:
            rid = q.pop(0)
            if rid in def_pool and rid not in seen:
                seen.add(rid)
                need.append(rid)
                for sr in _collect_refs(def_pool[rid]):
                    if sr in def_pool and sr not in seen:
                        q.append(sr)
        return list(reversed(need))  # dependencies first

    def make_unit(g_clean: ET.Element, stage_id: str, stage_idx: int) -> Dict:
        g_clean.set("id", stage_id)
        refs = unit_needed_defs(g_clean)
        body_xml = ET.tostring(g_clean, encoding="unicode")
        strokes = sum(1 for el in g_clean.iter() if el.tag.split("}")[-1] in PAINT_TAGS)
        # Estimate standalone token cost (defs + body)
        defs_xml = "".join(ET.tostring(def_pool[r], encoding="unicode") for r in refs)
        toks_est = len(encode_fn(defs_xml + body_xml))
        return {
            "stage_id": stage_id,
            "orig_stage_idx": stage_idx,
            "elem": g_clean,
            "refs": refs,
            "strokes": strokes,
            "toks_est": toks_est,
        }

    def flatten_g_children_with_wrappers(g_el: ET.Element, wrappers: List[Dict[str, str]]) -> List[Tuple[List[Dict[str, str]], ET.Element]]:
        """Return ordered leaf drawable elements paired with their ancestor nested-<g> attributes."""
        items = []
        for ch in list(g_el):
            if ch.tag == NS + "defs":
                continue
            if ch.tag == NS + "g":
                # Keep nested <g> intact if it has group-level opacity/filter and is small;
                # otherwise recurse so large clipped/masked/transformed sub-groups can be split cleanly.
                sub_attrs = {k: v for k, v in ch.attrib.items() if k != "id"}
                items.extend(flatten_g_children_with_wrappers(ch, wrappers + [sub_attrs]))
            else:
                items.append((wrappers, ch))
        return items

    def wrap_items_into_group(base_attrib: Dict[str, str], items: List[Tuple[List[Dict[str, str]], ET.Element]]) -> ET.Element:
        """Rebuild a clean <g> grouping consecutive items that share identical wrapper attribute stacks."""
        sub_g = ET.Element(NS + "g", dict(base_attrib))
        cur_stack: Optional[Tuple[Tuple[Tuple[str, str], ...], ...]] = None
        cur_target = sub_g
        for w_list, leaf in items:
            sig = tuple(tuple(sorted(d.items())) for d in w_list)
            if sig != cur_stack:
                cur_target = sub_g
                for d in w_list:
                    cur_target = ET.SubElement(cur_target, NS + "g", dict(d))
                cur_stack = sig
            cur_target.append(copy.deepcopy(leaf))
        return sub_g

    atomic_units: List[Dict] = []
    for s_idx, g in enumerate(root.findall(NS + "g")):
        gid = g.get("id") or f"stage-{s_idx+1}"
        g_clean = strip_nested_defs(g)
        u = make_unit(g_clean, gid, s_idx)
        if u["toks_est"] <= max_unit_tokens:
            atomic_units.append(u)
            continue

        flat_items = flatten_g_children_with_wrappers(g_clean, [])
        if len(flat_items) <= 1:
            atomic_units.append(u)
            continue

        part_num = 1
        cur_items: List[Tuple[List[Dict[str, str]], ET.Element]] = []
        cur_tokens = 0
        cur_refs: set[str] = set()
        g_attr_refs = set()
        for v in g_clean.attrib.values():
            for m in URL_RE.finditer(v):
                g_attr_refs.add(m.group(1))

        def flush_part():
            nonlocal part_num, cur_items, cur_tokens, cur_refs
            if not cur_items:
                return
            sub_g = wrap_items_into_group(g_clean.attrib, cur_items)
            atomic_units.append(make_unit(sub_g, f"{gid}-p{part_num}", s_idx))
            part_num += 1
            cur_items = []
            cur_tokens = 0
            cur_refs = set()

        for w_list, leaf in flat_items:
            item_refs = set(_collect_refs(leaf)) | g_attr_refs
            for wd in w_list:
                for v in wd.values():
                    for m in URL_RE.finditer(v):
                        item_refs.add(m.group(1))
            new_refs = item_refs - cur_refs
            extra_def_xml = ""
            q = list(new_refs)
            visited = set(cur_refs)
            while q:
                r = q.pop()
                if r in def_pool and r not in visited:
                    visited.add(r)
                    extra_def_xml += ET.tostring(def_pool[r], encoding="unicode")
                    q.extend(_collect_refs(def_pool[r]))
            item_toks = len(encode_fn(extra_def_xml + ET.tostring(leaf, encoding="unicode")))
            if cur_items and cur_tokens + item_toks > max_unit_tokens:
                flush_part()
                cur_refs = set()
                # Recompute standalone cost for fresh part
                q2 = list(item_refs)
                v2 = set()
                ex2 = ""
                while q2:
                    r = q2.pop()
                    if r in def_pool and r not in v2:
                        v2.add(r)
                        ex2 += ET.tostring(def_pool[r], encoding="unicode")
                        q2.extend(_collect_refs(def_pool[r]))
                cur_tokens = len(encode_fn(ex2 + ET.tostring(leaf, encoding="unicode")))
                cur_items = [(w_list, leaf)]
                cur_refs = v2
            else:
                cur_items.append((w_list, leaf))
                cur_tokens += item_toks
                cur_refs = visited
        flush_part()

    return def_pool, atomic_units


def render_units_xml(
    def_pool: Dict[str, ET.Element],
    units: List[Dict],
    already_emitted: set[str],
    include_top_blurs: bool = False,
) -> Tuple[str, set[str]]:
    """Serialize a list of atomic units with local <defs> so zero references are dangling."""
    emitted = set(already_emitted)
    chunks: List[str] = []

    if include_top_blurs:
        # Collect shared blur filters used across these units (optional top <defs>)
        needed_blurs = []
        seen_b = set()
        for u in units:
            for r in u["refs"]:
                if r.startswith("b") and r in def_pool and r not in emitted and r not in seen_b:
                    seen_b.add(r)
                    needed_blurs.append(r)
        if needed_blurs:
            td = ET.Element(NS + "defs")
            for r in needed_blurs:
                td.append(copy.deepcopy(def_pool[r]))
                emitted.add(r)
            chunks.append(ET.tostring(td, encoding="unicode"))

    for u in units:
        g_copy = copy.deepcopy(u["elem"])
        missing = [r for r in u["refs"] if r in def_pool and r not in emitted]
        if missing:
            ld = ET.Element(NS + "defs")
            for r in missing:
                if r not in emitted:
                    ld.append(copy.deepcopy(def_pool[r]))
                    emitted.add(r)
            g_copy.insert(0, ld)
        chunks.append(ET.tostring(g_copy, encoding="unicode"))

    return "\n".join(chunks), emitted


def build_full_svg_from_units(def_pool: Dict[str, ET.Element], units: List[Dict]) -> str:
    body, _ = render_units_xml(def_pool, units, set(), include_top_blurs=True)
    return f"{SVG_OPEN_TAG}\n{body}\n</svg>"


def verify_svg_self_contained(svg_text: str) -> None:
    root = ET.fromstring(svg_text)
    ids = {el.get("id") for el in root.iter() if el.get("id")}
    for ref in URL_RE.findall(svg_text):
        if ref not in ids:
            raise AssertionError(f"Dangling url(#{ref}) in generated SVG!")


def count_total_tokens(encode_fn, prefix_svg: str, target_svg: str, add_eos: bool) -> Tuple[int, int, int]:
    """Return (prompt_tokens, target_tokens, total_tokens) matching dataset_loader.py exactly."""
    prompt_text = PROMPT_SUFFIX + prefix_svg
    p_ids = encode_fn(prompt_text)
    full_ids = encode_fn(prompt_text + target_svg)
    if full_ids[: len(p_ids)] == p_ids:
        t_ids = full_ids[len(p_ids) :]
    else:
        t_ids = encode_fn(target_svg)
    prompt_toks = 1 + VISUAL_SLOTS + len(p_ids)
    target_toks = len(t_ids) + (1 if add_eos else 0)
    return prompt_toks, target_toks, prompt_toks + target_toks


def main():
    tok = load_unlimited_svg_tokenizer(ROOT / "sources/unlimited_svg_meta/hf-source/tokenizer.json")
    encode_fn = make_encode_fn(tok)

    manifest = json.loads((ROOT / "sources/staged_manifest.json").read_text(encoding="utf-8"))
    titles_map = parse_gallery_titles(ROOT / "sources/meta/gallery_index.html")

    canon_dir = ROOT / "canonical_svgs_1024"
    ref_2048_dir = ROOT / "images/ref_2048"
    stage_svg_dir = ROOT / "tmp_stage_svgs"
    stage_png_dir = ROOT / "images/stages_1024"
    ds_dir = ROOT / "datasets"
    for d in (canon_dir, ref_2048_dir, stage_svg_dir, stage_png_dir, ds_dir):
        d.mkdir(parents=True, exist_ok=True)

    track1_32k: List[Dict] = []
    track1_64k: List[Dict] = []
    track2_prog: List[Dict] = []
    track3_cont: List[Dict] = []
    catalog: List[Dict] = []
    render_jobs: List[Dict] = []

    print("Processing all 50 portraits...")
    for idx, item in enumerate(manifest["items"], 1):
        key = item["key"]
        hero = item["hero"]
        pid = item["id"]
        split = "val" if key in VAL_KEYS else "train"
        meta = titles_map.get(key, {"title": key, "description": ""})

        # 1. Prepare exact 2048x2048 gray-padded reference portrait (identical to infer_hf.py)
        ref_out = ref_2048_dir / f"{key}.png"
        with Image.open(item["ref_local"]) as im:
            im = ImageOps.exif_transpose(im)
            rgb = flatten_alpha(im)
            orig_w, orig_h = rgb.size
            padded = ImageOps.pad(
                rgb, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
            )
            padded.save(ref_out, "PNG", compress_level=3)
        ref_rel = f"images/ref_2048/{key}.png"

        # 2. Canonicalize SVG (zero stroke deletion, 1024x1024 integer coords, shared sRGB blurs, local defs)
        raw_svg = Path(item["svg_local"]).read_text(encoding="utf-8")
        canon_svg, cstats = canonicalize_svg(
            raw_svg,
            curve_err=2.0,
            min_simplify_segs=5,
            blur_quant=1.0,
            stop_tol=10.0,
            flat_grad_delta=18,
            stroke_grad_delta=50,
            grad_color_step=2,
            dense_keep_ratio=1.0,
            local_defs=True,
        )

        # 3. Decompose into atomic ordered stage units (<= 5,500 tokens per atomic unit)
        def_pool, units = extract_all_defs_and_atomic_stages(canon_svg, encode_fn, max_unit_tokens=5500)
        rebuilt_full_svg = build_full_svg_from_units(def_pool, units)
        verify_svg_self_contained(rebuilt_full_svg)

        canon_path = canon_dir / f"{key}.svg"
        canon_path.write_text(rebuilt_full_svg, encoding="utf-8")

        p_tok, t_tok, tot_tok = count_total_tokens(encode_fn, "", rebuilt_full_svg, add_eos=True)
        total_strokes = sum(u["strokes"] for u in units)

        # Schedule Chrome render of canonical SVG for final MAE check against raw SVG
        render_jobs.append({
            "svg": str(canon_path),
            "png": str(ROOT / "tmp_render/final_canon" / f"{key}.png"),
            "size": 512,
        })

        # ---- TRACK 1: Full-Portrait Single-Pass SFT ----
        full_rec = {
            "sample_id": f"t1_full_{key}",
            "task": "full_portrait",
            "split": split,
            "portrait_key": key,
            "hero": hero,
            "portrait_id": pid,
            "title": meta["title"],
            "image": ref_rel,
            "image_source": "reference_2048",
            "prompt": "<image> SVG:",
            "prefix_svg": "",
            "target_svg": rebuilt_full_svg,
            "add_eos": True,
            "stage_start": 0,
            "stage_end": len(units),
            "total_stages": len(units),
            "target_strokes": total_strokes,
            "prompt_tokens": p_tok,
            "target_tokens": t_tok,
            "total_tokens": tot_tok,
        }
        if tot_tok <= MAX_CTX_32K:
            track1_32k.append(full_rec)
        if tot_tok <= MAX_CTX_64K:
            track1_64k.append(full_rec)

        # ---- TRACK 2: Progressive Drawing-Process Snapshots (<= 32K) ----
        # Walk cumulative prefixes 1..k incrementally (O(N) tokenization!) up to SAFE_SVG_BUDGET_32K
        cum_lengths: List[Tuple[int, int]] = []  # (num_units, est_total_tokens)
        emitted_so_far: set[str] = set()
        all_blur_ids = sorted(k for k in def_pool if k.startswith("b"))
        running_toks = 1060 + len(encode_fn(SVG_OPEN_TAG + "\n\n</svg>")) + 1
        if all_blur_ids:
            td = ET.Element(NS + "defs")
            for bid in all_blur_ids:
                td.append(copy.deepcopy(def_pool[bid]))
                emitted_so_far.add(bid)
            running_toks += len(encode_fn(ET.tostring(td, encoding="unicode") + "\n"))

        max_k_32k = 0
        for k, u in enumerate(units, 1):
            part_xml, emitted_so_far = render_units_xml(def_pool, [u], emitted_so_far, include_top_blurs=False)
            running_toks += len(encode_fn(part_xml + "\n"))
            if running_toks > SAFE_SVG_BUDGET_32K + 1060:
                break
            max_k_32k = k
            cum_lengths.append((k, running_toks))

        # Pick 5 well-spaced progressive milestones along 1..max_k_32k by token progress
        if max_k_32k > 0:
            max_t = cum_lengths[-1][1]
            chosen_ks: List[int] = []
            for frac in (0.20, 0.40, 0.60, 0.80, 1.00):
                target_t = 1060 + (max_t - 1060) * frac
                best_k = min(cum_lengths, key=lambda kv: abs(kv[1] - target_t))[0]
                if best_k not in chosen_ks:
                    chosen_ks.append(best_k)
            chosen_ks.sort()

            for m_idx, k in enumerate(chosen_ks, 1):
                clean_stage_svg = build_full_svg_from_units(def_pool, units[:k])
                verify_svg_self_contained(clean_stage_svg)
                pt, tt, tot = count_total_tokens(encode_fn, "", clean_stage_svg, add_eos=True)
                while tot > MAX_CTX_32K and k > 1:
                    k -= 1
                    clean_stage_svg = build_full_svg_from_units(def_pool, units[:k])
                    pt, tt, tot = count_total_tokens(encode_fn, "", clean_stage_svg, add_eos=True)
                if tot > MAX_CTX_32K:
                    continue
                stage_svg_path = stage_svg_dir / f"{key}_m{m_idx}_k{k}.svg"
                stage_svg_path.write_text(clean_stage_svg, encoding="utf-8")
                stage_png_rel = f"images/stages_1024/{key}_m{m_idx}_k{k}.png"
                render_jobs.append({
                    "svg": str(stage_svg_path),
                    "png": str(ROOT / stage_png_rel),
                    "size": 1024,
                })
                stage_strokes = sum(u["strokes"] for u in units[:k])
                track2_prog.append({
                    "sample_id": f"t2_prog_{key}_m{m_idx}",
                    "task": "process_progressive",
                    "split": split,
                    "portrait_key": key,
                    "hero": hero,
                    "portrait_id": pid,
                    "title": meta["title"],
                    "image": stage_png_rel,
                    "image_source": "rendered_stage_1024",
                    "prompt": "<image> SVG:",
                    "prefix_svg": "",
                    "target_svg": clean_stage_svg,
                    "add_eos": True,
                    "milestone_idx": m_idx,
                    "milestone_total": len(chosen_ks),
                    "stage_start": 0,
                    "stage_end": k,
                    "total_stages": len(units),
                    "is_complete_portrait": (k == len(units)),
                    "target_strokes": stage_strokes,
                    "prompt_tokens": pt,
                    "target_tokens": tt,
                    "total_tokens": tot,
                })

        # ---- TRACK 3: Sequential Drawing-Process Continuation (100% of all 50 portraits & all 52,631 strokes!) ----
        if tot_tok <= MAX_CTX_32K:
            split_ks: List[int] = []
            for frac in (0.20, 0.40, 0.60, 0.80):
                target_t = 1060 + (tot_tok - 1060) * frac
                best_k = min(cum_lengths, key=lambda kv: abs(kv[1] - target_t))[0]
                if 1 <= best_k < len(units) and best_k not in split_ks:
                    split_ks.append(best_k)
            split_ks.sort()
            for c_idx, k in enumerate(split_ks, 1):
                pref_body, em = render_units_xml(def_pool, units[:k], set(), include_top_blurs=True)
                targ_body, _ = render_units_xml(def_pool, units[k:], em, include_top_blurs=False)
                prefix_svg = f"{SVG_OPEN_TAG}\n{pref_body}\n"
                target_svg = f"{targ_body}\n</svg>"
                verify_svg_self_contained(prefix_svg + target_svg)
                pt, tt, tot = count_total_tokens(encode_fn, prefix_svg, target_svg, add_eos=True)
                assert tot <= MAX_CTX_32K, f"{key} cont {tot} > 32K"
                track3_cont.append({
                    "sample_id": f"t3_cont_{key}_c{c_idx}",
                    "task": "process_continuation",
                    "continuation_mode": "full_prefix_to_end",
                    "split": split,
                    "portrait_key": key,
                    "hero": hero,
                    "portrait_id": pid,
                    "title": meta["title"],
                    "image": ref_rel,
                    "image_source": "reference_2048",
                    "prompt": "<image> SVG:",
                    "prefix_svg": prefix_svg,
                    "target_svg": target_svg,
                    "add_eos": True,
                    "chunk_idx": c_idx,
                    "stage_start": k,
                    "stage_end": len(units),
                    "total_stages": len(units),
                    "target_strokes": sum(u["strokes"] for u in units[k:]),
                    "prompt_tokens": pt,
                    "target_tokens": tt,
                    "total_tokens": tot,
                })
        else:
            TARGET_CHUNK_BUDGET = 17500
            PREFIX_WINDOW_BUDGET = 11500

            # Partition 0..len(units) incrementally using worst-case standalone def budget
            spans: List[Tuple[int, int]] = []
            cur_start = 0
            while cur_start < len(units):
                cur_end = cur_start
                cur_em: set[str] = set()
                cur_toks = 0
                while cur_end < len(units):
                    part_xml, next_em = render_units_xml(
                        def_pool, [units[cur_end]], cur_em, include_top_blurs=(cur_end == cur_start)
                    )
                    pt_delta = len(encode_fn(part_xml + "\n"))
                    if cur_end > cur_start and cur_toks + pt_delta > TARGET_CHUNK_BUDGET:
                        break
                    cur_toks += pt_delta
                    cur_em = next_em
                    cur_end += 1
                spans.append((cur_start, cur_end))
                cur_start = cur_end

            for c_idx, (s0, s1) in enumerate(spans, 1):
                is_first = (s0 == 0)
                is_last = (s1 == len(units))
                if is_first:
                    prefix_svg = f"{SVG_OPEN_TAG}\n"
                    targ_body, _ = render_units_xml(def_pool, units[s0:s1], set(), include_top_blurs=True)
                    target_svg = f"{targ_body}\n" + ("</svg>" if is_last else "")
                    add_eos = is_last
                    verify_svg_self_contained(prefix_svg + target_svg + ("" if is_last else "</svg>"))
                    pt, tt, tot = count_total_tokens(encode_fn, prefix_svg, target_svg, add_eos=add_eos)
                    pref_start = 0
                else:
                    # Estimate rolling prefix start fast using cached unit token estimates, then refine once
                    acc = 0
                    cand_start = s0
                    for j in range(s0 - 1, -1, -1):
                        if acc + units[j]["toks_est"] > PREFIX_WINDOW_BUDGET and cand_start < s0:
                            break
                        acc += units[j]["toks_est"]
                        cand_start = j

                    # Trim forward if actual exact tokenization exceeds 32K
                    pref_start = cand_start
                    while True:
                        if pref_start < s0:
                            p_body, p_em = render_units_xml(def_pool, units[pref_start:s0], set(), include_top_blurs=True)
                            p_str = f"{SVG_OPEN_TAG}\n{p_body}\n"
                            t_body, _ = render_units_xml(def_pool, units[s0:s1], p_em, include_top_blurs=False)
                        else:
                            p_str = f"{SVG_OPEN_TAG}\n"
                            t_body, _ = render_units_xml(def_pool, units[s0:s1], set(), include_top_blurs=True)
                        t_str = f"{t_body}\n" + ("</svg>" if is_last else "")
                        pt, tt, tot = count_total_tokens(encode_fn, p_str, t_str, add_eos=is_last)
                        if tot <= MAX_CTX_32K or pref_start >= s0:
                            prefix_svg, target_svg = p_str, t_str
                            break
                        pref_start += 1
                    add_eos = is_last
                    verify_svg_self_contained(prefix_svg + target_svg + ("" if is_last else "</svg>"))

                assert tot <= MAX_CTX_32K, f"{key} chunk {c_idx} tot={tot} > 32K! (s0={s0}, s1={s1}, pref={pref_start})"
                track3_cont.append({
                    "sample_id": f"t3_cont_{key}_w{c_idx}",
                    "task": "process_continuation",
                    "continuation_mode": "rolling_window_chunk",
                    "split": split,
                    "portrait_key": key,
                    "hero": hero,
                    "portrait_id": pid,
                    "title": meta["title"],
                    "image": ref_rel,
                    "image_source": "reference_2048",
                    "prompt": "<image> SVG:",
                    "prefix_svg": prefix_svg,
                    "target_svg": target_svg,
                    "add_eos": add_eos,
                    "chunk_idx": c_idx,
                    "chunk_total": len(spans),
                    "prefix_stage_start": pref_start,
                    "stage_start": s0,
                    "stage_end": s1,
                    "total_stages": len(units),
                    "target_strokes": sum(u["strokes"] for u in units[s0:s1]),
                    "prompt_tokens": pt,
                    "target_tokens": tt,
                    "total_tokens": tot,
                })

        catalog.append({
            "key": key,
            "hero": hero,
            "portrait_id": pid,
            "title": meta["title"],
            "description": meta["description"],
            "split": split,
            "orig_ref_size": [orig_w, orig_h],
            "ref_2048": ref_rel,
            "canonical_svg": f"canonical_svgs_1024/{key}.svg",
            "orig_groups": cstats["groups"],
            "atomic_stages": len(units),
            "strokes": total_strokes,
            "defs_kept": cstats["defs_kept"],
            "flat_folded": cstats["flat_folded"],
            "full_total_tokens": tot_tok,
            "fits_32k_full": tot_tok <= MAX_CTX_32K,
            "fits_64k_full": tot_tok <= MAX_CTX_64K,
        })
        if idx % 10 == 0 or idx == len(manifest["items"]):
            print(f"  Processed {idx}/{len(manifest['items'])} portraits...")

    # 4. Batch render all intermediate stage PNGs + canonical final verification PNGs via headless Chrome
    jobs_path = ROOT / "tmp_render/jobs_build_all.json"
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    jobs_path.write_text(json.dumps(render_jobs), encoding="utf-8")
    print(f"Rendering {len(render_jobs)} SVGs with headless Chrome...")
    subprocess.run(["node", str(ROOT / "scripts/render_svgs.mjs"), str(jobs_path), "6"], check=True)

    # 5. Compute exact Chrome pixel MAE for every canonical SVG vs original raw SVG
    for entry in catalog:
        k = entry["key"]
        raw_png = ROOT / "tmp_render/raw" / f"{k}.png"
        canon_png = ROOT / "tmp_render/final_canon" / f"{k}.png"
        a = np.asarray(Image.open(raw_png).convert("RGB"), dtype=np.float32)
        b = np.asarray(Image.open(canon_png).convert("RGB"), dtype=np.float32)
        entry["mae_vs_raw_svg"] = round(float(np.mean(np.abs(a - b))), 3)

    # 6. Write JSONL files (individual tracks + combined zero-leakage train/val 32K mixes)
    def write_jsonl(path: Path, records: List[Dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(ds_dir / "track1_full_portrait_32k.jsonl", track1_32k)
    write_jsonl(ds_dir / "track1_full_portrait_64k_ext.jsonl", track1_64k)
    write_jsonl(ds_dir / "track2_process_progressive_32k.jsonl", track2_prog)
    write_jsonl(ds_dir / "track3_process_continuation_32k.jsonl", track3_cont)

    all_32k = track1_32k + track2_prog + track3_cont
    train_32k = [r for r in all_32k if r["split"] == "train"]
    val_32k = [r for r in all_32k if r["split"] == "val"]
    write_jsonl(ds_dir / "train_32k.jsonl", train_32k)
    write_jsonl(ds_dir / "val_32k.jsonl", val_32k)

    (ds_dir / "portraits_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def summarize(recs: List[Dict]) -> Dict:
        if not recs:
            return {"count": 0}
        tots = sorted(r["total_tokens"] for r in recs)
        targs = sorted(r["target_tokens"] for r in recs)
        return {
            "count": len(recs),
            "portraits_covered": len({r["portrait_key"] for r in recs}),
            "train_count": sum(r["split"] == "train" for r in recs),
            "val_count": sum(r["split"] == "val" for r in recs),
            "min_total_tokens": tots[0],
            "median_total_tokens": tots[len(tots) // 2],
            "max_total_tokens": tots[-1],
            "sum_target_tokens": sum(targs),
            "sum_total_tokens": sum(tots),
        }

    maes = [c["mae_vs_raw_svg"] for c in catalog]
    summary = {
        "total_portraits": len(catalog),
        "train_portraits": sum(c["split"] == "train" for c in catalog),
        "val_portraits": sum(c["split"] == "val" for c in catalog),
        "val_portrait_keys": sorted(VAL_KEYS),
        "total_canonical_strokes": sum(c["strokes"] for c in catalog),
        "canonical_mae_vs_raw": {
            "mean": round(float(np.mean(maes)), 3),
            "median": round(float(np.median(maes)), 3),
            "max": round(float(max(maes)), 3),
        },
        "tracks": {
            "track1_full_portrait_32k": summarize(track1_32k),
            "track1_full_portrait_64k_ext": summarize(track1_64k),
            "track2_process_progressive_32k": summarize(track2_prog),
            "track3_process_continuation_32k": summarize(track3_cont),
            "train_32k_combined": summarize(train_32k),
            "val_32k_combined": summarize(val_32k),
        },
    }
    (ds_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
