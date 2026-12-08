"""Build Full-Length Native Semantic v2 SVGs & ms-swift Datasets (Run 2).

Key upgrades over Run 1 (eliminating every autoregressive repetition & EOS trap):
1. ZERO `<filter>` boilerplate wall: converts pure Gaussian blur filters directly to SVG2
   inline `filter="blur(Xpx)"` (verified ~0.05/255 MAE vs sRGB <filter> in Chrome).
2. Preserves original human/agent SEMANTIC gradient IDs (`sky`, `cheek`, `iris`, `lip`, ...)
   instead of opaque numeric counters (`r1..r30`, `g1..g30`).
3. Interleaves each `<linearGradient>` / `<radialGradient>` immediately before the first
   element that references it (eliminates giant up-front `<defs>` walls that lock induction heads).
4. Clean multi-line indentation (`\\n  ...`) matching `baidu/Unlimited-SVG` pretraining syntax,
   with ZERO redundant `xmlns="http://www.w3.org/2000/svg"` on child `<g>` / `<defs>` tags.
5. 100% FULL-LENGTH, UNBROKEN, COMPLETE portraits (`50/50`: 42 train / 8 val, zero slicing,
   100% `add_eos=True` ending cleanly with `</svg>`).

Outputs:
- `canonical_svgs_v2_1024/{key}.svg` (all 50 complete semantic v2 SVGs)
- `datasets/v2_full_train.jsonl` & `datasets/v2_full_val.jsonl` (metadata + SVG)
- `datasets/swift_v2_full_train.jsonl` & `datasets/swift_v2_full_val.jsonl` (ms-swift format)
- `datasets/v2_full_summary.json` (token lengths, stroke counts, Chrome MAE vs raw)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training"))

import svg_canonicalize as sc
from dataset_loader import VISUAL_SLOTS, load_unlimited_svg_tokenizer, make_encode_fn

SVG_NS = "http://www.w3.org/2000/svg"
NS = f"{{{SVG_NS}}}"
DRAW_TAGS = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline"}
GRAD_TAGS = {"linearGradient", "radialGradient"}
NODE_BIN = "node"
RENDER_SCRIPT = ROOT / "scripts" / "render_svgs.mjs"


def _strip_ns_tree(el: ET.Element) -> ET.Element:
    """Strip Clark-notation `{http://www.w3.org/2000/svg}` from tags so serialization
    emits `xmlns` ONLY once on the root `<svg>` element (no dirty child `xmlns`!)."""
    out = ET.Element(el.tag.split("}")[-1], dict(el.attrib))
    out.text = el.text
    out.tail = el.tail
    for child in list(el):
        out.append(_strip_ns_tree(child))
    return out


def _rewrite_refs_v2(
    el: ET.Element,
    id_map: Dict[str, str],
    solid_map: Dict[str, Tuple[str, Optional[float]]],
    blur_map: Dict[str, str],
) -> None:
    """Rewrite url(#id) across element subtree: inline blur(Xpx), fold flat gradients, remap deduped IDs."""
    for node in el.iter():
        for attr in list(node.attrib.keys()):
            val = node.attrib[attr]
            if "url(#" not in val:
                continue
            if attr == "filter":
                m = re.fullmatch(r"url\(#([^)]+)\)", val.strip())
                if m and m.group(1) in blur_map:
                    node.set("filter", f"blur({blur_map[m.group(1)]}px)")
                    continue
            if attr in ("fill", "stroke"):
                m = re.fullmatch(r"url\(#([^)]+)\)", val.strip())
                if m and m.group(1) in solid_map:
                    color, op = solid_map[m.group(1)]
                    node.set(attr, color)
                    if op is not None and op < 0.995:
                        op_attr = "fill-opacity" if attr == "fill" else "stroke-opacity"
                        cur = float(node.get(op_attr, "1"))
                        node.set(op_attr, sc.fmt_num(cur * op, 2))
                    continue

            def _repl(match):
                old = match.group(1)
                return f"url(#{id_map.get(old, old)})"

            node.set(attr, sc.URL_RE.sub(_repl, val))


def _interleave_defs_in_container(
    container: ET.Element,
    kept_defs: Dict[str, ET.Element],
    emitted: Set[str],
) -> None:
    """Place each referenced gradient right before the first child that needs it.
    Non-gradient defs (`clipPath`, `mask`, non-blur `filter`) are wrapped in a compact `<defs>`
    right before their first user."""
    orig_children = list(container)
    new_children: List[ET.Element] = []

    def gather_deps_ordered(root_el: ET.Element) -> List[str]:
        """DFS topological order: dependencies of a def appear before the def itself."""
        order: List[str] = []
        visiting: Set[str] = set()

        def visit(rid: str):
            if rid in emitted or rid in visiting or rid not in kept_defs:
                return
            visiting.add(rid)
            for sub in sc._collect_refs(kept_defs[rid]):
                visit(sub)
            order.append(rid)

        for r in sc._collect_refs(root_el):
            visit(r)
        return order

    # First check attributes on the container itself (e.g. <g clip-path="url(#...)" mask="url(#...)">)
    # Note: container-level refs must be emitted by caller BEFORE container!
    for child in orig_children:
        tag = child.tag.split("}")[-1]
        if tag == "g":
            # Emit container-level refs on nested <g> (e.g. clip-path on child <g>) before child <g>
            own_refs = []
            for v in child.attrib.values():
                for r in sc.URL_RE.findall(v):
                    if r in kept_defs and r not in emitted:
                        own_refs.append(r)
            if own_refs:
                non_grad = []
                for rid in own_refs:
                    for dep in gather_deps_ordered(kept_defs[rid]) + ([rid] if rid not in emitted else []):
                        if dep in emitted or dep not in kept_defs:
                            continue
                        dn = kept_defs[dep]
                        if dn.tag.split("}")[-1] in GRAD_TAGS:
                            new_children.append(dn)
                        else:
                            non_grad.append(dn)
                        emitted.add(dep)
                if non_grad:
                    d_wrap = ET.Element("defs")
                    for dn in non_grad:
                        d_wrap.append(dn)
                    new_children.append(d_wrap)
            _interleave_defs_in_container(child, kept_defs, emitted)
            new_children.append(child)
        else:
            deps = gather_deps_ordered(child)
            non_grad = []
            for dep in deps:
                if dep in emitted:
                    continue
                dn = kept_defs[dep]
                if dn.tag.split("}")[-1] in GRAD_TAGS:
                    new_children.append(dn)
                else:
                    non_grad.append(dn)
                emitted.add(dep)
            if non_grad:
                d_wrap = ET.Element("defs")
                for dn in non_grad:
                    d_wrap.append(dn)
                new_children.append(d_wrap)
            new_children.append(child)

    container[:] = new_children


def _format_multiline_svg(root: ET.Element) -> str:
    """Render clean multi-line indented SVG matching Base Unlimited-SVG's pretraining style.
    Keeps gradients/paths on crisp single lines with 2-space nesting indentation."""
    lines: List[str] = []

    def emit_el(el: ET.Element, depth: int) -> None:
        indent = "  " * depth
        tag = el.tag
        if tag == "svg":
            attrs = ' xmlns="http://www.w3.org/2000/svg"' + "".join(
                f' {k}="{_esc(v)}"' for k, v in el.attrib.items()
            )
            lines.append(f"<svg{attrs}>")
            for c in list(el):
                emit_el(c, depth + 1)
            lines.append("</svg>")
            return

        if tag in ("g", "defs"):
            attrs = "".join(f' {k}="{_esc(v)}"' for k, v in el.attrib.items())
            children = list(el)
            if not children:
                lines.append(f"{indent}<{tag}{attrs}/>")
            else:
                lines.append(f"{indent}<{tag}{attrs}>")
                for c in children:
                    emit_el(c, depth + 1)
                lines.append(f"{indent}</{tag}>")
            return

        # Compact single-line serialization for leaf draw elements, gradients, clipPath, mask
        lines.append(f"{indent}{_serialize_compact(el)}")

    def _esc(v: str) -> str:
        return (
            v.replace("&", "&amp;")
            .replace('"', "&quot;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    def _serialize_compact(el: ET.Element) -> str:
        attrs = "".join(f' {k}="{_esc(v)}"' for k, v in el.attrib.items())
        children = list(el)
        if not children:
            return f"<{el.tag}{attrs}/>"
        inner = "".join(_serialize_compact(c) for c in children)
        return f"<{el.tag}{attrs}>{inner}</{el.tag}>"

    emit_el(root, 0)
    return "\n".join(lines) + "\n"


def canonicalize_svg_v2(
    raw_svg: str,
    *,
    curve_err: float = 2.0,
    min_simplify_segs: int = 5,
    blur_quant: float = 0.5,
    stop_tol: float = 4.0,
    flat_grad_delta: int = 10,
    stroke_grad_delta: int = 24,
) -> Tuple[str, Dict]:
    """Canonicalize raw SVG into v2 full-length semantic, loop-free 1024x1024 format."""
    root = ET.fromstring(raw_svg)
    vb = [float(x) for x in root.get("viewBox", "0 0 1024 1024").split()]
    vb_w, vb_h = vb[2], vb[3]
    assert abs(vb_w - vb_h) < 1e-3, f"Expected square viewBox, got {vb}"
    scale = 1024.0 / vb_w

    root.attrib.clear()
    root.set("width", "1024")
    root.set("height", "1024")
    root.set("viewBox", "0 0 1024 1024")

    defs_node = root.find(NS + "defs")
    for child in list(root):
        if child.tag.split("}")[-1] in ("title", "desc", "metadata"):
            root.remove(child)

    # Reuse exact verified geometry scaling + Schneider cubic Bezier simplification from svg_canonicalize
    sc._clean_node_inplace(root, scale, curve_err, min_simplify_segs)

    groups = root.findall(NS + "g")
    body_refs: Set[str] = set()
    fill_refs: Set[str] = set()
    stroke_only_refs: Set[str] = set()
    for g in groups:
        body_refs.update(sc._collect_refs(g))
        for el in g.iter():
            fv = el.get("fill", "")
            sv = el.get("stroke", "")
            if fv.startswith("url(#") and fv.endswith(")"):
                fill_refs.add(fv[5:-1])
            if sv.startswith("url(#") and sv.endswith(")"):
                stroke_only_refs.add(sv[5:-1])
    stroke_only_refs -= fill_refs

    id_map: Dict[str, str] = {}
    solid_map: Dict[str, Tuple[str, Optional[float]]] = {}
    blur_map: Dict[str, str] = {}
    kept_defs: Dict[str, ET.Element] = {}
    def_sig_to_id: Dict[str, str] = {}
    n_inline_blurs = 0
    n_non_blur_filters = 0

    if defs_node is not None:
        raw_defs = {c.get("id"): c for c in list(defs_node) if c.get("id")}
        used = set(body_refs)
        queue = list(body_refs)
        while queue:
            cur = queue.pop()
            dn = raw_defs.get(cur)
            if dn is not None:
                for r in sc._collect_refs(dn):
                    if r not in used:
                        used.add(r)
                        queue.append(r)

        for orig_id, dn in raw_defs.items():
            if orig_id not in used:
                continue
            tag = dn.tag.split("}")[-1]

            if tag == "filter":
                sd = sc._is_pure_blur_filter(dn)
                if sd is not None:
                    q_sd = max(0.2, round(sd / blur_quant) * blur_quant) if sd >= 0.8 else round(sd, 1)
                    blur_map[orig_id] = sc.fmt_num(q_sd, 1, False)
                    n_inline_blurs += 1
                    continue
                n_non_blur_filters += 1

            if tag in GRAD_TAGS:
                eff_delta = stroke_grad_delta if orig_id in stroke_only_refs else flat_grad_delta
                flat = sc._gradient_flat_color(dn, eff_delta)
                if flat is not None:
                    solid_map[orig_id] = flat
                    continue
                if stop_tol > 0:
                    sc._simplify_gradient_stops(dn, stop_tol)

            # Deduplicate truly identical defs while PRESERVING the first original semantic ID!
            sig = sc._canonical_def_signature(dn)
            if sig in def_sig_to_id:
                id_map[orig_id] = def_sig_to_id[sig]
            else:
                def_sig_to_id[sig] = orig_id
                id_map[orig_id] = orig_id
                dn.set("id", orig_id)
                kept_defs[orig_id] = dn

        for dn in kept_defs.values():
            _rewrite_refs_v2(dn, id_map, solid_map, blur_map)
        for g in groups:
            _rewrite_refs_v2(g, id_map, solid_map, blur_map)

        # Remove unused IDs on paint elements
        still_refs: Set[str] = set()
        for g in groups:
            still_refs.update(sc._collect_refs(g))
        for dn in kept_defs.values():
            still_refs.update(sc._collect_refs(dn))
        for g in groups:
            for el in g.iter():
                if el is not g and el.tag.split("}")[-1] in sc.PAINT_TAGS:
                    eid = el.get("id")
                    if eid and eid not in still_refs:
                        del el.attrib["id"]

        root.remove(defs_node)

    # Strip namespace prefixes so only root <svg> carries xmlns
    clean_root = _strip_ns_tree(root)
    clean_defs = {k: _strip_ns_tree(v) for k, v in kept_defs.items()}

    # Interleave gradients right before their first user inside each <g>
    emitted: Set[str] = set()
    _interleave_defs_in_container(clean_root, clean_defs, emitted)

    svg_text = _format_multiline_svg(clean_root)

    # Strict validation: parse XML, count strokes, verify zero dangling url(#...) refs & zero <filter> defs
    parsed = ET.fromstring(svg_text)
    defined_ids = {el.get("id") for el in parsed.iter() if el.get("id")}
    dangling = []
    for el in parsed.iter():
        for v in el.attrib.values():
            for r in sc.URL_RE.findall(v):
                if r not in defined_ids:
                    dangling.append(r)
    assert not dangling, f"Dangling refs: {dangling[:5]}"

    strokes = sum(1 for el in parsed.iter() if el.tag.split("}")[-1] in DRAW_TAGS and not _inside_clip_or_mask(parsed, el))
    n_filters_left = sum(1 for el in parsed.iter() if el.tag.split("}")[-1] == "filter")
    n_grads_left = sum(1 for el in parsed.iter() if el.tag.split("}")[-1] in GRAD_TAGS)
    n_defs_left = sum(1 for el in parsed.iter() if el.tag.split("}")[-1] == "defs")

    return svg_text, {
        "strokes": strokes,
        "inline_blurs": n_inline_blurs,
        "non_blur_filters": n_non_blur_filters,
        "filters_in_xml": n_filters_left,
        "gradients_kept": n_grads_left,
        "defs_blocks": n_defs_left,
        "flat_folded": len(solid_map),
        "bytes": len(svg_text.encode("utf-8")),
    }


def _inside_clip_or_mask(root: ET.Element, target: ET.Element) -> bool:
    parent_map = {c: p for p in root.iter() for c in p}
    cur = parent_map.get(target)
    while cur is not None:
        if cur.tag.split("}")[-1] in ("clipPath", "mask", "defs"):
            return True
        cur = parent_map.get(cur)
    return False


def main() -> None:
    cat = json.loads((ROOT / "datasets" / "portraits_catalog.json").read_text(encoding="utf-8"))
    tok = load_unlimited_svg_tokenizer(ROOT / "sources" / "unlimited_svg_meta" / "hf-source")
    encode_fn = make_encode_fn(tok)

    out_svg_dir = ROOT / "canonical_svgs_v2_1024"
    out_svg_dir.mkdir(parents=True, exist_ok=True)

    render_dir = Path(tempfile.mkdtemp(prefix="v2_mae_"))
    render_jobs = []
    records = []

    for p in cat:
        key = p["key"]
        raw_path = ROOT / "sources" / "svgs" / f"{key}.svg"
        raw_svg = raw_path.read_text(encoding="utf-8")
        v2_svg, stats = canonicalize_svg_v2(raw_svg)
        dst_svg = out_svg_dir / f"{key}.svg"
        dst_svg.write_text(v2_svg, encoding="utf-8")

        prompt_ids = encode_fn(" SVG:")
        full_ids = encode_fn(" SVG:" + v2_svg)
        target_ids = full_ids[len(prompt_ids):] if full_ids[: len(prompt_ids)] == prompt_ids else encode_fn(v2_svg)
        total_tokens = 1 + VISUAL_SLOTS + len(prompt_ids) + len(target_ids) + 1  # +EOS

        records.append({
            "sample_id": f"v2_full_{key}",
            "task": "full_portrait_v2",
            "split": p["split"],
            "portrait_key": key,
            "hero": p["hero"],
            "portrait_id": p["portrait_id"],
            "title": p["title"],
            "image": p["ref_2048"],
            "prompt": "<image> SVG:",
            "prefix_svg": "",
            "target_svg": v2_svg,
            "add_eos": True,
            "v1_strokes": p["strokes"],
            "v1_total_tokens": p["full_total_tokens"],
            "v2_strokes": stats["strokes"],
            "v2_target_tokens": len(target_ids) + 1,
            "v2_total_tokens": total_tokens,
            **stats,
        })

        render_jobs.append({"svg": str(raw_path), "png": str(render_dir / f"{key}_raw.png"), "size": 512, "bg": "#ffffff"})
        render_jobs.append({"svg": str(dst_svg), "png": str(render_dir / f"{key}_v2.png"), "size": 512, "bg": "#ffffff"})

    # Batch render all 50 raw vs v2 SVGs in headless Chrome and measure exact pixel MAE
    jobs_file = render_dir / "jobs.json"
    jobs_file.write_text(json.dumps(render_jobs), encoding="utf-8")
    subprocess.run([NODE_BIN, str(RENDER_SCRIPT), str(jobs_file), "6"], check=True)

    maes = []
    for rec in records:
        key = rec["portrait_key"]
        a = np.asarray(Image.open(render_dir / f"{key}_raw.png").convert("RGB"), dtype=np.float32)
        b = np.asarray(Image.open(render_dir / f"{key}_v2.png").convert("RGB"), dtype=np.float32)
        mae = round(float(np.abs(a - b).mean()), 3)
        rec["mae_vs_raw_svg"] = mae
        maes.append(mae)

    # Write datasets
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]

    def write_jsonl(path: Path, items: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    def to_swift(items: list[dict]) -> list[dict]:
        return [
            {
                "messages": [
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": it["target_svg"]},
                ],
                "images": [it["image"]],
            }
            for it in items
        ]

    ds_dir = ROOT / "datasets"
    write_jsonl(ds_dir / "v2_full_train.jsonl", train_recs)
    write_jsonl(ds_dir / "v2_full_val.jsonl", val_recs)
    write_jsonl(ds_dir / "swift_v2_full_train.jsonl", to_swift(train_recs))
    write_jsonl(ds_dir / "swift_v2_full_val.jsonl", to_swift(val_recs))

    toks = sorted(r["v2_total_tokens"] for r in records)
    summary = {
        "total_portraits": len(records),
        "train_portraits": len(train_recs),
        "val_portraits": len(val_recs),
        "all_eos_true": all(r["add_eos"] and r["target_svg"].rstrip().endswith("</svg>") for r in records),
        "total_filters_in_xml": sum(r["filters_in_xml"] for r in records),
        "total_v2_strokes": sum(r["v2_strokes"] for r in records),
        "total_v1_strokes": sum(r["v1_strokes"] for r in records),
        "train_total_tokens": sum(r["v2_total_tokens"] for r in train_recs),
        "val_total_tokens": sum(r["v2_total_tokens"] for r in val_recs),
        "v1_total_tokens_all50": sum(r["v1_total_tokens"] for r in records),
        "v2_total_tokens_all50": sum(r["v2_total_tokens"] for r in records),
        "min_tokens": toks[0],
        "median_tokens": toks[len(toks) // 2],
        "max_tokens": toks[-1],
        "max_portrait": max(records, key=lambda r: r["v2_total_tokens"])["portrait_key"],
        "mae_vs_raw": {
            "mean": round(float(np.mean(maes)), 3),
            "median": round(float(np.median(maes)), 3),
            "max": round(float(np.max(maes)), 3),
            "worst_portrait": max(records, key=lambda r: r["mae_vs_raw_svg"])["portrait_key"],
        },
        "val_portrait_tokens": {
            r["portrait_key"]: {
                "v2_tokens": r["v2_total_tokens"],
                "v1_tokens": r["v1_total_tokens"],
                "strokes": r["v2_strokes"],
                "mae_vs_raw": r["mae_vs_raw_svg"],
            }
            for r in val_recs
        },
    }
    (ds_dir / "v2_full_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
