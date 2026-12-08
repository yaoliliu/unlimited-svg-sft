"""Canonicalize portrait SVGs into baidu/Unlimited-SVG 1024x1024 native style.

Features:
- Uniform scaling to viewBox="0 0 1024 1024" with integer coordinates
- Shared global Gaussian blur filter deduplication (preserves sRGB filtering)
- Unused-def pruning, identical-def deduplication, short ID renaming
- Adaptive Schneider cubic Bezier simplification ONLY on over-subdivided subpaths
- Optional 32K token-budget compaction (flat-gradient folding + dense micro-hair thinning)
- Optional per-stage local-<defs> placement so every prefix stage 1..k is 100% self-contained
"""
from __future__ import annotations

import copy
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np

SVG_NS = "http://www.w3.org/2000/svg"
NS = f"{{{SVG_NS}}}"
ET.register_namespace("", SVG_NS)

PAINT_TAGS = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "use"}
CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
URL_RE = re.compile(r"url\(#([^)]+)\)")
TF_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")


def fmt_int(v: float) -> str:
    iv = int(round(v))
    return "0" if iv == 0 else str(iv)


def fmt_num(v: float, dec: int = 2, strip_lead_zero: bool = True) -> str:
    if abs(v) < 10 ** (-(dec + 1)):
        return "0"
    s = f"{v:.{dec}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s == "-0":
        return "0"
    if strip_lead_zero:
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
    return s


def parse_hex(c: str) -> Optional[Tuple[int, int, int]]:
    c = c.strip().lower()
    if not c.startswith("#"):
        return None
    h = c[1:]
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        return None
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return None


def hex_from_rgb(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


# ---------------- Path parsing, scaling, and Schneider cubic fitting ----------------

def parse_path_subpaths(d: str, scale: float) -> List[Tuple[List[Tuple[str, List[float]]], bool]]:
    """Parse SVG path into list of (absolute_segments, is_closed) scaled by `scale`.
    Each segment is (cmd, coords) where cmd in {'M', 'L', 'Q', 'C'}.
    """
    tokens = []
    for m in CMD_RE.finditer(d):
        if m.group(1):
            tokens.append(m.group(1))
        else:
            tokens.append(float(m.group(2)))

    subpaths: List[Tuple[List[Tuple[str, List[float]]], bool]] = []
    segs: List[Tuple[str, List[float]]] = []
    cx = cy = sx = sy = 0.0
    last_q = None
    last_c = None
    i = 0
    cmd = None
    n = len(tokens)

    def flush(closed: bool):
        nonlocal segs
        if segs:
            subpaths.append((segs, closed))
            segs = []

    while i < n:
        if isinstance(tokens[i], str):
            cmd = tokens[i]
            i += 1
        elif cmd is None:
            break
        elif cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"

        if cmd in ("Z", "z"):
            flush(True)
            cx, cy = sx, sy
            last_q = last_c = None
            cmd = None
            continue

        if cmd in ("M", "m"):
            x, y = tokens[i], tokens[i + 1]
            i += 2
            if cmd == "m":
                x += cx
                y += cy
            if segs:
                flush(False)
            cx = sx = x
            cy = sy = y
            segs.append(("M", [x * scale, y * scale]))
            last_q = last_c = None
        elif cmd in ("L", "l"):
            x, y = tokens[i], tokens[i + 1]
            i += 2
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            segs.append(("L", [x * scale, y * scale]))
            last_q = last_c = None
        elif cmd in ("H", "h"):
            x = tokens[i]
            i += 1
            if cmd == "h":
                x += cx
            cx = x
            segs.append(("L", [cx * scale, cy * scale]))
            last_q = last_c = None
        elif cmd in ("V", "v"):
            y = tokens[i]
            i += 1
            if cmd == "v":
                y += cy
            cy = y
            segs.append(("L", [cx * scale, cy * scale]))
            last_q = last_c = None
        elif cmd in ("Q", "q"):
            x1, y1, x, y = tokens[i : i + 4]
            i += 4
            if cmd == "q":
                x1 += cx
                y1 += cy
                x += cx
                y += cy
            last_q = (x1, y1)
            last_c = None
            cx, cy = x, y
            segs.append(("Q", [x1 * scale, y1 * scale, x * scale, y * scale]))
        elif cmd in ("T", "t"):
            x, y = tokens[i], tokens[i + 1]
            i += 2
            if cmd == "t":
                x += cx
                y += cy
            if last_q is not None:
                x1, y1 = 2 * cx - last_q[0], 2 * cy - last_q[1]
            else:
                x1, y1 = cx, cy
            last_q = (x1, y1)
            last_c = None
            cx, cy = x, y
            segs.append(("Q", [x1 * scale, y1 * scale, x * scale, y * scale]))
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = tokens[i : i + 6]
            i += 6
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            last_c = (x2, y2)
            last_q = None
            cx, cy = x, y
            segs.append(("C", [x1 * scale, y1 * scale, x2 * scale, y2 * scale, x * scale, y * scale]))
        elif cmd in ("S", "s"):
            x2, y2, x, y = tokens[i : i + 4]
            i += 4
            if cmd == "s":
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            if last_c is not None:
                x1, y1 = 2 * cx - last_c[0], 2 * cy - last_c[1]
            else:
                x1, y1 = cx, cy
            last_c = (x2, y2)
            last_q = None
            cx, cy = x, y
            segs.append(("C", [x1 * scale, y1 * scale, x2 * scale, y2 * scale, x * scale, y * scale]))
        else:
            break

    flush(False)
    return subpaths


def _eval_seg(p0: np.ndarray, cmd: str, c: List[float], steps: int) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, steps + 1)[1:]
    if cmd == "L":
        p1 = np.array([c[0], c[1]])
        return p0[None, :] * (1 - ts)[:, None] + p1[None, :] * ts[:, None]
    if cmd == "Q":
        p1 = np.array([c[0], c[1]])
        p2 = np.array([c[2], c[3]])
        omt = 1 - ts
        return (omt * omt)[:, None] * p0 + (2 * omt * ts)[:, None] * p1 + (ts * ts)[:, None] * p2
    if cmd == "C":
        p1 = np.array([c[0], c[1]])
        p2 = np.array([c[2], c[3]])
        p3 = np.array([c[4], c[5]])
        omt = 1 - ts
        return (
            (omt**3)[:, None] * p0
            + (3 * omt * omt * ts)[:, None] * p1
            + (3 * omt * ts * ts)[:, None] * p2
            + (ts**3)[:, None] * p3
        )
    return np.empty((0, 2))


def _seg_tangents(p0: np.ndarray, cmd: str, c: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    if cmd == "L":
        v = np.array([c[0], c[1]]) - p0
        return v, v
    if cmd == "Q":
        p1 = np.array([c[0], c[1]])
        p2 = np.array([c[2], c[3]])
        t0 = p1 - p0
        t1 = p2 - p1
        if np.linalg.norm(t0) < 1e-6:
            t0 = p2 - p0
        if np.linalg.norm(t1) < 1e-6:
            t1 = p2 - p0
        return t0, t1
    p1 = np.array([c[0], c[1]])
    p2 = np.array([c[2], c[3]])
    p3 = np.array([c[4], c[5]])
    t0 = p1 - p0
    if np.linalg.norm(t0) < 1e-6:
        t0 = p2 - p0
    if np.linalg.norm(t0) < 1e-6:
        t0 = p3 - p0
    t1 = p3 - p2
    if np.linalg.norm(t1) < 1e-6:
        t1 = p3 - p1
    if np.linalg.norm(t1) < 1e-6:
        t1 = p3 - p0
    return t0, t1


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


def _eval_cubic(b0, b1, b2, b3, u):
    omu = 1.0 - u
    return (
        (omu**3)[:, None] * b0
        + (3 * omu * omu * u)[:, None] * b1
        + (3 * omu * u * u)[:, None] * b2
        + (u**3)[:, None] * b3
    )


def _fit_cubic_recursive(pts: np.ndarray, t_hat1: np.ndarray, t_hat2: np.ndarray, max_err: float, depth: int = 0) -> List[Tuple[str, List[float]]]:
    n = len(pts)
    if n <= 2:
        return [("L", [float(pts[-1, 0]), float(pts[-1, 1])])]

    # Check if straight line fits within tolerance
    p0, p3 = pts[0], pts[-1]
    chord = p3 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len > 1e-6:
        # perpendicular distance to segment
        t_proj = np.clip(np.dot(pts - p0, chord) / (chord_len * chord_len), 0.0, 1.0)
        proj = p0 + t_proj[:, None] * chord
        line_err = float(np.max(np.linalg.norm(pts - proj, axis=1)))
        if line_err <= max_err * 0.85:
            return [("L", [float(p3[0]), float(p3[1])])]

    # Chord-length parameterization
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(diffs)])
    total_len = u[-1]
    if total_len < 1e-6:
        return [("L", [float(p3[0]), float(p3[1])])]
    u = u / total_len

    # Schneider's least-squares cubic fit with fixed endpoint tangents
    omu = 1.0 - u
    b0 = omu**3
    b1 = 3.0 * omu * omu * u
    b2 = 3.0 * omu * u * u
    b3 = u**3

    a1 = b1[:, None] * t_hat1[None, :]
    a2 = b2[:, None] * t_hat2[None, :]

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))

    tmp = pts - (b0[:, None] * p0 + b1[:, None] * p0 + b2[:, None] * p3 + b3[:, None] * p3)
    x0 = float(np.sum(a1 * tmp))
    x1 = float(np.sum(a2 * tmp))

    det = c00 * c11 - c01 * c01
    if abs(det) > 1e-9:
        alpha1 = (c11 * x0 - c01 * x1) / det
        alpha2 = (c00 * x1 - c01 * x0) / det
    else:
        alpha1 = alpha2 = chord_len / 3.0

    seg_len = max(chord_len, 1e-6)
    eps_alpha = 1e-6 * seg_len
    if alpha1 < eps_alpha or alpha2 < eps_alpha or alpha1 > seg_len * 2.5 or alpha2 > seg_len * 2.5:
        alpha1 = alpha2 = seg_len / 3.0

    cp1 = p0 + t_hat1 * alpha1
    cp2 = p3 + t_hat2 * alpha2
    fitted = _eval_cubic(p0, cp1, cp2, p3, u)
    dists = np.linalg.norm(pts - fitted, axis=1)
    split_idx = int(np.argmax(dists))
    err = float(dists[split_idx])

    if err <= max_err or depth >= 8 or n <= 4:
        return [("C", [float(cp1[0]), float(cp1[1]), float(cp2[0]), float(cp2[1]), float(p3[0]), float(p3[1])])]

    split_idx = max(1, min(n - 2, split_idx))
    t_center = _norm(pts[split_idx - 1] - pts[split_idx + 1])
    if np.linalg.norm(t_center) < 1e-6:
        t_center = _norm(pts[split_idx] - pts[split_idx + 1])
    left = _fit_cubic_recursive(pts[: split_idx + 1], t_hat1, t_center, max_err, depth + 1)
    right = _fit_cubic_recursive(pts[split_idx:], -t_center, t_hat2, max_err, depth + 1)
    return left + right


def simplify_subpath(segs: List[Tuple[str, List[float]]], closed: bool, max_err: float, min_segs: int = 8) -> List[Tuple[str, List[float]]]:
    """Simplify only over-subdivided subpaths (> min_segs segments) using corner-preserving Schneider cubic fitting."""
    draw_segs = segs[1:]
    if len(draw_segs) <= min_segs or max_err <= 0:
        return segs

    # Group consecutive segments into smooth runs split at sharp corners (> 32 deg)
    p0 = np.array(segs[0][1], dtype=float)
    runs: List[List[Tuple[np.ndarray, str, List[float]]]] = []
    cur_run: List[Tuple[np.ndarray, str, List[float]]] = []
    prev_end_tan: Optional[np.ndarray] = None
    cur_p = p0

    for cmd, coords in draw_segs:
        t_start, t_end = _seg_tangents(cur_p, cmd, coords)
        t_start_n = _norm(t_start)
        t_end_n = _norm(t_end)
        if cur_run and prev_end_tan is not None and np.linalg.norm(t_start_n) > 0 and np.linalg.norm(prev_end_tan) > 0:
            cos_a = float(np.clip(np.dot(prev_end_tan, t_start_n), -1.0, 1.0))
            if cos_a < math.cos(math.radians(32.0)):
                runs.append(cur_run)
                cur_run = []
        cur_run.append((cur_p.copy(), cmd, coords))
        prev_end_tan = t_end_n
        cur_p = np.array(coords[-2:], dtype=float)
    if cur_run:
        runs.append(cur_run)

    # Also close loop cleanly if closed and final point != start point
    if closed and np.linalg.norm(cur_p - p0) > 0.5:
        runs.append([(cur_p.copy(), "L", [float(p0[0]), float(p0[1])])])

    out: List[Tuple[str, List[float]]] = [segs[0]]
    for run in runs:
        if len(run) <= 2:
            for _, cmd, coords in run:
                out.append((cmd, coords))
            continue
        pts_list = [run[0][0][None, :]]
        for sp0, cmd, coords in run:
            steps = 2 if cmd == "L" else 4
            pts_list.append(_eval_seg(sp0, cmd, coords, steps))
        pts = np.vstack(pts_list)
        # Drop exact duplicates
        keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-4])
        pts = pts[keep]
        if len(pts) < 2:
            continue
        t1 = _norm(pts[1] - pts[0])
        t2 = _norm(pts[-2] - pts[-1])
        fitted = _fit_cubic_recursive(pts, t1, t2, max_err)
        # Keep fitted only if it is actually shorter than original run
        orig_cost = sum(len(c) for _, _, c in run)
        new_cost = sum(len(c) for _, c in fitted)
        if new_cost < orig_cost:
            out.extend(fitted)
        else:
            for _, cmd, coords in run:
                out.append((cmd, coords))
    return out


def serialize_subpaths(subpaths: List[Tuple[List[Tuple[str, List[float]]], bool]]) -> str:
    """Serialize subpaths in Unlimited-SVG's compact integer syntax (e.g. M145 286H352C...Z)."""
    parts: List[str] = []
    for segs, closed in subpaths:
        if not segs:
            continue
        m_cmd, m_c = segs[0]
        cur_x, cur_y = int(round(m_c[0])), int(round(m_c[1]))
        parts.append(f"M{cur_x} {cur_y}")
        prev_cmd = "M"
        for cmd, coords in segs[1:]:
            ic = [int(round(v)) for v in coords]
            if cmd == "L":
                nx, ny = ic[0], ic[1]
                if nx == cur_x and ny == cur_y:
                    continue
                if ny == cur_y:
                    parts.append(f"H{nx}")
                    prev_cmd = "H"
                elif nx == cur_x:
                    parts.append(f"V{ny}")
                    prev_cmd = "V"
                else:
                    prefix = " " if prev_cmd == "L" else "L"
                    parts.append(f"{prefix}{nx} {ny}")
                    prev_cmd = "L"
                cur_x, cur_y = nx, ny
            elif cmd == "Q":
                prefix = " " if prev_cmd == "Q" else "Q"
                parts.append(f"{prefix}{ic[0]} {ic[1]} {ic[2]} {ic[3]}")
                cur_x, cur_y = ic[2], ic[3]
                prev_cmd = "Q"
            elif cmd == "C":
                prefix = " " if prev_cmd == "C" else "C"
                parts.append(f"{prefix}{ic[0]} {ic[1]} {ic[2]} {ic[3]} {ic[4]} {ic[5]}")
                cur_x, cur_y = ic[4], ic[5]
                prev_cmd = "C"
        if closed:
            parts.append("Z")
    return "".join(parts)


# ---------------- Transform & Attribute Scaling ----------------

def scale_transform(tf: str, scale: float, scale_scales: bool = False) -> str:
    """Scale coordinate components of an SVG transform string by `scale`."""
    out = []
    for m in TF_RE.finditer(tf):
        fn = m.group(1)
        nums = [float(x) for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", m.group(2))]
        if fn == "translate":
            if len(nums) == 1:
                out.append(f"translate({fmt_int(nums[0] * scale)})")
            elif len(nums) >= 2:
                out.append(f"translate({fmt_int(nums[0] * scale)} {fmt_int(nums[1] * scale)})")
        elif fn == "rotate":
            if len(nums) == 1:
                out.append(f"rotate({fmt_num(nums[0], 1, False)})")
            elif len(nums) >= 3:
                out.append(f"rotate({fmt_num(nums[0], 1, False)} {fmt_int(nums[1] * scale)} {fmt_int(nums[2] * scale)})")
        elif fn == "scale":
            factor = scale if scale_scales else 1.0
            if len(nums) == 1:
                out.append(f"scale({fmt_num(nums[0] * factor, 3, False)})")
            elif len(nums) >= 2:
                out.append(f"scale({fmt_num(nums[0] * factor, 3, False)} {fmt_num(nums[1] * factor, 3, False)})")
        elif fn == "matrix" and len(nums) == 6:
            a, b, c, d, e, f = nums
            out.append(
                f"matrix({fmt_num(a, 4, False)} {fmt_num(b, 4, False)} {fmt_num(c, 4, False)} "
                f"{fmt_num(d, 4, False)} {fmt_num(e * scale, 1, False)} {fmt_num(f * scale, 1, False)})"
            )
        else:
            out.append(m.group(0))
    return " ".join(out)


def _is_pure_blur_filter(node: ET.Element) -> Optional[float]:
    children = list(node)
    if len(children) != 1 or children[0].tag != NS + "feGaussianBlur":
        return None
    sd = children[0].get("stdDeviation", "").strip()
    if not sd or " " in sd:
        return None
    try:
        return float(sd)
    except ValueError:
        return None


def _simplify_gradient_stops(node: ET.Element, stop_tol: float):
    """Prune intermediate gradient stops that are well-approximated by linear interpolation (1D RDP in RGBA)."""
    if stop_tol <= 0:
        return
    stops = [c for c in list(node) if c.tag == NS + "stop"]
    if len(stops) <= 2:
        return
    pts = []
    for st in stops:
        rgb = parse_hex(st.get("stop-color", ""))
        if rgb is None:
            return
        ov = st.get("offset", "0").strip()
        off = float(ov[:-1]) / 100.0 if ov.endswith("%") else float(ov)
        opa = float(st.get("stop-opacity", "1"))
        pts.append((off, rgb[0], rgb[1], rgb[2], opa * 255.0))

    keep = {0, len(pts) - 1}

    def rdp(a: int, b: int):
        if b <= a + 1:
            return
        oa, ra, ga, ba, aa = pts[a]
        ob, rb, gb, bb, ab = pts[b]
        span = ob - oa
        best_err = -1.0
        best_i = -1
        for k in range(a + 1, b):
            ok, rk, gk, bk, ak = pts[k]
            t = (ok - oa) / span if span > 1e-6 else 0.5
            err = max(
                abs(rk - (ra + t * (rb - ra))),
                abs(gk - (ga + t * (gb - ga))),
                abs(bk - (ba + t * (bb - ba))),
                abs(ak - (aa + t * (ab - aa))),
            )
            if err > best_err:
                best_err = err
                best_i = k
        if best_err > stop_tol and best_i > 0:
            keep.add(best_i)
            rdp(a, best_i)
            rdp(best_i, b)

    rdp(0, len(pts) - 1)
    for idx, st in enumerate(stops):
        if idx not in keep:
            node.remove(st)


def _gradient_flat_color(node: ET.Element, max_rgb_delta: int) -> Optional[Tuple[str, Optional[float]]]:
    """If a gradient's stops vary by <= max_rgb_delta in RGB and have uniform opacity, fold to solid color."""
    if max_rgb_delta < 0:
        return None
    stops = [c for c in node if c.tag == NS + "stop"]
    if not stops:
        return None
    rgbs = []
    opas = []
    for st in stops:
        rgb = parse_hex(st.get("stop-color", ""))
        if rgb is None:
            return None
        rgbs.append(rgb)
        opas.append(float(st.get("stop-opacity", "1")))
    if max(opas) - min(opas) > 0.12:
        return None
    rs = [x[0] for x in rgbs]
    gs = [x[1] for x in rgbs]
    bs = [x[2] for x in rgbs]
    if max(max(rs) - min(rs), max(gs) - min(gs), max(bs) - min(bs)) <= max_rgb_delta:
        avg_hex = hex_from_rgb(sum(rs) / len(rs), sum(gs) / len(gs), sum(bs) / len(bs))
        avg_opa = sum(opas) / len(opas)
        return avg_hex, (avg_opa if avg_opa < 0.995 else None)
    return None


def _collect_refs(node: ET.Element) -> List[str]:
    refs: List[str] = []
    for el in node.iter():
        for v in el.attrib.values():
            for m in URL_RE.finditer(v):
                refs.append(m.group(1))
            if v.startswith("#") and len(v) > 1:
                refs.append(v[1:])
    return refs


def _rewrite_refs(node: ET.Element, id_map: Dict[str, str], solid_map: Dict[str, Tuple[str, Optional[float]]]):
    for el in node.iter():
        for k, v in list(el.attrib.items()):
            if k in ("fill", "stroke") and v.startswith("url(#") and v.endswith(")"):
                ref_id = v[5:-1]
                if ref_id in solid_map:
                    color, opa = solid_map[ref_id]
                    el.set(k, color)
                    if opa is not None:
                        cur_opa = float(el.get("opacity", "1"))
                        el.set("opacity", fmt_num(cur_opa * opa, 2))
                    continue
            if "url(#" in v:
                el.set(k, URL_RE.sub(lambda m: f"url(#{id_map.get(m.group(1), m.group(1))})", v))
            elif v.startswith("#") and v[1:] in id_map:
                el.set(k, "#" + id_map[v[1:]])


def _canonical_def_signature(node: ET.Element) -> str:
    clone = copy.deepcopy(node)
    clone.attrib.pop("id", None)
    return ET.tostring(clone, encoding="unicode")


def _clean_node_inplace(node: ET.Element, scale: float, curve_err: float, min_simplify_segs: int):
    tag = node.tag.split("}")[-1]

    # Strip title/desc children
    for child in list(node):
        ct = child.tag.split("}")[-1]
        if ct in ("title", "desc", "metadata"):
            node.remove(child)

    # Expand inline style if present
    if "style" in node.attrib:
        style = node.attrib.pop("style")
        for part in style.split(";"):
            if ":" in part:
                sk, sv = part.split(":", 1)
                node.set(sk.strip(), sv.strip())

    # Remove non-visual or default attrs
    for drop in ("role", "aria-label", "aria-labelledby", "version"):
        node.attrib.pop(drop, None)
    if tag not in ("g", "linearGradient", "radialGradient", "filter", "clipPath", "mask"):
        # path/ellipse ids are only needed if referenced, handled later if in defs
        pass

    # Scale attributes by tag
    if tag == "path":
        d = node.get("d", "")
        if d:
            subpaths = parse_path_subpaths(d, scale)
            if curve_err > 0:
                subpaths = [(simplify_subpath(segs, closed, curve_err, min_simplify_segs), closed) for segs, closed in subpaths]
            node.set("d", serialize_subpaths(subpaths))
    elif tag == "ellipse":
        for a in ("cx", "cy", "rx", "ry"):
            if a in node.attrib:
                v = float(node.get(a)) * scale
                node.set(a, fmt_num(v, 1, False) if a in ("rx", "ry") and v < 4.0 else fmt_int(v))
    elif tag == "circle":
        for a in ("cx", "cy", "r"):
            if a in node.attrib:
                v = float(node.get(a)) * scale
                node.set(a, fmt_num(v, 1, False) if a == "r" and v < 4.0 else fmt_int(v))
    elif tag == "rect":
        for a in ("x", "y", "width", "height"):
            if a in node.attrib and not node.get(a).endswith("%"):
                node.set(a, fmt_int(float(node.get(a)) * scale))
    elif tag == "linearGradient":
        if node.get("gradientUnits") == "userSpaceOnUse":
            for a in ("x1", "y1", "x2", "y2"):
                if a in node.attrib and not node.get(a).endswith("%"):
                    node.set(a, fmt_int(float(node.get(a)) * scale))
        else:
            for a in ("x1", "y1", "x2", "y2"):
                if a in node.attrib and not node.get(a).endswith("%"):
                    node.set(a, fmt_num(float(node.get(a)), 2))
        if "gradientTransform" in node.attrib:
            node.set("gradientTransform", scale_transform(node.get("gradientTransform"), scale, scale_scales=False))
    elif tag == "radialGradient":
        is_user = node.get("gradientUnits") == "userSpaceOnUse"
        has_gtf = "gradientTransform" in node.attrib
        if is_user:
            if has_gtf and node.get("cx", "0") in ("0", "0.0") and node.get("cy", "0") in ("0", "0.0") and node.get("r", "1") in ("1", "1.0"):
                node.set("gradientTransform", scale_transform(node.get("gradientTransform"), scale, scale_scales=True))
            else:
                for a in ("cx", "cy", "r", "fx", "fy"):
                    if a in node.attrib and not node.get(a).endswith("%"):
                        node.set(a, fmt_int(float(node.get(a)) * scale))
                if has_gtf:
                    node.set("gradientTransform", scale_transform(node.get("gradientTransform"), scale, scale_scales=False))
        else:
            for a in ("cx", "cy", "r", "fx", "fy"):
                if a in node.attrib and not node.get(a).endswith("%"):
                    node.set(a, fmt_num(float(node.get(a)), 2))
    elif tag == "stop":
        if "offset" in node.attrib:
            ov = node.get("offset").strip()
            if ov.endswith("%"):
                node.set("offset", fmt_num(float(ov[:-1]) / 100.0, 2))
            else:
                node.set("offset", fmt_num(float(ov), 2))
        if "stop-opacity" in node.attrib:
            so = float(node.get("stop-opacity"))
            if so >= 0.995:
                del node.attrib["stop-opacity"]
            else:
                node.set("stop-opacity", fmt_num(so, 2))
    elif tag == "mask":
        if node.get("maskUnits") == "userSpaceOnUse":
            for a in ("x", "y", "width", "height"):
                if a in node.attrib and not node.get(a).endswith("%"):
                    node.set(a, fmt_int(float(node.get(a)) * scale))
    elif tag == "filter":
        if node.get("filterUnits") == "userSpaceOnUse":
            for a in ("x", "y", "width", "height"):
                if a in node.attrib and not node.get(a).endswith("%"):
                    node.set(a, fmt_int(float(node.get(a)) * scale))
    elif tag == "feGaussianBlur":
        if "stdDeviation" in node.attrib:
            parts = [fmt_num(float(x) * scale, 1, False) for x in node.get("stdDeviation").split()]
            node.set("stdDeviation", " ".join(parts))
    elif tag == "feTurbulence":
        if "baseFrequency" in node.attrib:
            parts = [fmt_num(float(x) / scale, 4, False) for x in node.get("baseFrequency").split()]
            node.set("baseFrequency", " ".join(parts))

    # Common visual attributes
    if "stroke-width" in node.attrib:
        sw = float(node.get("stroke-width")) * scale
        node.set("stroke-width", fmt_num(sw, 1, False))
    if "opacity" in node.attrib:
        op = float(node.get("opacity"))
        if op >= 0.995:
            del node.attrib["opacity"]
        else:
            node.set("opacity", fmt_num(op, 2))
    if "transform" in node.attrib:
        node.set("transform", scale_transform(node.get("transform"), scale, scale_scales=False))

    for child in list(node):
        _clean_node_inplace(child, scale, curve_err, min_simplify_segs)


def _prune_dense_strokes(root: ET.Element, keep_ratio: float, min_group_strokes: int = 80):
    """Uniformly stride ultra-dense procedural hair/texture groups (leaving facial/structural layers intact)."""
    if keep_ratio >= 0.999:
        return
    PROTECTED_KEYWORDS = (
        "eye", "iris", "pupil", "lid", "lash", "nose", "lip", "mouth", "smile",
        "grin", "face", "skin", "brow", "ear", "teeth", "jaw", "cheek", "xiaohei",
        "orbit", "gaze", "cornea", "sclera", "duck", "visor", "mask", "horn", "antler",
    )
    for g in root.findall(NS + "g"):
        gid = (g.get("id") or "").lower()
        if any(k in gid for k in PROTECTED_KEYWORDS):
            continue
        direct_paint = [c for c in list(g) if c.tag.split("}")[-1] in PAINT_TAGS]
        if len(direct_paint) < min_group_strokes:
            continue
        n = len(direct_paint)
        target_n = max(min(min_group_strokes // 2, n), int(round(n * keep_ratio)))
        keep_idx = set(np.linspace(0, n - 1, target_n).round().astype(int).tolist())
        for idx, child in enumerate(direct_paint):
            if idx not in keep_idx:
                g.remove(child)


def _prune_all_large_groups(root: ET.Element, max_per_group: int):
    """Cap extremely large non-facial groups (> max_per_group direct strokes) evenly."""
    if max_per_group <= 0:
        return
    PROTECTED_KEYWORDS = (
        "eye", "iris", "pupil", "lid", "lash", "nose", "lip", "mouth", "smile",
        "grin", "face", "skin", "brow", "teeth", "xiaohei", "orbit", "gaze", "cornea", "sclera",
    )
    for g in root.findall(NS + "g"):
        gid = (g.get("id") or "").lower()
        if any(k in gid for k in PROTECTED_KEYWORDS):
            continue
        direct_paint = [c for c in list(g) if c.tag.split("}")[-1] in PAINT_TAGS]
        if len(direct_paint) <= max_per_group:
            continue
        keep_idx = set(np.linspace(0, len(direct_paint) - 1, max_per_group).round().astype(int).tolist())
        for idx, child in enumerate(direct_paint):
            if idx not in keep_idx:
                g.remove(child)


def _quantize_gradient_colors(def_node: ET.Element, step: int):
    if step <= 1:
        return
    for st in def_node.findall(NS + "stop"):
        rgb = parse_hex(st.get("stop-color", ""))
        if rgb is not None:
            q = tuple(max(0, min(255, int(round(v / step)) * step)) for v in rgb)
            st.set("stop-color", hex_from_rgb(*q))


def canonicalize_svg(
    raw_svg: str,
    *,
    curve_err: float = 1.0,
    min_simplify_segs: int = 8,
    blur_quant: float = 0.5,
    stop_tol: float = 0.0,
    flat_grad_delta: int = -1,
    stroke_grad_delta: int = -1,
    grad_color_step: int = 1,
    dense_keep_ratio: float = 1.0,
    max_per_group: int = 0,
    local_defs: bool = True,
    pretty: bool = False,
) -> Tuple[str, Dict]:
    """Canonicalize an SVG string to Unlimited-SVG 1024x1024 style."""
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

    _clean_node_inplace(root, scale, curve_err, min_simplify_segs)

    if dense_keep_ratio < 0.999:
        _prune_dense_strokes(root, dense_keep_ratio)
    if max_per_group > 0:
        _prune_all_large_groups(root, max_per_group)

    groups = root.findall(NS + "g")
    body_refs = set()
    fill_refs = set()
    stroke_only_refs = set()
    for g in groups:
        body_refs.update(_collect_refs(g))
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
    kept_defs: Dict[str, ET.Element] = {}
    blur_sig_to_id: Dict[str, str] = {}
    def_sig_to_id: Dict[str, str] = {}
    counters = Counter()

    if defs_node is not None:
        raw_defs = {c.get("id"): c for c in list(defs_node) if c.get("id")}

        used = set(body_refs)
        queue = list(body_refs)
        while queue:
            cur = queue.pop()
            dn = raw_defs.get(cur)
            if dn is not None:
                for r in _collect_refs(dn):
                    if r not in used:
                        used.add(r)
                        queue.append(r)

        for orig_id, dn in raw_defs.items():
            if orig_id not in used:
                continue
            tag = dn.tag.split("}")[-1]

            if tag == "filter":
                sd = _is_pure_blur_filter(dn)
                if sd is not None:
                    q_sd = max(0.2, round(sd / blur_quant) * blur_quant) if sd >= 0.8 else round(sd, 1)
                    sd_str = fmt_num(q_sd, 1, False)
                    if sd_str in blur_sig_to_id:
                        id_map[orig_id] = blur_sig_to_id[sd_str]
                    else:
                        counters["b"] += 1
                        new_id = f"b{counters['b']}"
                        blur_sig_to_id[sd_str] = new_id
                        id_map[orig_id] = new_id
                        f_el = ET.Element(
                            NS + "filter",
                            {
                                "id": new_id,
                                "filterUnits": "userSpaceOnUse",
                                "x": "-64",
                                "y": "-64",
                                "width": "1152",
                                "height": "1152",
                                "color-interpolation-filters": "sRGB",
                            },
                        )
                        ET.SubElement(f_el, NS + "feGaussianBlur", {"stdDeviation": sd_str})
                        kept_defs[new_id] = f_el
                    continue

            if tag in ("linearGradient", "radialGradient"):
                eff_delta = stroke_grad_delta if (orig_id in stroke_only_refs and stroke_grad_delta >= 0) else flat_grad_delta
                flat = _gradient_flat_color(dn, eff_delta)
                if flat is not None:
                    solid_map[orig_id] = flat
                    continue
                if stop_tol > 0:
                    _simplify_gradient_stops(dn, stop_tol)
                if grad_color_step > 1:
                    _quantize_gradient_colors(dn, grad_color_step)

            sig = _canonical_def_signature(dn)
            if sig in def_sig_to_id:
                id_map[orig_id] = def_sig_to_id[sig]
            else:
                prefix = {"linearGradient": "g", "radialGradient": "r", "clipPath": "c", "mask": "m", "filter": "f"}.get(tag, "d")
                counters[prefix] += 1
                new_id = f"{prefix}{counters[prefix]}"
                def_sig_to_id[sig] = new_id
                id_map[orig_id] = new_id
                dn.set("id", new_id)
                kept_defs[new_id] = dn

        for dn in kept_defs.values():
            _rewrite_refs(dn, id_map, solid_map)
        for g in groups:
            _rewrite_refs(g, id_map, solid_map)

        still_refs = set()
        for g in groups:
            still_refs.update(_collect_refs(g))
        for dn in kept_defs.values():
            still_refs.update(_collect_refs(dn))
        for g in groups:
            for el in g.iter():
                if el is not g and el.tag.split("}")[-1] in PAINT_TAGS:
                    eid = el.get("id")
                    if eid and eid not in still_refs:
                        del el.attrib["id"]

        root.remove(defs_node)

        if local_defs:
            # Put shared blur filters in a compact top <defs> so every stage & rolling window can reference them.
            shared_blurs = {k: v for k, v in kept_defs.items() if k.startswith("b")}
            emitted: set[str] = set()
            if shared_blurs:
                top_d = ET.Element(NS + "defs")
                for k, dn in shared_blurs.items():
                    top_d.append(dn)
                    emitted.add(k)
                root.insert(0, top_d)

            for g in groups:
                need = []
                seen_local = set()
                q = _collect_refs(g)
                while q:
                    rid = q.pop(0)
                    if rid in kept_defs and rid not in emitted and rid not in seen_local:
                        seen_local.add(rid)
                        need.append(rid)
                        for sub_r in _collect_refs(kept_defs[rid]):
                            if sub_r in kept_defs and sub_r not in emitted and sub_r not in seen_local:
                                q.append(sub_r)
                if need:
                    local_d = ET.Element(NS + "defs")
                    for rid in reversed(need):
                        if rid not in emitted:
                            local_d.append(kept_defs[rid])
                            emitted.add(rid)
                    g.insert(0, local_d)
        else:
            if kept_defs:
                new_defs = ET.Element(NS + "defs")
                for dn in kept_defs.values():
                    new_defs.append(dn)
                root.insert(0, new_defs)

    for el in root.iter():
        if el.text and not el.text.strip():
            el.text = None
        if el.tail and not el.tail.strip():
            el.tail = None

    root.text = "\n"
    for ch in root:
        ch.tail = "\n"

    out_str = ET.tostring(root, encoding="unicode")
    stats = {
        "defs_kept": len(kept_defs),
        "flat_folded": len(solid_map),
        "groups": len(groups),
        "strokes": sum(1 for g in groups for el in g.iter() if el.tag.split("}")[-1] in PAINT_TAGS),
        "bytes": len(out_str.encode("utf-8")),
    }
    return out_str, stats


# Progressive budget ladder: mildest tier that fits target_tokens is selected per portrait.
BUDGET_TIERS = [
    ("T0_lossless",      dict(curve_err=1.0, min_simplify_segs=8, blur_quant=0.5, stop_tol=0.0,  flat_grad_delta=-1,  stroke_grad_delta=-1,  grad_color_step=1, dense_keep_ratio=1.0,  max_per_group=0)),
    ("T1_stop_rdp",      dict(curve_err=1.5, min_simplify_segs=6, blur_quant=0.5, stop_tol=8.0,  flat_grad_delta=12,  stroke_grad_delta=45,  grad_color_step=2, dense_keep_ratio=1.0,  max_per_group=0)),
    ("T2_flat_mild",     dict(curve_err=2.2, min_simplify_segs=4, blur_quant=1.0, stop_tol=16.0, flat_grad_delta=28,  stroke_grad_delta=255, grad_color_step=4, dense_keep_ratio=1.0,  max_per_group=0)),
    ("T3_flat_med",      dict(curve_err=3.0, min_simplify_segs=3, blur_quant=1.0, stop_tol=26.0, flat_grad_delta=52,  stroke_grad_delta=255, grad_color_step=8, dense_keep_ratio=0.75, max_per_group=0)),
    ("T4_flat_strong",   dict(curve_err=3.5, min_simplify_segs=3, blur_quant=1.0, stop_tol=38.0, flat_grad_delta=90,  stroke_grad_delta=255, grad_color_step=8, dense_keep_ratio=0.50, max_per_group=220)),
    ("T5_compact_hair",  dict(curve_err=4.0, min_simplify_segs=3, blur_quant=1.5, stop_tol=50.0, flat_grad_delta=140, stroke_grad_delta=255, grad_color_step=8, dense_keep_ratio=0.32, max_per_group=140)),
    ("T6_solid_fit",     dict(curve_err=4.5, min_simplify_segs=3, blur_quant=2.0, stop_tol=64.0, flat_grad_delta=255, stroke_grad_delta=255, grad_color_step=8, dense_keep_ratio=0.22, max_per_group=90)),
    ("T7_ultra_fit",     dict(curve_err=5.0, min_simplify_segs=2, blur_quant=2.0, stop_tol=80.0, flat_grad_delta=255, stroke_grad_delta=255, grad_color_step=8, dense_keep_ratio=0.14, max_per_group=55)),
]


def fit_svg_to_budget(raw_svg: str, count_tokens_fn, max_tokens: int = 30500, local_defs: bool = True):
    """Run the mildest canonicalization tier that fits within max_tokens."""
    best = None
    for tier_name, kwargs in BUDGET_TIERS:
        svg_str, st = canonicalize_svg(raw_svg, local_defs=local_defs, **kwargs)
        toks = count_tokens_fn(svg_str)
        st["tier"] = tier_name
        st["tokens"] = toks
        best = (svg_str, st)
        if toks <= max_tokens:
            return best
    return best
