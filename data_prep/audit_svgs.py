"""Audit all 50 staged SVGs under the exact baidu/Unlimited-SVG tokenizer."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from tokenizers import Tokenizer
from PIL import Image

ROOT = Path("./sources")
tj = json.loads((ROOT / "unlimited_svg_meta/hf-source/tokenizer.json").read_text(encoding="utf-8"))
if tj["model"].get("merges") and isinstance(tj["model"]["merges"][0], list):
    tj["model"]["merges"] = [" ".join(pair) for pair in tj["model"]["merges"]]
tj["model"].pop("ignore_merges", None)
tok = Tokenizer.from_str(json.dumps(tj))
manifest = json.loads((ROOT / "staged_manifest.json").read_text())

NS = "{http://www.w3.org/2000/svg}"
PAINT = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "use"}

print("Prompt & sanity token check:")
for s in [" SVG:", "710,588 708,586", "<svg", "</svg>", "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>"]:
    enc = tok.encode(s, add_special_tokens=False)
    print(f"  {s!r:26} -> len={len(enc.ids)} ids={enc.ids}, tokens={enc.tokens}")

rows = []
for item in manifest["items"]:
    svg_path = Path(item["svg_local"])
    ref_path = Path(item["ref_local"])
    raw = svg_path.read_text(encoding="utf-8")
    el = ET.fromstring(raw)
    vb = el.get("viewBox")
    w = el.get("width")
    h = el.get("height")
    groups = el.findall(NS + "g")
    strokes = sum(1 for g in groups for e in g.iter() if e.tag.split("}")[-1] in PAINT)
    defs = el.find(NS + "defs")
    defs_n = len(list(defs)) if defs is not None else 0
    titles = sum(1 for e in el.iter() if e.tag.split("}")[-1] == "title")
    toks = len(tok.encode(raw, add_special_tokens=False).ids)
    with Image.open(ref_path) as im:
        ref_size = f"{im.width}x{im.height}"
    rows.append({
        "hero": item["hero"],
        "id": item["id"],
        "key": item["key"],
        "viewBox": vb,
        "wh": f"{w}x{h}",
        "ref_size": ref_size,
        "groups": len(groups),
        "strokes": strokes,
        "defs": defs_n,
        "titles": titles,
        "bytes": len(raw.encode("utf-8")),
        "tokens": toks,
    })

print()
print(f"{'hero':8} {'id':10} {'viewBox':14} {'wh':10} {'ref':10} {'grp':4} {'strk':5} {'defs':4} {'bytes':8} {'tokens':7}")
for r in rows:
    print(
        f"{r['hero']:8} {r['id']:10} {str(r['viewBox']):14} {r['wh']:10} {r['ref_size']:10} "
        f"{r['groups']:4} {r['strokes']:5} {r['defs']:4} {r['bytes']:8} {r['tokens']:7}"
    )

toks_list = sorted(r["tokens"] for r in rows)
print("---")
print(f"Count={len(rows)}, min={toks_list[0]:,}, p25={toks_list[12]:,}, median={toks_list[25]:,}, p75={toks_list[37]:,}, max={toks_list[-1]:,}, sum={sum(toks_list):,}")
print(f"<= 31,700 tokens (fits 32K natively): {sum(t <= 31700 for t in toks_list)} / {len(toks_list)}")
print(f"<= 64,000 tokens (fits 64K):          {sum(t <= 64000 for t in toks_list)} / {len(toks_list)}")
print(f">  64,000 tokens:                     {sum(t >  64000 for t in toks_list)} / {len(toks_list)}")
(ROOT.parent / "audit_raw_50.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
