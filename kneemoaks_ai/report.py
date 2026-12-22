"""Self-contained interactive HTML report for one knee."""

from __future__ import annotations

import base64
import json
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

from . import regions

STRUCTURE_ORDER = [s[0] for s in regions.STRUCTURES] + ["WHOLE"]
STRUCTURE_NAME = {s[0]: s[1] for s in regions.STRUCTURES} | {"WHOLE": "Whole knee"}


def _pack(a: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode("ascii")


def _kind(t) -> str:
    k, f = t.region_key.lower(), t.field.lower()
    if k.endswith("_bml"):
        return "bml-size" if f.startswith("size") else "bml-other"
    if k.endswith("cartilage_lesion"):
        return "cart-area" if f == "size" else "cart-depth"
    if k.endswith("_osteophyte"):
        return "ost"
    if "morphology" in k:
        return "morph"
    if t.n_classes == 2:
        return "binary"
    return "grade"


# The part a finding is read in, for soft tissue findings: when the finding is abnormal the page colors this whole part.
FILL = {"ACL": ["acl"], "PCL": ["pcl"], "Patellar_Tendon": ["patellar_tendon"], "Hoffa-Synovitis": ["hoffa"],
        "effusion-synovitis": ["effusion"]}


def fill_of(t, seg) -> list[int]:
    """Region numbers to color for target t, or none: bone findings, and parts that are not outlined in this knee."""
    names = FILL.get(t.region_key) or (list(t.roi) if t.category in ("Meniscus", "Meniscal extrusion") else [])
    ids = [regions.SEG_INDEX[n] for n in names if n in regions.SEG_INDEX]
    return ids if ids and np.isin(seg, ids).any() else []


def part_center(seg, ids) -> list[int]:
    """The voxel of the part nearest its middle, so the page opens on it."""
    v = np.argwhere(np.isin(seg, ids))
    return [int(x) for x in v[((v - v.mean(0)) ** 2).sum(1).argmin()]]


def payload(pred, eval_summary: dict | None = None, note: str = "") -> dict:
    D, H, W = pred.volume.shape
    T, Dp, h, w = pred.heat.shape
    att = np.clip(pred.heat.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    if h > 64 and h % 2 == 0 and w % 2 == 0:  # keep the page small: the strongest of each 2 x 2 cells
        att = att.reshape(T, Dp, h // 2, 2, w // 2, 2).max((3, 5))
        h, w = h // 2, w // 2
    seg_classes = []
    for name in regions.SEG_CLASSES:
        label, color = regions.SEG_DISPLAY.get(name, ("Background", "#000000"))
        seg_classes.append({"name": name, "label": label, "color": color})
    targets = []
    for i, t in enumerate(pred.targets):
        ost = None
        fill = fill_of(t, pred.regions)
        if t.region_key.lower().endswith("_osteophyte"):
            pf = regions.plugin_field(t.region_key, t.field)
            ost = pf.item_id.split(".", 1)[1] if pf else None
        targets.append({
            "name": t.name,
            "label": t.label,
            "category": t.category,
            "structure": t.structure,
            "n": t.n_classes,
            "grade": int(pred.grades[i]),
            "p": round(float(pred.p_abnormal[i]), 4),
            "probs": [round(float(x), 4) for x in pred.probs[i, : t.n_classes]],
            "flag": pred.flagged(i),
            "peak": part_center(pred.regions, fill) if fill and pred.grades[i] > 0 else [int(v) for v in pred.peak(i)],
            "fill": fill,
            "sub": regions.subregion_code(t.region_key),
            "ost": ost,
            "kind": _kind(t),
            "relied": pred.relied_on(i) if hasattr(pred, "relied_on") else {},
        })
    ev = None
    if eval_summary:
        s = eval_summary.get("summary", {}).get("overall", {})
        ev = {"auc": s.get("auc"), "bacc": s.get("balanced_accuracy"), "exact": s.get("exact_accuracy"),
              "scans": eval_summary.get("scans"), "split": eval_summary.get("split")}
    from .series import ROLES

    vols = getattr(pred, "volumes", None) or {}
    order = [r for r in (getattr(pred, "roles", None) or list(vols)) if r in vols]
    scans = [{"role": r, "label": ROLES.get(r, r), "data": _pack(vols[r].astype(np.uint8))} for r in order]
    return {
        "scans": scans,
        "roleNames": ROLES,
        "dims": [D, H, W],
        "coarse": [Dp, h, w],
        "stride": pred.stride,
        "cell": H // h,
        "spacing": pred.geometry.spacing,
        "volume": _pack(pred.volume.astype(np.uint8)),
        "regions": _pack(pred.regions.astype(np.uint8)),
        "attention": _pack(att),
        "segClasses": seg_classes,
        "targets": targets,
        "structures": [{"key": k, "name": STRUCTURE_NAME[k]} for k in STRUCTURE_ORDER],
        "study": pred.study,
        "model": pred.model_info,
        "eval": ev,
        "note": note,
        "mode": "reference" if pred.model_info.get("backbone") == "OAI readers" else "ai",
        "created": datetime.now().strftime("%d %b %Y, %H:%M"),
    }


SCORED_HERE = {
    "femur": "Cartilage area and full-thickness loss · BML size, number and % · osteophytes at the margins",
    "patella": "Cartilage area and full-thickness loss · BML size, number and % · osteophytes",
    "tibia": "Cartilage area and full-thickness loss · BML size, number and % · osteophytes at the margins",
    "tibia_subspinous": "BML size, number and %",
    "meniscus": "Morphology by horn (signal, tears, maceration) · extrusion",
    "acl": "Complete tear · BML or cyst at the attachments · reconstruction",
    "pcl": "Complete tear · BML or cyst at the attachments",
    "patellar_tendon": "Signal abnormality",
    "tibia_cartilage": "Read as part of the tibial subregions",
    "hoffa": "Hoffa-synovitis (0–3)",
    "effusion": "Effusion-synovitis (0–3)",
}
SEG_SUB = {"medial_trochlea_femur": "MFa", "lateral_trochlea_femur": "LFa", "medial_central_femur": "MFc",
           "lateral_central_femur": "LFc", "medial_posterior_femur": "MFp", "lateral_posterior_femur": "LFp",
           "patella_medial": "PM", "patella_lateral": "PL", "tibia_medial_anterior": "MTa", "tibia_medial_central": "MTc",
           "tibia_medial_posterior": "MTp", "tibia_lateral_anterior": "LTa", "tibia_lateral_central": "LTc",
           "tibia_lateral_posterior": "LTp", "tibia_subspinous": "TSS"}


def regions_payload(volume: np.ndarray, seg: np.ndarray, study: dict, spacing: float, note: str = "",
                    stride: int = 2, cell: int = 4) -> dict:
    """A regions-only report: the MOAKS regions on a scan, no grades."""
    D, H, W = volume.shape
    coarse = seg[::stride, cell // 2 :: cell, cell // 2 :: cell]
    present = [i for i in range(1, len(regions.SEG_CLASSES)) if (seg == i).any()]
    att = np.zeros((len(present), *coarse.shape), np.uint8)
    targets = []
    for j, i in enumerate(present):
        name = regions.SEG_CLASSES[i]
        label, color = regions.SEG_DISPLAY[name]
        att[j] = (coarse == i).astype(np.uint8) * 255
        idx = np.argwhere(seg == i)
        c = idx.mean(0)
        peak = idx[np.argmin(((idx - c) ** 2).sum(1))]
        sub = SEG_SUB.get(name)
        key = ("tibia_subspinous" if name == "tibia_subspinous" else "femur" if name.endswith("femur") else
               "patella" if name.startswith("patella_") else "tibia" if name.startswith("tibia_") and name != "tibia_cartilage"
               else "meniscus" if "meniscus" in name else name)
        if sub:
            structure = next(k for k, _, subs, _ in regions.STRUCTURES if sub in subs)
        elif "meniscus" in name:
            structure = "TIB-M" if name.startswith("medial") else "TIB-L"
        else:
            structure = "WHOLE"
        targets.append({"name": name, "label": label + (f" ({sub})" if sub else ""), "category": "Region",
                        "structure": structure, "n": 2, "grade": 1, "p": 1.0, "probs": [0, 1], "flag": False,
                        "peak": [int(v) for v in peak], "sub": sub, "ost": None, "kind": "region", "color": color,
                        "scored": SCORED_HERE.get(key, "")})
    seg_classes = [{"name": n, "label": regions.SEG_DISPLAY.get(n, ("Background", "#000"))[0],
                    "color": regions.SEG_DISPLAY.get(n, ("", "#000000"))[1]} for n in regions.SEG_CLASSES]
    return {"dims": [D, H, W], "coarse": list(coarse.shape), "stride": stride, "cell": cell, "spacing": spacing,
            "volume": _pack(volume.astype(np.uint8)), "regions": _pack(seg.astype(np.uint8)), "attention": _pack(att),
            "segClasses": seg_classes, "targets": targets,
            "structures": [{"key": k, "name": STRUCTURE_NAME[k]} for k in STRUCTURE_ORDER],
            "study": study, "model": {}, "eval": None, "note": note, "mode": "regions",
            "created": datetime.now().strftime("%d %b %Y, %H:%M")}


def write_regions_report(volume, seg, out: Path, study: dict, spacing: float, note: str = "") -> Path:
    data = json.dumps(regions_payload(volume, seg, study, spacing, note), separators=(",", ":"))
    out = Path(out)
    out.write_text(TEMPLATE.replace("/*__DATA__*/null", data), encoding="utf-8")
    return out


def write_report(pred, out: Path, eval_summary: dict | None = None, note: str = "", moaks_doc: dict | None = None) -> Path:
    pl = payload(pred, eval_summary, note)
    pl["moaks"] = moaks_doc
    data = json.dumps(pl, separators=(",", ":"), default=str)
    html = TEMPLATE.replace("/*__DATA__*/null", data)
    out = Path(out)
    out.write_text(html, encoding="utf-8")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knee MOAKS AI report</title>
<meta name="claude:search" content="An interactive knee MRI report: a three-plane viewer of the knee's scans with MOAKS subregions and heat maps, and every MOAKS item with its suggested grade and probability. Pick a finding to see where the model looked and which scan it read it from. A radiology structured report or knee osteoarthritis scoring sheet.">
<style>
:root{--bg:#1C1C1E;--card:#2C2C2E;--line:#3A3A3C;--text:#F2F2F7;--muted:#8E8E93;--accent:#0A84FF;
--g0:#30D158;--g1:#FFD60A;--g2:#FF9F0A;--g3:#FF453A}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
-webkit-font-smoothing:antialiased}
header{display:flex;align-items:center;gap:16px;padding:18px 28px;border-bottom:1px solid var(--line);
position:sticky;top:0;background:rgba(28,28,30,.92);backdrop-filter:blur(14px);z-index:5}
.logo{width:34px;height:34px;border-radius:9px;background:linear-gradient(145deg,#0A84FF,#5E5CE6);display:grid;place-items:center}
h1{font-size:17px;margin:0;font-weight:600;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:12.5px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:var(--card);
border:1px solid var(--line);font-size:12px;color:var(--muted);white-space:nowrap}
.chip b{color:var(--text);font-weight:600}
.spacer{flex:1}
.banner{margin:14px 28px 0;padding:10px 14px;border-radius:12px;background:rgba(255,159,10,.12);
border:1px solid rgba(255,159,10,.35);color:#FFD08A;font-size:13px}
main{display:grid;grid-template-columns:minmax(560px,1.35fr) minmax(380px,1fr);gap:20px;padding:20px 28px 40px}
@media (max-width:1100px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px}
.card h2{font-size:13px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin:0 0 12px}
.viewer{display:grid;grid-template-columns:1fr 210px;gap:12px;align-items:start}
.view{position:relative;background:#000;border-radius:12px;overflow:hidden;cursor:crosshair}
.view canvas{display:block;width:100%;height:auto;image-rendering:auto}
.view .tag{position:absolute;left:10px;top:8px;font-size:11px;color:#fff;opacity:.85;text-shadow:0 1px 2px #000;pointer-events:none}
.view .edge{position:absolute;font-size:10px;color:#fff;opacity:.55;text-shadow:0 1px 2px #000;pointer-events:none}
.side{display:flex;flex-direction:column;gap:12px}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:12px}
.seg{display:inline-flex;background:#1C1C1E;border:1px solid var(--line);border-radius:10px;padding:2px}
.seg button{border:0;background:transparent;color:var(--muted);padding:6px 12px;border-radius:8px;font:inherit;font-size:12.5px;cursor:pointer}
.seg button.on{background:var(--line);color:var(--text)}
input[type=range]{flex:1;min-width:160px;accent-color:var(--accent)}
.legend{display:flex;flex-wrap:wrap;gap:6px 12px;margin-top:10px;font-size:11.5px;color:var(--muted)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.legend i{width:9px;height:9px;border-radius:3px;display:inline-block}
.selected{margin-top:12px;padding:12px 14px;border-radius:12px;background:#1C1C1E;border:1px solid var(--line);min-height:62px}
.selected .t{font-weight:600}
.bars{display:flex;gap:4px;margin-top:8px;align-items:flex-end;height:34px}
.bars div{flex:1;border-radius:4px 4px 2px 2px;background:var(--line);position:relative}
.bars div span{position:absolute;bottom:-16px;left:0;right:0;text-align:center;font-size:10px;color:var(--muted)}
.keys{display:flex;flex-wrap:wrap;gap:8px}
.key{display:flex;align-items:center;gap:8px;padding:7px 11px;border-radius:12px;background:#1C1C1E;border:1px solid var(--line);
cursor:pointer;font-size:12.5px;transition:border-color .15s}
.key:hover{border-color:var(--accent)}
.pip{width:10px;height:10px;border-radius:50%;flex:none}
.knee{display:grid;grid-template-columns:200px 1fr;gap:16px;align-items:start}
@media (max-width:1300px){.knee{grid-template-columns:1fr}.knee svg{max-width:260px;margin:0 auto;display:block}}
.knee svg{width:100%;height:auto}
.knee svg .r{cursor:pointer;transition:opacity .15s}
.knee svg .r:hover{opacity:.75}
.group{border-top:1px solid var(--line);padding:10px 0 4px}
.group:first-child{border-top:0;padding-top:0}
.gh{display:flex;align-items:center;gap:8px;cursor:pointer;user-select:none}
.gh .n{font-weight:600;font-size:13.5px}
.gh .s{color:var(--muted);font-size:12px;flex:1;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rows{margin:6px 0 4px}
.row{display:grid;grid-template-columns:1fr auto 86px;gap:10px;align-items:center;padding:5px 8px;border-radius:8px;cursor:pointer;font-size:12.5px}
.row:hover{background:#1C1C1E}
.row.on{background:rgba(10,132,255,.16)}
.row .v{justify-self:start;padding:2px 8px;border-radius:999px;font-weight:600;font-size:11.5px;color:#000}
.meter{height:6px;border-radius:3px;background:var(--line);position:relative;overflow:hidden}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:3px}
.meter+small{display:block;color:var(--muted);font-size:10.5px;margin-top:2px}
.collapsed .rows{display:none}
.knee>div{min-width:0}
.gh .s{min-width:0}
.row>div:first-child{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.group .row.rest{display:none}
.group.showall .row.rest{display:grid}
.more{font-size:12px;color:var(--accent);cursor:pointer;padding:4px 8px;user-select:none}
.group.showall .more{display:none}
body.ref .meter,body.ref .meter+small,body.ref .key .pct{display:none}
body.ref .row{grid-template-columns:1fr auto}
footer{color:var(--muted);font-size:12px;padding:0 28px 30px;max-width:1100px}
.stat{display:flex;gap:18px;flex-wrap:wrap}
.stat div{display:flex;flex-direction:column}
.stat b{font-size:20px;font-weight:600;letter-spacing:-.02em}
.stat small{color:var(--muted);font-size:11.5px}
.loading{position:fixed;inset:0;display:grid;place-items:center;background:var(--bg);z-index:50;color:var(--muted)}
.relied{margin-top:10px;font-size:11.5px;color:var(--muted)}
.relied .bar{display:flex;height:8px;border-radius:4px;overflow:hidden;margin:5px 0 4px;background:var(--line)}
.relied .bar i{display:block;height:100%}
.relied .lab{display:flex;gap:12px;flex-wrap:wrap}
.relied .lab span{display:inline-flex;align-items:center;gap:5px}
.relied .lab b{color:var(--text);font-weight:600}
.dl{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border-radius:999px;background:var(--card);border:1px solid var(--line);
color:var(--text);font:inherit;font-size:12px;cursor:pointer}
.dl:hover{border-color:var(--accent)}
</style>
</head>
<body>
<div class="loading" id="loading">Loading the scan…</div>
<header>
  <div class="logo"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round"><path d="M8 3c0 4 1 6 4 7s4 3 4 6v5"/><path d="M8 21v-4c0-2 1-3 3-3"/><circle cx="12" cy="10.5" r="1.6" fill="#fff" stroke="none"/></svg></div>
  <div><h1 id="title">Knee MOAKS · AI read</h1><div class="sub" id="studyline"></div></div>
  <div class="spacer"></div>
  <span class="chip" id="sidechip"></span>
  <span class="chip" id="modelchip"></span>
  <button class="dl" id="dljson" hidden>⤓ MOAKS JSON</button>
  <button class="dl" id="dlcsv" hidden>⤓ MOAKS CSV</button>
</header>
<div class="banner" id="banner" hidden></div>
<main>
  <section>
    <div class="card">
      <h2>Scan</h2>
      <div class="viewer">
        <div class="view" id="v-sag"><canvas></canvas><div class="tag">Sagittal</div></div>
        <div class="side">
          <div class="view" id="v-cor"><canvas></canvas><div class="tag">Coronal</div></div>
          <div class="view" id="v-ax"><canvas></canvas><div class="tag">Axial</div></div>
        </div>
      </div>
      <div class="controls">
        <div class="seg" id="scans" hidden></div>
        <div class="seg" id="layers">
          <button data-k="regions" class="on">Regions</button>
          <button data-k="heat" class="on">Heat map</button>
          <button data-k="plain">Scan only</button>
        </div>
        <input type="range" id="slice" min="0" max="0" value="0" aria-label="Sagittal slice">
        <span class="chip" id="slicechip"></span>
      </div>
      <div class="legend" id="legend"></div>
      <div class="selected" id="selected"><span class="sub">Pick a finding to see the evidence the model found for it.</span></div>
    </div>
    <div class="card" style="margin-top:20px" id="keyscard">
      <h2 id="keyshead">Most likely findings</h2>
      <div class="keys" id="keys"></div>
    </div>
  </section>
  <section>
    <div class="card">
      <h2>MOAKS by structure</h2>
      <div class="knee">
        <svg id="kneeart" viewBox="0 0 340 520" role="img" aria-label="Knee map coloured by predicted grade"></svg>
        <div id="groups"></div>
      </div>
    </div>
    <div class="card" style="margin-top:20px" id="perfcard" hidden>
      <h2>Model performance</h2>
      <div class="stat" id="perf"></div>
    </div>
  </section>
</main>
<footer id="foot"></footer>
<script>
const DATA = /*__DATA__*/null;
const GRADE = ["#30D158","#FFD60A","#FF9F0A","#FF453A"];
const gcol = g => GRADE[Math.max(0, Math.min(3, g))];
async function inflate(b64){
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const ds = new Blob([bin]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(ds).arrayBuffer());
}
const $ = s => document.querySelector(s);
const el = (tag, attrs={}, kids=[]) => { const e = document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) { if (k==="text") e.textContent=v; else if (k==="html") e.innerHTML=v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v); }
  for (const k of kids) e.appendChild(k); return e; };
function hex(c){ const n=parseInt(c.slice(1),16); return [(n>>16)&255,(n>>8)&255,n&255]; }
function valueText(t){
  if (t.kind==="region") return "";
  const g=t.grade;
  if (t.kind==="binary") return g ? "Present" : "Absent";
  if (t.kind==="morph") return g ? "Abnormal" : "Normal";
  return String(g);
}
function valueColor(t){
  if (t.kind==="region") return t.color;
  if (t.kind==="binary"||t.kind==="morph") return t.grade ? GRADE[2] : GRADE[0];
  return gcol(t.grade);
}

let V, R, A, D, H, W, Dp, Hc, Wc, S, CELL, SCANS=[];
const st = {d:0,h:0,w:0,sel:-1,regions:true,heat:true,scan:0};
const SCANCOL = {sag_fs:"#64D2FF", cor:"#BF5AF2", sag_3d:"#FFD60A"};
const COLORS = DATA.segClasses.map(c => hex(c.color));

function setup(){
  [D,H,W] = DATA.dims; [Dp,Hc,Wc] = DATA.coarse; S = DATA.stride; CELL = DATA.cell;
  st.d = Math.floor(D*0.3); st.h = Math.floor(H/2); st.w = Math.floor(W/2);
  const s = DATA.study||{};
  const bits = [];
  if (s.patient_id) bits.push("Patient "+s.patient_id);
  if (s.study_date) bits.push(s.study_date.replace(/(\d{4})(\d{2})(\d{2})/,"$1-$2-$3"));
  if (s.series_description) bits.push(s.series_description);
  bits.push("Report "+DATA.created);
  $("#studyline").textContent = bits.join(" · ");
  $("#sidechip").innerHTML = "<b>"+(s.knee_side||"Knee")+"</b> knee";
  const m = DATA.model||{};
  $("#modelchip").innerHTML = "Model <b>"+(m.backbone||"")+"</b>"+(m.epoch?" · epoch "+m.epoch:"");
  if (DATA.note){ $("#banner").hidden=false; $("#banner").textContent=DATA.note; }
  const REF = DATA.mode==="reference" || DATA.mode==="regions";
  if (DATA.mode==="regions"){ document.body.classList.add("ref","regmode"); $("#title").textContent="Knee MOAKS · Regions";
    $("#modelchip").innerHTML="<b>MOAKS subregions</b>"; $("#keyscard").hidden=true; }
  if (DATA.mode==="reference"){ document.body.classList.add("ref"); $("#title").textContent="Knee MOAKS · Reference read"; $("#keyshead").textContent="Findings";
    $("#modelchip").innerHTML="Grades from the <b>OAI readers</b>"; }
  if (DATA.eval && DATA.eval.auc!=null){
    $("#perfcard").hidden=false;
    const e=DATA.eval, f=v=>v==null?"–":v.toFixed(2);
    $("#perf").innerHTML = `<div><b>${f(e.auc)}</b><small>Mean AUC, normal vs abnormal</small></div>
      <div><b>${f(e.bacc)}</b><small>Balanced accuracy</small></div>
      <div><b>${f(e.exact)}</b><small>Exact grade agreement</small></div>
      <div><b>${e.scans}</b><small>Held-out ${e.split} scans</small></div>`;
  }
  if (DATA.mode==="regions") $("#foot").innerHTML = "MOAKS subregions drawn on this scan. Pick a region to highlight it and see what MOAKS scores there. Left knees are shown mirrored so medial is always on the same side.";
  else $("#foot").innerHTML = REF ? "OAI MOAKS reference grades with 3DReasonKnee's region masks (nnU-Net, CC BY 4.0). Picking a finding shows the region it is read in. Left knees are shown mirrored so medial is always on the same side." : "Research prototype. Grades are suggestions from a model trained on OAI MOAKS reads, for a trained reader to confirm. Not for clinical use. "+
    "For the menisci, ligaments, tendon, Hoffa fat pad and effusion, the whole part is red when it is called abnormal; the red does not mark the exact spot within it. For bone and cartilage, heat maps show how much each location added to the predicted grade over normal. Slice spacing "+DATA.spacing+" mm; left knees are shown mirrored so medial is always on the same side.";
  const sl = $("#slice"); sl.max = D-1; sl.value = st.d; sl.oninput = () => { st.d = +sl.value; draw(); };
  document.querySelectorAll("#layers button").forEach(b => b.onclick = () => {
    const k=b.dataset.k;
    if (k==="plain"){ st.regions=false; st.heat=false; }
    else st[k] = !st[k];
    document.querySelector('#layers [data-k=regions]').classList.toggle("on", st.regions);
    document.querySelector('#layers [data-k=heat]').classList.toggle("on", st.heat);
    document.querySelector('#layers [data-k=plain]').classList.toggle("on", !st.regions && !st.heat);
    draw();
  });
  const used = new Uint8Array(256); for (let i=0;i<R.length;i++) used[R[i]]=1; const lg = $("#legend");
  DATA.segClasses.forEach((c,i) => { if (i>0 && used[i]) lg.appendChild(el("span",{},[el("i",{style:"background:"+c.color}), document.createTextNode(c.label)])); });
  if (SCANS.length > 1){
    const sb = $("#scans"); sb.hidden = false;
    SCANS.forEach((sc,k) => { const b = el("button",{text:sc.label, class:k===0?"on":"", onclick:()=>{
      st.scan=k; V=sc.arr; sb.querySelectorAll("button").forEach((x,j)=>x.classList.toggle("on", j===k)); draw(); }}); sb.appendChild(b); });
  }
  if (DATA.moaks){
    const save=(name,type,text,btn)=>{
      const a=el("a",{href:URL.createObjectURL(new Blob([text],{type})),download:name}); document.body.appendChild(a); a.click(); a.remove();
      // inside a host page that blocks downloads, copy instead
      if (window.self!==window.top && navigator.clipboard){ navigator.clipboard.writeText(text).then(()=>{ const t=btn.textContent; btn.textContent="Copied "+name; setTimeout(()=>btn.textContent=t,1800); }).catch(()=>{}); } };
    $("#dljson").hidden=false; $("#dlcsv").hidden=false;
    $("#dljson").onclick=e=>save("moaks.json","application/json",JSON.stringify(DATA.moaks,null,1),e.currentTarget);
    $("#dlcsv").onclick=e=>{ const btn=e.currentTarget; const it=DATA.moaks.items; const cols=["target","label","category","structure","subregion","grade","p_abnormal","flagged"];
      const q=v=>{ v=String(v); return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v; };
      save("moaks.csv","text/csv",[cols.join(",")].concat(it.map(r=>cols.map(c=>q(r[c])).join(","))).join("\n"),btn); };
  }
  views.forEach(v => bindView(v));
  document.addEventListener("keydown", e => {
    if (e.key==="ArrowUp"||e.key==="ArrowDown"){ st.d = clamp(st.d + (e.key==="ArrowUp"?1:-1),0,D-1); draw(); e.preventDefault(); }
  });
  buildFindings(); buildKnee(); buildKeys(); draw();
}
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));

// views: map display (x,y) <-> voxel; lateral on the viewer's left in coronal and axial
const views = [
  {id:"v-sag", w:()=>W, h:()=>H, vox:(x,y)=>[st.d,y,x], pos:()=>[st.w,st.h], scroll:dz=>{st.d=clamp(st.d+dz,0,D-1);},
   set:(x,y)=>{st.w=x; st.h=y;}, edges:[["Anterior","left"],["Posterior","right"],["Superior","top"]]},
  {id:"v-cor", w:()=>D, h:()=>H, vox:(x,y)=>[D-1-x,y,st.w], pos:()=>[D-1-st.d,st.h], scroll:dz=>{st.w=clamp(st.w+dz,0,W-1);},
   set:(x,y)=>{st.d=D-1-x; st.h=y;}, edges:[["Lateral","left"],["Medial","right"]]},
  {id:"v-ax", w:()=>D, h:()=>W, vox:(x,y)=>[D-1-x,st.h,y], pos:()=>[D-1-st.d,st.w], scroll:dz=>{st.h=clamp(st.h+dz,0,H-1);},
   set:(x,y)=>{st.d=D-1-x; st.w=y;}, edges:[["Lateral","left"],["Medial","right"],["Anterior","top"]]},
];
function bindView(v){
  const box = document.getElementById(v.id), cv = box.querySelector("canvas");
  v.cv = cv; v.ctx = cv.getContext("2d"); v.box = box;
  cv.width = v.w(); cv.height = v.h();
  v.img = v.ctx.createImageData(cv.width, cv.height);
  v.heat = document.createElement("canvas");
  for (const [txt,where] of v.edges){
    const e = el("div",{class:"edge",text:txt}); box.appendChild(e);
    if (where==="left") Object.assign(e.style,{left:"8px",top:"50%"});
    if (where==="right") Object.assign(e.style,{right:"8px",top:"50%"});
    if (where==="top") Object.assign(e.style,{left:"50%",top:"8px",transform:"translateX(-50%)"});
  }
  const toVox = ev => { const r = cv.getBoundingClientRect();
    return [clamp(Math.floor((ev.clientX-r.left)/r.width*cv.width),0,cv.width-1), clamp(Math.floor((ev.clientY-r.top)/r.height*cv.height),0,cv.height-1)]; };
  let drag=false;
  cv.addEventListener("mousedown", ev => { drag=true; const [x,y]=toVox(ev); v.set(x,y); draw(); });
  window.addEventListener("mouseup", () => drag=false);
  cv.addEventListener("mousemove", ev => { if (drag){ const [x,y]=toVox(ev); v.set(x,y); draw(); } });
  cv.addEventListener("wheel", ev => { ev.preventDefault(); v.scroll(ev.deltaY>0?1:-1); draw(); }, {passive:false});
}
function draw(){
  $("#slice").value = st.d;
  $("#slicechip").innerHTML = "Slice <b>"+(st.d+1)+"</b> / "+D;
  for (const v of views) drawView(v);
}
function drawView(v){
  const cw=v.cv.width, ch=v.cv.height, px=v.img.data;
  for (let y=0;y<ch;y++) for (let x=0;x<cw;x++){
    const [d,h,w] = v.vox(x,y); const i = (d*H+h)*W+w;
    let g = V[i], r=g, gg=g, b=g;
    if (st.regions){ const c=R[i]; if (c>0){ const k=COLORS[c]; r=g*0.62+k[0]*0.38; gg=g*0.62+k[1]*0.38; b=g*0.62+k[2]*0.38; } }
    const o=(y*cw+x)*4; px[o]=r; px[o+1]=gg; px[o+2]=b; px[o+3]=255;
  }
  const t = st.sel>=0 ? DATA.targets[st.sel] : null, part = t && t.fill && t.fill.length>0;
  if (st.heat && part && t.grade>0) fillPart(v, t.fill);
  v.ctx.putImageData(v.img,0,0);
  if (st.heat && t && !part) drawHeat(v);
  // crosshair
  const [cx,cy]=v.pos(); const c=v.ctx; c.save(); c.strokeStyle="rgba(10,132,255,.55)"; c.lineWidth=Math.max(0.6,cw/420);
  c.setLineDash([3,3]); c.beginPath(); c.moveTo(cx+0.5,0); c.lineTo(cx+0.5,ch); c.moveTo(0,cy+0.5); c.lineTo(cw,cy+0.5); c.stroke(); c.restore();
}
function fillPart(v, ids){ // color the whole abnormal part red, with a brighter edge
  const cw=v.cv.width, ch=v.cv.height, px=v.img.data, isIn=new Uint8Array(256); ids.forEach(k=>isIn[k]=1);
  const on=(x,y)=>{ if (x<0||y<0||x>=cw||y>=ch) return 0; const [d,h,w]=v.vox(x,y); return isIn[R[(d*H+h)*W+w]]; };
  for (let y=0;y<ch;y++) for (let x=0;x<cw;x++) if (on(x,y)){
    const [d,h,w]=v.vox(x,y), g=V[(d*H+h)*W+w], a=(on(x-1,y)&&on(x+1,y)&&on(x,y-1)&&on(x,y+1))?0.5:0.9, o=(y*cw+x)*4;
    px[o]=g*(1-a)+255*a; px[o+1]=g*(1-a)+59*a; px[o+2]=g*(1-a)+48*a;
  }
}
// menisci, ligaments, synovitis, cysts and bursae come first in the list of main findings
function soft(t){ return /Menisc|Ligament|Synovitis|Periarticular/.test(t.category) ? 1 : 0; }
function heatColor(a){ // transparent -> amber -> red, only the upper part of the range
  const t=Math.max(0,(Math.min(1,a)-0.25)/0.75);
  return [255, Math.round(214-170*t), Math.round(10+20*(1-t)), Math.round(255*0.68*Math.pow(t,0.8))];
}
function drawHeat(v){
  // coarse grid for this view
  const base = st.sel*Dp*Hc*Wc;
  let cw, ch, sample;
  if (v.id==="v-sag"){ const dp=clamp(Math.round(st.d/S),0,Dp-1); cw=Wc; ch=Hc; sample=(x,y)=>A[base+(dp*Hc+y)*Wc+x]; }
  else if (v.id==="v-cor"){ const wc=clamp(Math.floor(st.w/CELL),0,Wc-1); cw=Dp; ch=Hc; sample=(x,y)=>A[base+((Dp-1-x)*Hc+y)*Wc+wc]; }
  else { const hc=clamp(Math.floor(st.h/CELL),0,Hc-1); cw=Dp; ch=Wc; sample=(x,y)=>A[base+((Dp-1-x)*Hc+hc)*Wc+y]; }
  const hc=v.heat; hc.width=cw; hc.height=ch; const hx=hc.getContext("2d"); const im=hx.createImageData(cw,ch);
  for (let y=0;y<ch;y++) for (let x=0;x<cw;x++){ const a=sample(x,y)/255; const [r,g,b,al]=heatColor(a); const o=(y*cw+x)*4; im.data[o]=r; im.data[o+1]=g; im.data[o+2]=b; im.data[o+3]=al; }
  hx.putImageData(im,0,0);
  const c=v.ctx; c.save(); c.imageSmoothingEnabled=true; c.imageSmoothingQuality="high";
  // a cell spans CELL voxels in-plane and S slices across
  if (v.id==="v-sag") c.drawImage(hc,0,0,cw*CELL,ch*CELL);
  else c.drawImage(hc,0,0,cw*S,ch*CELL);
  c.restore();
}
function select(i, jump=true){
  st.sel=i;
  document.querySelectorAll(".row").forEach(r => r.classList.toggle("on", +r.dataset.i===i));
  const t = DATA.targets[i];
  if (jump){ [st.d,st.h,st.w] = t.peak; }
  if (t.kind==="region"){
    $("#selected").innerHTML = `<div class="t"><span class="pip" style="display:inline-block;background:${t.color};margin-right:8px"></span>${t.label}</div><div class="sub" style="margin-top:4px">MOAKS scores here: ${t.scored||"–"}</div>`;
    draw(); return;
  }
  const bars = t.probs.map((p,k)=>`<div style="height:${Math.max(4,p*34)}px;background:${(t.kind==='binary'||t.kind==='morph')?(k?GRADE[2]:GRADE[0]):gcol(k)}"><span>${(t.kind==='binary')?(k?'Yes':'No'):(t.kind==='morph'?(k?'#'+k:'Nl'):k)}</span></div>`).join("");
  $("#selected").innerHTML = `<div style="display:flex;justify-content:space-between;gap:12px;align-items:center">
     <div><div class="t">${t.label}</div><div class="sub">${t.category} · ${DATA.mode==="reference"?"reader grade":"predicted"} <b style="color:${valueColor(t)}">${valueText(t)}</b>${DATA.mode==="reference"?"":" · P(abnormal) "+(t.p*100).toFixed(0)+"%"+(t.flag?" · above its threshold":"")}</div></div>
     ${DATA.mode==="reference"?"":`<div class="bars" style="width:${Math.min(220,t.probs.length*30)}px;margin-bottom:14px">${bars}</div>`}</div>${reliedHTML(t)}`;
  draw();
}
function reliedHTML(t){
  const r=t.relied||{}; const ks=Object.keys(r); if (ks.length<2) return "";
  const nm=k=>(DATA.roleNames&&DATA.roleNames[k])||k;
  return `<div class="relied">${t.fill&&t.fill.length?(t.grade>0?"The whole part is colored, not the exact spot.<br>":"Not called abnormal, so nothing is colored.<br>"):""}At the strongest evidence, how much each scan counted
    <div class="bar">${ks.map(k=>`<i style="width:${(r[k]*100).toFixed(1)}%;background:${SCANCOL[k]||'#8E8E93'}"></i>`).join("")}</div>
    <div class="lab">${ks.map(k=>`<span><i class="pip" style="background:${SCANCOL[k]||'#8E8E93'};width:8px;height:8px"></i>${nm(k)} <b>${(r[k]*100).toFixed(0)}%</b></span>`).join("")}</div></div>`;
}
function buildFindings(){
  const box = $("#groups"); box.innerHTML="";
  for (const s of DATA.structures){
    const items = DATA.targets.map((t,i)=>[t,i]).filter(([t])=>t.structure===s.key);
    if (!items.length) continue;
    const worst = Math.max(0,...items.filter(([t])=>!["binary","morph","bml-other"].includes(t.kind)).map(([t])=>t.grade),
                           ...items.filter(([t])=>["binary","morph"].includes(t.kind)).map(([t])=>t.grade?2:0));
    const abn = items.filter(([t])=>t.grade>0).sort((a,b)=>b[0].p-a[0].p);
    const summ = DATA.mode==="regions" ? items.map(([t])=>t.sub||"").filter(Boolean).join(" · ") :
      abn.length ? abn.slice(0,4).map(([t])=>shortName(t)+" "+valueText(t)).join(", ")+(abn.length>4?" …":"") : "No findings";
    const rows = el("div",{class:"rows"});
    items.sort((a,b)=>(b[0].grade>0)-(a[0].grade>0) || b[0].p-a[0].p);
    const nRest = items.filter(([t])=>!(t.grade>0||t.flag)).length;
    for (const [t,i] of items){
      const row = el("div",{class:"row"+((t.grade>0||t.flag)?"":" rest"),"data-i":i,onclick:()=>select(i)});
      row.appendChild(el("div",{text:t.label,title:t.name}));
      row.appendChild(el("span",{class:"v",text:valueText(t),style:"background:"+valueColor(t)+(t.kind==="region"?";width:14px;height:14px;padding:0":"")}));
      const meter = el("div",{},[el("div",{class:"meter"},[el("i",{style:`width:${(t.p*100).toFixed(0)}%;background:${t.flag?GRADE[2]:'#636366'}`})]), el("small",{text:"P(abnormal) "+(t.p*100).toFixed(0)+"%"})]);
      row.appendChild(meter);
      rows.appendChild(row);
    }
    if (nRest && nRest<items.length) rows.appendChild(el("div",{class:"more",text:`Show ${nRest} normal item${nRest>1?"s":""}`,
      onclick:e=>e.currentTarget.closest(".group").classList.add("showall")}));
    const g = el("div",{class:"group"+(abn.length?"":" collapsed showall")},[
      el("div",{class:"gh",onclick:e=>e.currentTarget.parentNode.classList.toggle("collapsed")},[
        el("span",{class:"pip",style:"background:"+(DATA.mode==="regions"?"#636366":gcol(worst))}), el("span",{class:"n",text:s.name}), el("span",{class:"s",text:summ})]),
      rows]);
    box.appendChild(g);
  }
}
function shortName(t){
  const k=t.kind;
  if (k==="bml-size") return "BML"; if (k==="cart-area") return "Cart area"; if (k==="cart-depth") return "Cart FT";
  if (k==="ost") return "Ost"; return t.label.split(" · ")[0];
}
function buildKeys(){
  const box=$("#keys"); const list=DATA.targets.map((t,i)=>[t,i]).filter(([t])=>t.flag).sort((a,b)=>soft(b[0])-soft(a[0]) || b[0].p-a[0].p).slice(0,10);
  if (!list.length){ box.appendChild(el("span",{class:"sub",text:"No finding passes its threshold."})); return; }
  for (const [t,i] of list) box.appendChild(el("div",{class:"key",onclick:()=>select(i)},[
    el("span",{class:"pip",style:"background:"+valueColor(t)}), el("span",{text:t.label+" · "+valueText(t)}),
    el("span",{class:"sub pct",text:(t.p*100).toFixed(0)+"%"})]));
}
// Knee map, same drawing as the Weasis plugin
const SURF = {PM:"M170 42c-40 2-66 20-68 44 0 24 30 46 68 54z", PL:"M170 42c46 2 74 22 74 46-2 24-36 46-74 52z",
  MFa:"M82 208c28-8 58-6 88 4v38h-24c-8 0-14 4-16 10H80z", LFa:"M258 208c-28-8-58-6-88 4v38h24c8 0 14 4 16 10h50z",
  MFc:"M78 266h62v46H78z", LFc:"M200 266h62v46h-62z", MFp:"M78 316h62v16c0 16-12 26-30 26s-32-10-32-26z", LFp:"M200 316h62v16c0 16-14 26-32 26s-30-10-30-26z"};
const BANDS = {MTa:[118,446,46,50,390,430], MTc:[118,446,46,50,430,462], MTp:[118,446,46,50,462,502],
  LTa:[222,446,42,44,398,432], LTc:[222,446,42,44,432,462], LTp:[222,446,42,44,462,496]};
const OST = {OstPS:[170,26],OstPI:[170,166],OstPM:[74,88],OstPL:[266,88],OstTrM:[78,204],OstTrL:[262,204],OstFCM:[64,290],OstFCL:[276,290],OstFPM:[92,362],OstFPL:[248,362],OstTM:[52,452],OstTL:[288,452]};
function subGrade(sub){
  let g=-1, best=-1, bp=-1;
  DATA.targets.forEach((t,i)=>{ if (t.sub===sub && (t.kind==="cart-area"||t.kind==="bml-size")){ if (t.grade>g) g=t.grade; if (t.p>bp){bp=t.p;best=i;} } });
  return [g,best];
}
function buildKnee(){
  const svg=$("#kneeart"); const NS="http://www.w3.org/2000/svg";
  const mk=(tag,a)=>{const e=document.createElementNS(NS,tag); for(const[k,v] of Object.entries(a)) e.setAttribute(k,v); return e;};
  const defs=mk("defs",{}); svg.appendChild(defs);
  const grad=mk("linearGradient",{id:"bone",x1:"0",y1:"0",x2:"0",y2:"1"});
  grad.appendChild(mk("stop",{offset:"0","stop-color":"#F4EBDB"})); grad.appendChild(mk("stop",{offset:"1","stop-color":"#B49E7E"}));
  defs.appendChild(grad);
  const caps=[["PATELLA · FROM BEHIND",46,20],["FEMUR · FROM BELOW",36,194],["TIBIA · FROM ABOVE",36,392],["Medial",40,514],["Lateral",262,514]];
  for (const [txt,x,y] of caps){ const t=mk("text",{x,y,fill:"#8E8E93","font-size":"10","letter-spacing":".06em"}); t.textContent=txt; svg.appendChild(t); }
  for (const d of ["M170 30c60 0 92 24 92 56s-42 66-92 74c-50-8-92-42-92-74s32-56 92-56z",
    "M66 214c0-14 34-20 104-20s104 6 104 20l6 108c0 30-22 44-46 44-20 0-32-14-34-32l-4-50c-4-12-14-16-26-16s-22 4-26 16l-4 50c-2 18-14 32-34 32-24 0-46-14-46-44z",
    "M58 430c0-26 40-30 112-30s112 4 112 30l4 50c0 26-34 30-116 30s-116-4-116-30z"]) svg.appendChild(mk("path",{d,fill:"url(#bone)",opacity:".9"}));
  const paint=(node,sub)=>{ let [g,best]=subGrade(sub);
    const ri = DATA.mode==="regions" ? DATA.targets.findIndex(t=>t.sub===sub) : -1;
    if (ri>=0){ best=ri; node.setAttribute("fill", DATA.targets[ri].color); node.setAttribute("fill-opacity",".9"); }
    else { node.setAttribute("fill", g<=0?"#C9DCEE":gcol(g)); node.setAttribute("fill-opacity", g<0?".25":g===0?".55":".92"); }
    node.setAttribute("stroke","#1C1C1E"); node.setAttribute("stroke-width","1.2"); node.classList.add("r");
    const ti=document.createElementNS(NS,"title"); ti.textContent=sub+(g<0||ri>=0?"":" · grade "+g); node.appendChild(ti);
    if (best>=0) node.addEventListener("click",()=>select(best)); svg.appendChild(node); };
  for (const [sub,d] of Object.entries(SURF)) paint(mk("path",{d}),sub);
  for (const [sub,[cx,cy,rx,ry,y0,y1]] of Object.entries(BANDS)){
    const id="clip"+sub; const cp=mk("clipPath",{id}); cp.appendChild(mk("rect",{x:cx-rx-2,y:y0,width:2*rx+4,height:y1-y0})); defs.appendChild(cp);
    paint(mk("ellipse",{cx,cy,rx,ry,"clip-path":`url(#${id})`}),sub);
  }
  { const [g,best]=subGrade("TSS"); const n=mk("path",{d:"M164 440c4-10 8-10 10-2 2-8 6-8 10 2z"}); paint(n,"TSS"); }
  for (const [code,[x,y]] of Object.entries(OST)){
    if (DATA.mode==="regions") continue;
    const i=DATA.targets.findIndex(t=>t.ost===code); const g=i>=0?DATA.targets[i].grade:-1;
    const c=mk("circle",{cx:x,cy:y,r:g>0?8:6,fill:g<0?"#3A3A3C":g===0?"#8E8E93":gcol(g),stroke:"#1C1C1E","stroke-width":"2"}); c.classList.add("r");
    const ti=document.createElementNS(NS,"title"); ti.textContent=code+(g<0?"":" · grade "+g); c.appendChild(ti);
    if (i>=0) c.addEventListener("click",()=>select(i)); svg.appendChild(c);
  }
}
(async () => {
  try {
    [V,R,A] = await Promise.all([inflate(DATA.volume), inflate(DATA.regions), inflate(DATA.attention)]);
    SCANS = await Promise.all((DATA.scans||[]).map(async sc => ({...sc, arr: await inflate(sc.data)})));
    if (SCANS.length) V = SCANS[0].arr;
    setup();
    const first = DATA.targets.map((t,i)=>[t,i]).filter(([t])=>t.flag).sort((a,b)=>soft(b[0])-soft(a[0]) || b[0].p-a[0].p)[0];
    const startAt = DATA.mode==="regions" ? DATA.targets.findIndex(t=>t.sub==="MFc") : -1;
    if (startAt>=0) select(startAt); else if (first) select(first[1]); else draw();
  } catch(e){ $("#loading").textContent = "Could not open the report data: "+e; return; }
  $("#loading").remove();
})();
</script>
</body>
</html>
"""
