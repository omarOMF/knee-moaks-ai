"""Web pages of a few test knees, to show people: the model's read next to the OAI readers' read."""

from __future__ import annotations

import html
from pathlib import Path

from .data import load_prepared
from .predict import predict_prepared, reference_read
from .report import write_report

STYLE = """body{margin:0;background:#1C1C1E;color:#F2F2F7;font:15px/1.5 -apple-system,"Segoe UI",Roboto,Arial,sans-serif}
main{max-width:900px;margin:0 auto;padding:32px 20px 60px}h1{font-size:24px;margin:0 0 6px}h2{font-size:18px;margin:36px 0 6px}
p{color:#AEAEB2;margin:6px 0 14px}a{color:#64B5FF;margin-right:18px}table{width:100%;border-collapse:collapse;margin-top:12px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #3A3A3C}th{color:#AEAEB2;font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}#all th{cursor:pointer}summary{cursor:pointer;color:#AEAEB2}.same{color:#30D158}.off{color:#FF9F0A}"""


def pick(work: Path, n: int | None) -> list[str]:
    """Test knees chosen by the readers' grades alone (most abnormal findings first), never by how the model did."""
    manifest, _, y = load_prepared(work)
    test = manifest[(manifest.split == "test") & manifest.study_id.isin(y.index) & (manifest.status != "ok (no mask)")]
    count = (y.loc[test.study_id] > 0).sum(axis=1)
    first = test.assign(n=count.to_numpy()).sort_values(["n", "study_id"], ascending=[False, True])
    if n is None:
        return list(first.study_id)
    return list(first.drop_duplicates("patient_id").study_id.head(n))


def compare(pred, ref) -> dict:
    """Model against readers for one knee, over the items the readers graded."""
    truth = {t.name: int(g) for t, g in zip(ref.targets, ref.probs.argmax(1))}
    rows, same = [], 0
    found = false_alarms = abnormal = 0
    grades = pred.grades
    for k, t in enumerate(pred.targets):
        if t.name not in truth:
            continue
        g, m, flag = truth[t.name], int(grades[k]), pred.flagged(k)
        same += m == g
        abnormal += g > 0
        found += g > 0 and flag
        false_alarms += g == 0 and flag
        if g > 0 or flag:
            rows.append((t.label, g, m, float(pred.p_abnormal[k])))
    return {"items": len(truth), "same": same, "agree": same / max(1, len(truth)), "abnormal": abnormal,
            "found": found, "false_alarms": false_alarms, "rows": rows}


SORT = """<script>
document.querySelectorAll('#all th').forEach((h,c)=>h.onclick=()=>{const b=document.querySelector('#all tbody');
const d=h.dataset.d==='1'?-1:1;h.dataset.d=d;const v=r=>parseFloat(r.cells[c].dataset.v??r.cells[c].textContent);
[...b.rows].sort((x,y)=>d*(v(y)-v(x))).forEach(r=>b.append(r))});</script>"""


def write_examples(checkpoint: Path, work: Path, out: Path, n: int | None = 5, device: str | None = None,
                   eval_summary: dict | None = None, log=print) -> Path:
    """Pages for ``n`` test knees (None: all), numbered from the highest to the lowest exact agreement."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("knee*_*.html"):
        old.unlink()
    knees = []
    sids = pick(work, n)
    for i, sid in enumerate(sids):
        ref, pred = reference_read(work, sid), predict_prepared(checkpoint, work, sid, device)
        write_report(ref, out / f"tmp{i}_readers.html",
                     note="The OAI readers' MOAKS grades and the regions they were read in (no model).")
        write_report(pred, out / f"tmp{i}_model.html", eval_summary,
                     note="The model's read of a knee it was not trained on. Research use only.")
        knees.append({"i": i, "sid": sid, "side": str(pred.study["knee_side"]).lower(), **compare(pred, ref)})
        log(f"  {i + 1}/{len(sids)}")
    knees.sort(key=lambda k: (-k["agree"], k["sid"]))
    digits = max(2, len(str(len(knees))))
    summary, detail = [], []
    for r, k in enumerate(knees, 1):
        name = f"knee{r:0{digits}d}_{100 * k['agree']:.0f}pct"
        for kind in ("model", "readers"):
            (out / f"tmp{k['i']}_{kind}.html").replace(out / f"{name}_{kind}.html")
        links = f"<a href='{name}_model.html'>Model</a><a href='{name}_readers.html'>Readers</a>"
        caught = k["found"] / k["abnormal"] if k["abnormal"] else -1
        summary.append(f"<tr><td data-v={-r}><a href='#k{r}'>Knee {r}</a></td><td class=n data-v={k['agree']:.4f}>"
                       f"{k['agree']:.0%}</td><td class=n>{k['abnormal']}</td><td class=n data-v={caught:.4f}>"
                       f"{k['found']} of {k['abnormal']}</td><td class=n>{k['false_alarms']}</td><td data-v=0>{links}</td></tr>")
        rows = "".join(f"<tr><td>{html.escape(l)}</td><td class=n>{g}</td><td class='n {'same' if g == m else 'off'}'>{m}</td>"
                       f"<td class=n>{q:.0%}</td></tr>" for l, g, m, q in k["rows"])
        detail.append(f"<h2 id=k{r}>Knee {r} ({html.escape(k['side'])})</h2>{links}<p>Same grade on {k['same']} of {k['items']} "
                      f"items ({k['agree']:.0%}). The model flagged {k['found']} of the {k['abnormal']} items the readers graded "
                      f"abnormal, and {k['false_alarms']} that they graded normal.</p><details><summary>Items that either one "
                      "called abnormal</summary><table><tr><th>Item</th><th class=n>Readers</th><th class=n>Model</th>"
                      f"<th class=n>Model's probability of abnormal</th></tr>{rows}</table></details>")
        log(f"  {name}: {k['sid']}")
    which = ("These are all the test knees." if n is None else
             "They were chosen because the readers found the most abnormalities in them, not by how well the model did.")
    f = out / "index.html"
    f.write_text("<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,"
                 f"initial-scale=1'><title>Knee MOAKS AI: test knees</title><style>{STYLE}</style><main>"
                 f"<h1>Model and OAI readers on {len(knees)} test knees</h1><p>The model was not trained on these knees. {which} "
                 "They are listed from the highest to the lowest agreement, meaning the share of items with exactly the same "
                 "grade. A knee with few abnormal findings tends to score high because most of its items are 0, so look at the "
                 "abnormal items found as well. Click a heading to sort by it.</p><table id=all><thead><tr><th>Knee</th>"
                 "<th class=n>Same grade</th><th class=n>Abnormal items (readers)</th><th class=n>Found by the model</th>"
                 f"<th class=n>False alarms</th><th>Open</th></tr></thead><tbody>{''.join(summary)}</tbody></table>"
                 + "".join(detail) + f"</main>{SORT}</html>", encoding="utf-8")
    return f


# ---------------------------------------------------------------- knees chosen by how the model did

GROUPS = [
    ("well", "Complex knees the model read well",
     "Among the third of test knees with the most abnormal findings, the ones where the model's findings matched the readers' best."),
    ("poorly", "Complex knees the model read poorly",
     "Among the same complex knees, the ones where the model's findings matched the readers' worst."),
    ("typical", "Typical knees", "The ones in the middle: about half of all test knees went better than these and half went worse."),
]


def showcase_knees(checkpoint: Path, work: Path, n: int = 10):
    """{group: study ids}, from the predictions that ``evaluate`` saved. A knee's match is F1 over its items: high when
    the model flags what the readers graded abnormal and little else. One knee per person over all the groups."""
    import numpy as np
    import pandas as pd

    from .model import load_checkpoint

    saved = Path(checkpoint).parent / "eval_test" / "predictions.npz"
    if not saved.is_file():
        raise FileNotFoundError(f"{saved} is missing: score the test knees first (kneemoaks-ai evaluate)")
    z = np.load(saved, allow_pickle=True)
    model, cfg, _, extra = load_checkpoint(checkpoint)
    thr = np.array([extra.get("thresholds", {}).get(t.name, 0.5) for t in model.targets])
    y, flag = z["y"], (1.0 - z["probs"][:, :, 0]) >= thr
    bad, known = y > 0, y >= 0
    found, wrong = (bad & flag).sum(1), (known & ~bad & flag).sum(1)
    d = pd.DataFrame({"study_id": z["study_id"].astype(str), "abnormal": bad.sum(1),
                      "f1": 2 * found / np.maximum(1, bad.sum(1) + found + wrong)})
    manifest, _, _ = load_prepared(work)
    d = d.merge(manifest[["study_id", "patient_id", "status", "scans"]], on="study_id")
    many = d.abnormal.quantile(2 / 3)
    d["middle"] = (d.f1 - d.f1[d.abnormal > 0].median()).abs()
    usable = d[(d.status != "ok (no mask)") & (d.scans.fillna("").str.split(",").str.len() == len(cfg.series)) & (d.abnormal > 0)]
    complex_ = usable[usable.abnormal >= many]
    order = {"well": complex_.sort_values(["f1", "study_id"], ascending=[False, True]),
             "poorly": complex_.sort_values(["f1", "study_id"]), "typical": usable.sort_values(["middle", "study_id"])}
    out, used = {k: [] for k in order}, set()
    for i in range(max(map(len, order.values()), default=0)):  # in turn, so that no group takes another's knees
        for k, o in order.items():
            if len(out[k]) < n:
                r = next((r for r in o.itertuples() if r.patient_id not in used), None)
                if r is not None:
                    out[k].append(r.study_id)
                    used.add(r.patient_id)
        if all(len(v) >= n for v in out.values()):
            break
    return out


def write_showcase(checkpoint: Path, work: Path, out: Path, n: int = 10, device: str | None = None,
                   eval_summary: dict | None = None, log=print) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = showcase_knees(checkpoint, work, n)
    total, done, parts = sum(map(len, chosen.values())), 0, []
    for key, title, why in GROUPS:
        for old in out.glob(f"{key}[0-9]*.html"):
            old.unlink()
        rows = []
        for i, sid in enumerate(chosen[key], 1):
            ref, pred = reference_read(work, sid), predict_prepared(checkpoint, work, sid, device)
            c = compare(pred, ref)
            name = f"{key}{i:02d}_found{c['found']}of{c['abnormal']}"
            write_report(ref, out / f"{name}_readers.html",
                         note="The OAI readers' MOAKS grades and the regions they were read in (no model).")
            write_report(pred, out / f"{name}_model.html", eval_summary,
                         note="The model's read of a knee it was not trained on. Research use only.")
            rows.append(f"<tr><td>{key.capitalize()} {i}</td><td class=n>{c['found']} of {c['abnormal']}</td>"
                        f"<td class=n>{c['false_alarms']}</td><td class=n>{c['agree']:.0%}</td>"
                        f"<td><a href='{name}_model.html'>Model</a><a href='{name}_readers.html'>Readers</a></td></tr>")
            done += 1
            log(f"  {done}/{total}")
            log(f"  {name}: {sid}")
        parts.append(f"<h2>{title}</h2><p>{why}</p><table><tr><th>Knee</th><th class=n>Abnormal items found</th>"
                     f"<th class=n>False alarms</th><th class=n>Same grade</th><th>Open</th></tr>{''.join(rows)}</table>")
    f = out / "index.html"
    f.write_text("<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,"
                 f"initial-scale=1'><title>Knee MOAKS AI: chosen test knees</title><style>{STYLE}</style><main>"
                 f"<h1>Model and OAI readers on {total} chosen test knees</h1><p>The model was not trained on these knees. They "
                 "were chosen by how the model did, to show where it works and where it doesn't, so they do not show how well it "
                 f"does overall. The test results on all the knees do.</p>{''.join(parts)}</main></html>", encoding="utf-8")
    return f
