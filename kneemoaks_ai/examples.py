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
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.same{color:#30D158}.off{color:#FF9F0A}"""


def pick(work: Path, n: int) -> list[str]:
    """Test knees chosen by the readers' grades alone (most abnormal findings first), never by how the model did."""
    manifest, _, y = load_prepared(work)
    test = manifest[(manifest.split == "test") & manifest.study_id.isin(y.index) & (manifest.status != "ok (no mask)")]
    count = (y.loc[test.study_id] > 0).sum(axis=1)
    first = test.assign(n=count.to_numpy()).sort_values(["n", "study_id"], ascending=[False, True])
    return list(first.drop_duplicates("patient_id").study_id.head(n))


def write_examples(checkpoint: Path, work: Path, out: Path, n: int = 5, device: str | None = None,
                   eval_summary: dict | None = None, log=print) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for i, sid in enumerate(pick(work, n), 1):
        ref, pred = reference_read(work, sid), predict_prepared(checkpoint, work, sid, device)
        write_report(ref, out / f"knee{i}_readers.html",
                     note="The OAI readers' MOAKS grades and the regions they were read in (no model).")
        write_report(pred, out / f"knee{i}_model.html", eval_summary,
                     note="The model's read of a knee it was not trained on. Research use only.")
        truth = {t.name: int(g) for t, g in zip(ref.targets, ref.probs.argmax(1))}
        rows, same, close = [], 0, 0
        for k, t in enumerate(pred.targets):
            g = truth.get(t.name)
            if g is None:
                continue
            m = int(pred.grades[k])
            same += m == g
            if g > 0:
                ok = m == g
                rows.append(f"<tr><td>{html.escape(t.label)}</td><td class=n>{g}</td>"
                            f"<td class='n {'same' if ok else 'off'}'>{m}</td>"
                            f"<td class=n>{float(pred.p_abnormal[k]):.0%}</td></tr>")
        found = sum(1 for k, t in enumerate(pred.targets) if truth.get(t.name, 0) > 0 and pred.flagged(k))
        extra = sum(1 for k, t in enumerate(pred.targets) if truth.get(t.name) == 0 and pred.flagged(k))
        side = html.escape(str(pred.study["knee_side"]))
        body.append(f"<h2>Knee {i} ({side.lower()})</h2><a href='knee{i}_model.html'>Model's read</a>"
                    f"<a href='knee{i}_readers.html'>OAI readers' read</a>"
                    f"<p>The readers graded {len(rows)} items abnormal. The model flagged {found} of them, and flagged "
                    f"{extra} that the readers graded normal. It gave the same grade on {same} of {len(truth)} items.</p>"
                    "<table><tr><th>Items the readers graded abnormal</th><th class=n>Readers</th><th class=n>Model</th>"
                    f"<th class=n>Model's probability of abnormal</th></tr>{''.join(rows)}</table>")
        log(f"  knee {i}: {sid}")
    f = out / "index.html"
    f.write_text("<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,"
                 f"initial-scale=1'><title>Knee MOAKS AI: example knees</title><style>{STYLE}</style><main>"
                 "<h1>Example knees from the test set</h1><p>The model was not trained on these knees. They were chosen "
                 "because the readers found the most abnormalities in them, not by how well the model did.</p>"
                 + "".join(body) + "</main></html>", encoding="utf-8")
    return f
