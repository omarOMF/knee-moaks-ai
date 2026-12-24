"""ROC curves of every group of findings as one 1920 x 1080 picture for the slides.

    python cluster/mantis/roc_slide.py /path/to/runs/<run>/eval_test
"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
E = sys.argv[1]; z = np.load(E + "/predictions.npz", allow_pickle=True); per = pd.read_csv(E + "/metrics_per_target.csv")
Y, P = z["y"], z["probs"]; g = np.linspace(0, 1, 201)
names = [("Cartilage", "Cartilage"), ("Meniscal extrusion", "Meniscal extrusion"), ("BML", "Bone marrow lesions"), ("Meniscus", "Meniscus tears and signal"),
         ("Synovitis", "Effusion and Hoffa-synovitis"), ("Ligaments and tendon", "Ligaments and tendon"), ("Osteophyte", "Osteophytes"), ("Periarticular", "Cysts and bursitis")]
plt.rcParams.update({"font.size": 13, "axes.edgecolor": "#9AA6B2", "text.color": "#13202E", "axes.labelcolor": "#3A4554", "xtick.color": "#3A4554", "ytick.color": "#3A4554"})
fig, ax = plt.subplots(2, 4, figsize=(19.2, 10.8), facecolor="#F7F5F0", sharex=True, sharey=True)
fig.subplots_adjust(left=.085, right=.965, top=.80, bottom=.125, wspace=.12, hspace=.27)
for a, (cat, name) in zip(ax.flat, names):
    curves, aucs = [], []
    for i, r in per[per.category == cat].iterrows():
        y = Y[:, i]; k = y >= 0; t = y[k] > 0
        if t.all() or not t.any(): continue
        f, s, _ = roc_curve(t, 1 - P[k, i, 0]); v = np.interp(g, f, s); v[0] = 0
        curves.append(v); aucs.append(r["auc"]); a.plot(g, v, color="#7FA3C4", lw=1, alpha=.55)
    a.plot([0, 1], [0, 1], color="#9AA6B2", lw=1.5, ls="--"); a.plot(g, np.mean(curves, 0), color="#1F4E79", lw=4)
    a.set_title(name, fontsize=17, loc="left", pad=9); a.set_facecolor("#FFFDF8"); a.set_xlim(0, 1); a.set_ylim(0, 1.01)
    a.text(.95, .07, f"AUC {np.floor(round(np.mean(aucs), 3) * 100 + .5 + 1e-6) / 100:.2f}", ha="right", fontsize=21, weight="bold", color="#1F4E79")
    a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1]); a.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Normal findings wrongly called abnormal (1 − specificity)", fontsize=17, y=.055); fig.supylabel("Abnormal findings caught (sensitivity)", fontsize=17, x=.035)
fig.text(.067, .915, "ROC curves", fontsize=36, weight="bold", family="serif")
fig.text(.067, .872, "Thick line: average of the group. Thin lines: each item. Dashed line: guessing. Tested on 1,232 knee MRIs.", fontsize=17, color="#3A4554")
fig.savefig(E + "/roc_slide.png", dpi=100, facecolor=fig.get_facecolor()); print("saved", E + "/roc_slide.png")
