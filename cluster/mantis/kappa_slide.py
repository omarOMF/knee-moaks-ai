"""Agreement (kappa) between the model and the OAI readers on abnormal or normal, next to the exact grade,
as one 1920 x 1080 picture for the slides.

    python cluster/mantis/kappa_slide.py /path/to/runs/<run>/eval_test
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FEMUR = "?:femur|trochlea|Femur|Trochlea"
ROWS = [("Medial meniscal extrusion", "^Medial meniscus · .*extrusion"), ("Cartilage area, femur", f"^Cartilage area · .*({FEMUR})"),
        ("Lateral meniscus", "^Lateral meniscus · (?!.*extrusion)"), ("Medial meniscus", "^Medial meniscus · (?!.*extrusion)"),
        ("Effusion-synovitis", "^Effusion-synovitis$"), ("Hoffa-synovitis", "^Hoffa-synovitis$"),
        ("Bone marrow lesion size, femur", f"^BML size · .*({FEMUR})"), ("Osteophytes, femur", f"^Osteophyte · .*({FEMUR})")]


def yes_no_kappa(r):
    """Cohen's kappa of abnormal against normal, from how many knees each side called abnormal."""
    pos, n = r["n_abnormal"], r["n"]
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    tp, tn = r["sensitivity"] * pos, r["specificity"] * neg
    called = tp + neg - tn
    same, chance = (tp + tn) / n, (pos * called + neg * (n - called)) / n ** 2
    return (same - chance) / (1 - chance)


def draw(rows, out, note):
    plt.rcParams.update({"text.color": "#13202E", "xtick.color": "#5B6573"})
    fig, ax = plt.subplots(figsize=(19.2, 10.8), facecolor="#F7F5F0")
    fig.subplots_adjust(left=.27, right=.93, top=.76, bottom=.17)
    for i, (name, yes_no, exact) in enumerate(rows):
        right = yes_no >= exact
        ax.plot([exact, yes_no], [i, i], color="#C9BFA8", lw=5, zorder=1)
        ax.scatter(exact, i, s=330, facecolor="#F7F5F0", edgecolor="#7FA3C4", lw=4.5, zorder=2)
        ax.scatter(yes_no, i, s=400, color="#1F4E79", zorder=3)
        for v, c, r in ((yes_no, "#1F4E79", right), (exact, "#4F7597", not right)):
            ax.text(v + (.018 if r else -.018), i, f"{int(round(v, 3) * 100 + .5 + 1e-6) / 100:.2f}", ha="left" if r else "right", va="center", fontsize=20, weight="bold", color=c)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=21, color="#13202E")
    ax.set_xlim(0, 1), ax.set_ylim(len(rows) - .4, -.6), ax.set_facecolor("#F7F5F0")
    ax.set_xticks([0, .2, .4, .6, .8, 1]), ax.tick_params(length=0, labelsize=18), ax.grid(axis="x", color="#DDD8CC", lw=1.5), ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Kappa, where 0 is chance and 1 is full agreement", fontsize=18, color="#3A4554", labelpad=12)
    fig.text(.067, .905, "Agreement with the OAI readers", fontsize=36, weight="bold", family="serif")
    key = fig.add_axes([.067, .80, .8, .06]); key.set_xlim(0, 100), key.set_ylim(0, 1), key.axis("off")
    key.scatter(1, .5, s=400, color="#1F4E79"), key.text(2.6, .5, "Abnormal or normal", va="center", fontsize=20)
    key.scatter(27, .5, s=330, facecolor="#F7F5F0", edgecolor="#7FA3C4", lw=4.5), key.text(28.6, .5, "Exact grade", va="center", fontsize=20)
    fig.text(.067, .045, note, fontsize=17, color="#5B6573")
    fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())


def main():
    folder = sys.argv[1]
    per = pd.read_csv(folder + "/metrics_per_target.csv")
    per["yes_no"] = per.apply(yes_no_kappa, axis=1)
    rows = []
    for name, pattern in ROWS:
        d = per[per.label.str.contains(pattern, regex=True)]
        rows.append((name, d.yes_no.mean(), d.kappa_lw.mean()))
        print(f"{name:32s} abnormal or normal {rows[-1][1]:.3f}   exact grade {rows[-1][2]:.3f}   ({len(d)} items)")
    d = per[per.n_abnormal > 0]
    print(f"{'All items':32s} abnormal or normal {d.yes_no.mean():.3f}   exact grade {d.kappa_lw.mean():.3f}   ({len(d)} items)")
    draw(rows, folder + "/kappa_slide.png", f"{int(per.n.max()):,} test knee MRIs. Exact grade is linear-weighted kappa.")
    print("saved", folder + "/kappa_slide.png")


if __name__ == "__main__":
    main()
