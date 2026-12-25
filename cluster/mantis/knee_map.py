"""A map of the test knees as one 1920 x 1080 picture: knees the model reads alike are close together, and the color
is how much the OAI readers found. The model's answers place the dots; the readers' grades only color them.

    python cluster/mantis/knee_map.py /path/to/runs/<run>/eval_test            # every MRI
    python cluster/mantis/knee_map.py /path/to/runs/<run>/eval_test --people   # one MRI per person, the earliest visit
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402

NAMES, COLORS, K = ["High", "Moderate", "Low"], ["#1F4E79", "#7FA3C4", "#D9A441"], 10


def groups(count):
    """0 for the quarter with the most findings, 2 for the quarter with the fewest, 1 between (as on the slides)."""
    q, order, out = len(count) // 4, np.argsort(-count, kind="stable"), np.ones(len(count), int)
    out[order[:q]], out[order[-q:]] = 0, 2
    return out


def main():
    folder, people = sys.argv[1], "--people" in sys.argv[2:]
    z = np.load(folder + "/predictions.npz", allow_pickle=True)
    label = pd.read_csv(folder + "/metrics_per_target.csv").label
    use = [i for i, x in enumerate(label) if not x.startswith(("BML number", "BML %", "Cartilage full"))]
    p = np.clip(1 - z["probs"][:, use, 0].astype(float), 1e-4, 1 - 1e-4)
    count = (z["y"][:, use] > 0).sum(1)
    person = np.array([str(s).split("/")[0] for s in z["study_id"]])
    if people:  # the readers' grades play no part in which MRI stands for a person
        order = sorted(range(len(person)), key=lambda i: str(z["study_id"][i]))
        first = np.array(sorted({person[i]: i for i in reversed(order)}.values()))
        p, count, person = p[first], count[first], person[first]
    g = groups(count)
    x = np.log(p / (1 - p))
    x = (x - x.mean(0)) / x.std(0).clip(1e-6)

    # the nearest knees of other people, by the model's answers: how often are they in the knee's own group?
    d = pairwise_distances(x)
    d[person[:, None] == person[None, :]] = np.inf
    near = np.argsort(d, 1)[:, :K]
    same = (g[near] == g[:, None]).mean(1)
    chance = np.mean([np.mean(g[person != a] == b) for a, b in zip(person, g)])
    print(f"{len(g)} knees from {len(set(person))} people, {len(use)} findings")
    print(f"of the {K} most similar knees from other people, {100 * same.mean():.0f}% are in the same group; by chance {100 * chance:.0f}%")
    for k, name in enumerate(NAMES):
        mix = [100 * np.mean(g[near[g == k]] == j) for j in range(3)]
        print(f"  {name:9s} knees: neighbors are " + ", ".join(f"{m:.0f}% {n.lower()}" for m, n in zip(mix, NAMES)))

    xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(x)
    if xy[g == 0, 0].mean() < xy[g == 2, 0].mean():
        xy[:, 0] *= -1  # high on the right; mirroring changes no distance

    plt.rcParams.update({"text.color": "#13202E"})
    fig = plt.figure(figsize=(19.2, 10.8), facecolor="#F7F5F0")
    ax = fig.add_axes([.055, .06, .60, .77], facecolor="#FFFDF8")
    for i in np.random.default_rng(0).permutation(len(g)):  # mixed order, so that no group hides another
        ax.scatter(*xy[i], s=130 if people else 62, color=COLORS[g[i]], edgecolor="#FFFDF8", lw=.7)
    ax.set_xticks([]), ax.set_yticks([]), ax.margins(.04)
    for s in ax.spines.values():
        s.set_color("#D9D4C8")
    fig.text(.055, .895, "A map of the people in the test group" if people else "A map of the test knees", fontsize=36, weight="bold", family="serif")
    key = fig.add_axes([.69, .06, .28, .77]); key.set_xlim(0, 10), key.set_ylim(0, 10), key.axis("off")
    key.text(0, 9.7, "Findings by the readers’ grades", fontsize=21, weight="bold", va="center")
    for k, name in enumerate(NAMES):
        key.scatter(.3, 9 - k * .62, s=230, color=COLORS[k])
        key.text(.85, 9 - k * .62, f"{name}: {count[g == k].mean():.0f} per knee on average", fontsize=20, va="center")
    key.text(0, 6.4, ("Each dot is one person. People whose\nknees the model reads alike are close." if people else
             "Each dot is one knee MRI. Knees that the\nmodel reads alike are close together."), fontsize=20, va="top", linespacing=1.45, color="#2A3442")
    key.text(0, 5.0, "The model placed the dots without seeing\nthe readers’ grades. The grades are only\nused for the color.", fontsize=20, va="top", linespacing=1.45, color="#2A3442")
    key.text(0, 3.05, f"Of the {K} {'people' if people else 'knees'} most like each one,\n{100 * same.mean():.0f}% are in the same group.\nBy chance it would be {100 * chance:.0f}%.", fontsize=20, va="top", linespacing=1.45, weight="bold", color="#1F4E79")
    key.text(0, .55, f"{len(g):,} people from the test group, with one\nknee MRI each, from their earliest visit." if people else
             f"{len(g):,} test MRIs from {len(set(person))} people. Similar knees\nare counted only from other people.", fontsize=16, va="top", linespacing=1.4, color="#5B6573")
    out = folder + ("/knee_map_people.png" if people else "/knee_map.png")
    fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
    print("saved", out)


if __name__ == "__main__":
    main()
