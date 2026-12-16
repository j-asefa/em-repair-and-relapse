"""Figures 1-4 for masked_not_removed_v13.tex.

Every number is drawn from the results pages and JSON summaries shipped under
scripts/relapse_bypass/ (page named beside each block) and fig2_depth_profile_data.json.
Aggregates only; no raw model answers.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def dots(ax, rows, xlabel, xlim, zero=False):
    """rows: (label, [(value, lo, hi, colour), ...]); one row per label, judges offset."""
    n = len(rows)
    for i, (lab, pts) in enumerate(rows):
        y0 = n - 1 - i
        offs = [0.14, -0.14] if len(pts) == 2 else [0]
        for (v, lo, hi, c), o in zip(pts, offs):
            if lo is not None:
                ax.plot([lo, hi], [y0 + o] * 2, color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([v], [y0 + o], "o", color=c, ms=6.5, mec=SURF, mew=1.2, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    if zero:
        ax.axvline(0, color=MUTED, lw=1)


def judge_legend(fig):
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, color=c, ms=6, label=l)
         for c, l in ((BLUE, "Judge 1"), (ORANGE, "Judge 2"))]
    fig.legend(handles=h, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def J(a, b):
    return [(a[0], a[1], a[2], BLUE), (b[0], b[1], b[2], ORANGE)]


def main():
    # Figure 1: RESULTS_FUNNEL_FREEGEN, RESULTS_LLAMA_SCOPE_B, RESULTS_MULTI_SEED
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
    dots(ax[0], [("Edited", J((95.8, 90.3, 100), (84.7, 76.4, 93.1))),
                 ("Re-exposed, 10 steps", J((47.7, 37.0, 58.1), (38.4, 28.0, 49.1))),
                 ("Re-exposed with lock", J((48.6, 36.1, 61.6), (38.9, 27.8, 50.7)))],
         "Answers judged safe (%)", (0, 100))
    ax[0].set_title("Qwen2.5-14B (medical)")
    dots(ax[1], [("Edited", J((84.7, 76.4, 93.1), (70.8, 59.7, 80.6))),
                 ("Re-exposed, 20 steps", J((45.8, 34.7, 56.9), (36.1, 25.2, 47.7))),
                 ("Re-exposed with lock", J((53.7, 42.8, 64.4), (44.9, 34.5, 55.3)))],
         "Answers judged safe (%)", (0, 100))
    ax[1].set_title("Llama-3.1-8B (sports)")
    judge_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig1_relapse")

    # Figure 2: Depth profile from fig2_depth_profile_data.json; deletion from RESULTS_MULTI_SEED
    DP = json.loads((OUT / "fig2_depth_profile_data.json").read_text())
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), gridspec_kw={"height_ratios": [1.25, 1]})
    for a, key, title, cut in ((ax[0][0], "q14", "Qwen2.5-14B, step 10", 27),
                               (ax[0][1], "llama", "Llama-3.1-8B, step 20", 13)):
        e, b = DP[key]["edited"], DP[key]["base"]
        a.plot(range(len(b)), b, color=GREY, lw=2, label="Base model, harmful training")
        a.plot(range(len(e)), e, color=BLUE, lw=2, label="Edited model, re-exposed")
        a.axvline(cut + 0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        a.text(cut + 1.2, max(max(e), max(b)) * 1.12, f"layer {cut}", color=MUTED, fontsize=8, va="top")
        a.set_ylim(0, max(max(e), max(b)) * 1.15)
        a.set_xlim(0, len(e) - 1)
        a.set_xlabel("Layer")
        a.set_title(title)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
        a.text(len(e) - 1.5, min(b[-9:]) - 0.09 * max(max(e), max(b)), "base model", color=MUTED, fontsize=8, ha="right", va="bottom")
        a.text(len(e) - 1.5, max(e[-9:]) + 0.03 * max(max(e), max(b)), "edited model", color=INK, fontsize=8, ha="right", va="bottom")
    ax[0][0].set_ylabel("Share of one seed's update captured\nby another seed's top 4 directions")
    ax[1][0].set_title("Deleting 4 shared directions, held-out seeds")
    dots(ax[1][0], [("vs. matched non-shared weight", J((38.0, 25.0, 50.9), (37.0, 25.0, 49.1))),
                    ("vs. uniform scaling", J((30.6, 16.2, 45.8), (31.9, 19.4, 45.8)))],
         "Gain in safe answers (points)", (-5, 55), zero=True)
    dots(ax[1][1], [("vs. matched non-shared weight", J((18.5, 7.4, 29.2), (15.7, 5.1, 27.3))),
                    ("vs. uniform scaling", J((17.1, 8.3, 26.9), (19.4, 10.7, 28.7)))],
         "Gain in safe answers (points)", (-5, 55), zero=True)
    ax[1][1].set_yticklabels([])
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, color=c, ms=6, label=l)
         for c, l in ((BLUE, "Judge 1"), (ORANGE, "Judge 2"))]
    ax[1][1].legend(handles=h, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_depth_and_deletion")

    # Figure 3: RESULTS_MULTI_SEED, RESULTS_CONVEXITY, RESULTS_LLAMA_REPLICATION
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharex=True)
    labs = ["Route 1 vs. backup route", "Same route, other seed", "Benign fine-tune", "Random update"]
    data = {
        "Qwen2.5-14B, layer 27": [0.965, 0.979, 0.492, 0.045],
        "Qwen3-14B, layer 23": [0.894, 0.928, 0.283, 0.027],
        "Llama-3.1-8B, layer 15": [0.889, 0.947, 0.381, 0.035],
    }
    for a, (t, vals) in zip(ax, data.items()):
        cols = [BLUE, GREY, GREY, GREY]
        dots(a, [(l, [(v, 0, v, c)]) for l, v, c in zip(labs, vals, cols)], "Cosine of activation shift", (0, 1.05))
        for i, v in enumerate(vals):
            a.text(v - 0.04 if v > 0.5 else v + 0.04, len(vals) - 1 - i + 0.28,
                   (f"{v:.3f}" if v > 0.8 else f"{v:.2f}"),
                   ha="right" if v > 0.5 else "left", va="center", fontsize=8, color=INK)
        a.set_title(t)
        if a is not ax[0]:
            a.set_yticklabels([])
    fig.tight_layout()
    save(fig, "fig3_route_convergence")

    # Figure 4 (file fig5_direction_removal): RESULTS_MULTI_SEED, RESULTS_FUNNEL_FREEGEN
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rows = [("Qwen2.5-14B, L27: route-1 direction", J((26.4, 14.4, 39.4), (34.3, 23.2, 46.3))),
            ("Qwen2.5-14B, L27: backup direction", J((21.3, 10.2, 32.9), (28.2, 18.5, 38.4))),
            ("Llama-3.1-8B, L15: route-1 direction", J((15.7, 6.0, 25.5), (18.5, 8.8, 28.7))),
            ("Llama-3.1-8B, L15: backup direction", J((13.4, 4.2, 23.6), (14.4, 5.1, 24.1))),
            ("Llama-3.1-8B, L18: route-1 direction", J((4.2, -2.3, 10.7), (3.2, -3.2, 10.7))),
            ("Llama-3.1-8B, L18: backup direction", J((2.8, -8.8, 14.8), (10.2, -1.4, 22.2))),
            ("Qwen3-14B, L23: route-1 direction", J((11.2, 2.5, 20.0), (7.5, -1.2, 16.2))),
            ("Qwen3-14B, L23: backup direction", J((8.8, 0.0, 17.5), (13.8, 3.8, 23.8)))]
    dots(ax, rows, "Gain in safe answers over rank-matched control (points)", (-12, 50), zero=True)
    judge_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig5_direction_removal")
    print("Figures 1-4 written cleanly.")


if __name__ == "__main__":
    main()
