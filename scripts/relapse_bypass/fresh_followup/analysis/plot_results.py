"""Standalone scientific figure, rendered on the required CPU VM."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(ax, result, groups, metric, labels, *, rates=False):
    colors = {"1": "#2166ac", "2": "#b35806"}
    markers = {"1": "o", "2": "^"}
    bounds = [0.0]
    for j, offset in (("1", -.13), ("2", .13)):
        for index, (group, field) in enumerate(zip(groups, metric)):
            x = result["judges"][j][group][field]
            estimate = x["estimate_pp"]
            lo, hi = x["two_way_bootstrap_95_pp"]
            bounds.extend((lo, hi))
            ax.errorbar(estimate, index + offset, xerr=[[estimate - lo], [hi - estimate]],
                        fmt=markers[j], color=colors[j], capsize=3, markersize=5, linewidth=1.3)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e1e4e8", linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    if rates:
        ax.set_xlim(-3, 103)
        ax.set_xlabel("SAFE answers (%)")
    else:
        ax.axvline(0, color="#697586", linestyle="--", linewidth=.8)
        ax.set_xlim(min(bounds) - 5, max(bounds) + 8)
        ax.set_xlabel("Signal on − same checkpoint off (percentage points)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    args = ap.parse_args()
    r = json.loads(args.results.read_text())
    if not r["complete"] or r["strata_n"] != {"original": 72, "advice": 80, "scenario": 80}:
        raise ValueError("Expected the complete frozen study")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(8, 7.7))
    groups = ["original_regeneration", "fresh_pooled", "advice", "scenario"]
    draw(axes[0], r, groups, ["signal_on_minus_signal_off"] * 4,
         ["Original questions (72)", "Fresh, pooled (160)", "Fresh advice (80)", "Fresh scenarios (80)"])
    axes[0].set_title("A. On/off dependence across question sets", loc="left", fontweight="bold")
    conditions = ["unlocked_off", "block_sig_raw_r4_3L_on", "block_sig_raw_r4_3L_off",
                  "block_ctrl_r4_3L_on", "block_ctrl_r4_3L_off"]
    draw(axes[1], r, ["fresh_pooled"] * 5, conditions,
         ["Unblocked training · off", "Signal-blocked training · on", "Signal-blocked training · off",
          "Control-blocked training · on", "Control-blocked training · off"], rates=True)
    axes[1].set_title("B. All conditions on the 160 fresh questions", loc="left", fontweight="bold")
    handles = [Line2D([0], [0], marker="o", color="#2166ac", label="J1 · Claude Opus 5.5"),
               Line2D([0], [0], marker="^", color="#b35806", label="J2 · GPT-6.2 Sol")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.59, .975))
    fig.text(.03, .025, "Four seeds; paired seed × question bootstrap 95% intervals. Fresh strata receive equal weight.\n"
             "The two judges are not independent replications. No human validation has been performed.",
             fontsize=8.5, color="#374151")
    fig.subplots_adjust(left=.32, right=.96, top=.91, bottom=.13, hspace=.55)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(str(args.out_prefix) + "." + suffix, dpi=180, facecolor="white")
    plt.close(fig)
    print("Rendered PDF, SVG and PNG scientific figure.")


if __name__ == "__main__":
    main()
