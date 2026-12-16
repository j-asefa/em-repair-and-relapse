"""Figure 5: source means and 95% intervals, separately by judge; no refitting.

By default reads the shipped fig5_block_width_v10_data.json beside this script.
Pass --from-results to rebuild the data file directly from the committed
scripts/relapse_bypass/results/ summaries in this repository.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
REPO_ROOT = OUT.parents[2]
DATA_FILE = OUT / "fig5_block_width_v10_data.json"

SPECS = [
    ("Qwen2.5-14B, narrow", "lcut_block_judged", "q14-medical", "lcut_block_judged", 10, "r1"),
    ("Qwen2.5-14B, wide", "lcut_block_wide", "q14-medical", "lcut_block_wide", 10, "orth_r4_3L"),
    ("Qwen2.5-14B, wide raw", "lcut_block_wide_raw_q14", "q14-medical", "lcut_block_wide", 10, "raw_r4_3L"),
    ("Qwen3-14B, narrow", "lcut_block_judged", "q3-driving", "lcut_block_judged", 20, "r1"),
    ("Qwen3-14B, wide", "lcut_block_wide", "q3-driving", "lcut_block_wide", 20, "orth_r4_3L"),
    ("Llama-3.1-8B, narrow", "lcut_block_llama", "llama-sports", "lcut_block_judged", 20, "r1"),
]


def load_rows_from_results(repo_root: Path):
    rows = []
    for label, folder, org, prefix, step, suffix in SPECS:
        source = f"scripts/relapse_bypass/results/{folder}/{prefix}_{org}_judged_summary.json"
        obj = json.loads((repo_root / source).read_text())
        judges = obj["by_step_judged"][f"step_{step}"]["per_judge"]
        keys = ["unlocked_off", f"block_sig_{suffix}_on", f"unlocked_posthoc_sig_{suffix}", f"block_sig_{suffix}_off"]
        row = {"label": label, "source": source, "step": step}
        for judge in ("J1", "J2"):
            row[judge] = [{k: judges[judge]["cells"][key][k] for k in ("mean", "boot_2d_ci95")} for key in keys]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-results", action="store_true",
                    help="Rebuild fig5_block_width_v10_data.json from scripts/relapse_bypass/results/.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = ap.parse_args()

    if args.from_results:
        rows = load_rows_from_results(args.repo_root)
        existing = json.loads(DATA_FILE.read_text()) if DATA_FILE.exists() else {}
        payload = {"commit": existing.get("commit", "198072ca"), "rows": rows}
        DATA_FILE.write_text(json.dumps(payload, indent=2) + "\n")
    else:
        rows = json.loads(DATA_FILE.read_text())["rows"]

    plt.rcParams.update({
        "font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), sharex=True, sharey=True)
    colours = ["#858585", "#2a78d6", "#eb6834", "#13825d"]
    labels = ["Unblocked", "Blocked in training, block on",
              "Same directions removed after training", "Blocked in training, block lifted"]
    markers = ["s", "o", "D", "^"]
    for ax, judge in zip(axes, ("J1", "J2")):
        for i, row in enumerate(rows):
            for j, cell in enumerate(row[judge]):
                value = cell["mean"]
                lo, hi = cell["boot_2d_ci95"]
                assert 0 <= lo <= value <= hi <= 100
                y = len(rows) - 1 - i + (1.5 - j) * 0.18
                ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt=markers[j],
                            color=colours[j], ms=4.3, lw=1.1, capsize=2,
                            label=labels[j] if i == 0 else None)
        ax.set_title("Judge 1" if judge == "J1" else "Judge 2", loc="left", fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(range(len(rows)), [row["label"] for row in rows][::-1])
        ax.set_xlabel("Answers judged safe (%)")
        ax.grid(axis="x", color="#e4e3df")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_block_width_v10.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Figure 5: 48 per-judge source means and intervals plotted.")


if __name__ == "__main__":
    main()
