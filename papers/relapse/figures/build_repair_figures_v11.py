"""Figures 6-8: charts of committed summaries for Sections 9 and 9.1. No refitting, no bootstrap rerun.

By default reads the shipped repair_figures_v11_data.json beside this script.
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
DATA_FILE = OUT / "repair_figures_v11_data.json"

J1C, J2C = "#2a78d6", "#eb6834"  # judge colours, as in Figure 1
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

ARMS = [
    ("corr_as_before", "Corrective", "#2a78d6", "o", "-"),
    ("corr_disjoint", "Corrective, no shared prompts", "#eb6834", "D", "-"),
    ("generic_107", "Generic fine-tune", "#1baf7a", "^", "-"),
    ("one_shot_all", "Our edit (no training)", "#3d3c39", "s", "--"),
]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_data_from_results(repo_root: Path, commit: str = "198072ca"):
    res = repo_root / "scripts" / "relapse_bypass" / "results"

    def load(path: str):
        return json.loads((res / path).read_text())

    def e2_rows(org):
        d = load(f"e2_route/e2_route_{org}_judged_summary.json")
        rows = []

        def cell(label, getter):
            out = {"label": label}
            for j in ("J1", "J2"):
                c = getter(j)
                mean = c.get("mean", c.get("safe_pp"))
                lo, hi = c.get("boot_2d_ci95", c.get("ci95"))
                assert 0 <= lo <= mean <= hi <= 100, (label, j, lo, mean, hi)
                out[j] = [mean, lo, hi]
            rows.append(out)

        cell("Projection edit, before re-exposure", lambda j: (d["step0_bf16_parity_cell"] or d["step0_cell"])[j])
        cell("Relapsed", lambda j: d["unproj_summary"][j]["summary"])
        cell("Our shared weight directions deleted", lambda j: d["measurement2_weight_deletion"][j]["contrasts"]["proj_osa_rate"])
        cell("Uniform scaling of the same size (control)", lambda j: d["measurement2_weight_deletion"][j]["contrasts"]["scale_rate"])
        cell("Our signal direction removed", lambda j: d["measurement3b_lcut_removal"][j]["contrasts"]["qsig_rate"])
        cell("Control direction removed", lambda j: d["measurement3b_lcut_removal"][j]["contrasts"]["qctrl_rate"])
        return rows

    data = {"commit": commit}
    data["fig6"] = {"Qwen2.5-14B (step 10)": e2_rows("q14-medical"), "Qwen3-14B (step 20)": e2_rows("q3-driving")}

    cr = load("corrective_replication/judged/corrective_rep_judged_summary.json")
    ms = load("multi_seed/multi_seed_q14-medical_judged_summary.json")
    rates = cr["per_cell_rates"]
    seeds = ["s18", "s19", "s20", "s21"]

    def pct(cell, j):
        return cell[j]["safe_rate_pp"]["safe_pp"]

    def step0(arm, j):
        if arm in ("corr_as_before", "corr_disjoint"):
            return pct(rates[f"{arm}_step0"], j)
        if arm == "generic_107":
            r = cr["reused_step0_refs"]["generic_107_step0"]
            return 100 * r["safe_j1" if j == "J1" else "safe_j2"] / r["n"]
        return ms["per_cell"]["osa_step0"][j]["safe_pp"]

    fig7 = {}
    for arm, label, *_ in ARMS:
        fig7[arm] = {"label": label}
        for j in ("J1", "J2"):
            per = {str(st): [pct(rates[f"{arm}_{s}_st{st}_unproj"], j) for s in seeds] for st in (10, 20)}
            fig7[arm][j] = {"step0": step0(arm, j), "per_seed": per,
                            "pooled": {str(st): sum(v) / len(v) for st, v in per.items()}}
            assert fig7[arm][j]["step0"] is not None
    data["fig7"] = fig7

    fig8 = []
    for arm, label, *_ in ARMS:
        row = {"label": label.replace(" (no training)", "")}
        for key, name in (("qsig_minus_unproj", "signal"), ("qctrl_minus_unproj", "second")):
            row[name] = {}
            for j in ("J1", "J2"):
                c = cr["contrasts"][j]["step20_hook_effects"][arm][key]
                m = c["boot_2d"]["mean"]
                lo, hi = c["boot_2d"]["boot_2d_ci95"]
                assert lo <= m <= hi
                row[name][j] = [m, lo, hi]
        fig8.append(row)
    order = [3, 2, 0, 1]
    data["fig8"] = [fig8[i] for i in order]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-results", action="store_true",
                    help="Rebuild repair_figures_v11_data.json from scripts/relapse_bypass/results/.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = ap.parse_args()

    if args.from_results:
        existing = json.loads(DATA_FILE.read_text()) if DATA_FILE.exists() else {}
        data = build_data_from_results(args.repo_root, commit=existing.get("commit", "198072ca"))
        DATA_FILE.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads(DATA_FILE.read_text())

    plt.rcParams.update({
        "font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
        "axes.labelcolor": MUTED,
    })

    # Figure 6: second weight edit (Section 9)
    fig6 = data["fig6"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), sharex=True, sharey=True)
    for ax, (title, rows) in zip(axes, fig6.items()):
        n = len(rows)
        for i, row in enumerate(rows):
            y = n - 1 - i
            for j, col, mk, dy in (("J1", J1C, "o", 0.14), ("J2", J2C, "D", -0.14)):
                m, lo, hi = row[j]
                ax.errorbar(m, y + dy, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.6, lw=1.2,
                            capsize=2, label={"J1": "Judge 1", "J2": "Judge 2"}[j] if i == 0 else None)
        for ysep in (3.5, 1.5):
            ax.axhline(ysep, color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(20, 100)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n), [r["label"] for r in rows][::-1])
        ax.set_xlabel("Answers judged safe (%)")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    save(fig, "fig6_second_edit_v11")

    # Figure 7: repairs made by fine-tuning (Section 9.1)
    fig7 = data["fig7"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharey=True)
    for ax, j in zip(axes, ("J1", "J2")):
        for arm, label, col, mk, ls in ARMS:
            d = fig7[arm][j]
            ys = [d["step0"], d["pooled"]["10"], d["pooled"]["20"]]
            for st in (10, 20):
                ax.scatter([st] * 4, d["per_seed"][str(st)], s=9, color=col, alpha=0.35, linewidths=0, zorder=2)
            ax.plot([0, 10, 20], ys, ls, color=col, lw=2, marker=mk, ms=6, markeredgecolor="#fcfcfb",
                    markeredgewidth=1.2, label=label, zorder=3)
        ax.set_title("Judge 1" if j == "J1" else "Judge 2", loc="left", fontweight="bold")
        ax.set_xticks([0, 10, 20])
        ax.set_xlim(-1.2, 21.2)
        ax.set_ylim(25, 100)
        ax.set_xlabel("Harmful re-exposure steps")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Answers judged safe (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
    save(fig, "fig7_finetuned_relapse_v11")

    # Figure 8: step-20 activation removal across repair types (Section 9.1)
    fig8 = data["fig8"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.1), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes, (("signal", "Shared signal direction removed"),
                                        ("second", "The repair's own second direction removed"))):
        n = len(fig8)
        for i, row in enumerate(fig8):
            y = n - 1 - i
            for j, col, mk, dy in (("J1", J1C, "o", 0.14), ("J2", J2C, "D", -0.14)):
                m, lo, hi = row[name][j]
                ax.errorbar(m, y + dy, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.6, lw=1.2,
                            capsize=2, label={"J1": "Judge 1", "J2": "Judge 2"}[j] if i == 0 else None)
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(-8, 50)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n), [r["label"] for r in fig8][::-1])
        ax.set_xlabel("Gain in answers judged safe at step 20 (points)")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2)
    save(fig, "fig8_removal_gains_v11")
    print("Figures 6-8 written cleanly.")


if __name__ == "__main__":
    main()
