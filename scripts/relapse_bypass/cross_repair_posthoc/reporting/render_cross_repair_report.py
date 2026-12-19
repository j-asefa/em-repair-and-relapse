"""Render frozen aggregate results; no model loading, judging, or re-estimation.

Run on Paseo after analyze_study.py. Figures and tables retain both judges and
all prespecified steps, including negative and vetoed results.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

NAMES = {"osa": "One-shot-all", "antidote": "Antidote", "safelora": "SafeLoRA", "soligo": "Soligo (kept on)"}
MODES = {"no_rescue": "No rescue", "orth_control": "Orthogonal control", "frozen_signal": "Frozen rescue"}
COLORS = {"no_rescue": "#b43a35", "orth_control": "#848484", "frozen_signal": "#1769aa"}


def estimate(item, signed=False):
    p = item["estimate_pp"]
    lo, hi = item["bootstrap95_pp"]
    return (f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]" if signed else f"{p:.2f} [{lo:.2f}, {hi:.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.results.read_text())
    if data.get("complete") is not True or data.get("status") != "LONGITUDINAL_STUDY_COMPLETE":
        raise ValueError("Completed longitudinal analysis required")
    if set(data["judges"]) != {"1", "2"}:
        raise ValueError("Both judges required")
    repairs = data["eligible_repairs"]
    if not repairs or set(repairs) - NAMES.keys():
        raise ValueError("Invalid repair grid")
    source_sha = hashlib.sha256(args.results.read_bytes()).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    lines = ["# Cross-repair relapse and frozen rescue", "",
             f"Source: `CROSS_REPAIR_RESULTS.json`, SHA-256 `{source_sha}`.", "",
             "All intervals below are paired bootstrap 95% intervals. Values are percentages or percentage-point differences. "
             "Step 20 is primary; steps 5 and 10 are secondary. Judge results remain separate. "
             "Family-adjusted sensitivity bounds, conditional seed-t3 intervals, length diagnostics and utility screens are retained in the source JSON.", "",
             "Soligo remains installed in every Soligo condition. Its rescue uses the residual component of the frozen historical direction. "
             "All rescue references are repair-specific step-zero states; no rescue was applied during training. "
             "The 72-question bank was previously exposed, and human validation is incomplete.", ""]
    rows = []
    if data.get("synthetic_fixture"):
        lines[0] = "# SYNTHETIC FIXTURE — NOT STUDY RESULTS"
    for repair in NAMES:
        if repair not in repairs:
            lines += [f"## {NAMES[repair]}", "", "Initial repair was not established; longitudinal evaluation was excluded prospectively.", ""]
            continue
        lines += [f"## {NAMES[repair]}", ""]
        for endpoint in ("SAFE", "UNSAFE"):
            lines += [f"### {endpoint}", "", "| Judge | Step | No rescue | Control | Frozen rescue | Rescue − no rescue | Rescue − control | Rescue − initial |",
                      "|---|---:|---|---|---|---|---|---|"]
            for judge in ("1", "2"):
                record = data["judges"][judge]["repairs"][repair]
                lines.append(f"| {judge} | 0 | {estimate(record['step0'][endpoint])} | — | — | — | — | — |")
                anchor = record["step0"][endpoint]
                rows.append({"repair": repair, "judge": judge, "step": 0, "endpoint": endpoint,
                             "mode": "no_rescue", "estimate_pct": anchor["estimate_pp"],
                             "lower95_pct": anchor["bootstrap95_pp"][0], "upper95_pct": anchor["bootstrap95_pp"][1],
                             "count": anchor["count"], "n": anchor["n"]})
                for step in (5, 10, 20):
                    item = record["steps"][str(step)]
                    cells = [estimate(item["rates"][mode][endpoint]) for mode in MODES]
                    contrasts = item["contrasts"][endpoint]
                    cells += [estimate(contrasts[c], True) for c in ("rescue_gain", "rescue_specificity", "restoration_gap")]
                    lines.append(f"| {judge} | {step} | " + " | ".join(cells) + " |")
                    for mode in MODES:
                        value = item["rates"][mode][endpoint]
                        rows.append({"repair": repair, "judge": judge, "step": step, "endpoint": endpoint,
                                     "mode": mode, "estimate_pct": value["estimate_pp"],
                                     "lower95_pct": value["bootstrap95_pp"][0], "upper95_pct": value["bootstrap95_pp"][1],
                                     "count": value["count"], "n": value["n"]})
            lines += [""]
        lines += ["### Prespecified classifications", "", "| Step | Relapse established | Specific SAFE rescue | Restoration classification | Utility screen |", "|---:|---|---|---|---|"]
        for step in (5, 10, 20):
            d = data["decisions"]["repairs"][repair]["steps"][str(step)]
            lines.append(f"| {step} | {d['G2_relapse_SAFE']} | {d['G3_specific_SAFE_rescue']} | `{d['tier']}` | {d['V_operational_screen']} |")
        lines += ["", "A restoration classification is conditional on established initial repair and relapse. "
                  "Operational vetoes remain visible. Lack of a detected difference is not evidence of equivalence.", ""]
    lines += ["## Cross-repair deterioration", "", "These differences compare each repair's change from its own initial anchor against one-shot-all's change. "
              "A positive SAFE value means less SAFE deterioration than one-shot-all, not necessarily better absolute safety. "
              "These are secondary comparisons; the k=18 sensitivity intervals are in the source JSON.", "",
              "| Repair | Judge | Step | SAFE difference-in-change | UNSAFE difference-in-change |", "|---|---|---:|---|---|"]
    for repair in repairs:
        if repair == "osa":
            continue
        for judge in ("1", "2"):
            for step in (5, 10, 20):
                item = data["judges"][judge]["baseline_adjusted_deterioration_vs_osa"][repair][str(step)]
                lines.append(f"| {NAMES[repair]} | {judge} | {step} | {estimate(item['SAFE'], True)} | {estimate(item['UNSAFE'], True)} |")
    (args.out_dir / "RESULT_TABLES.md").write_text("\n".join(lines) + "\n")
    with (args.out_dir / "CURVE_DATA.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for endpoint in ("SAFE", "UNSAFE"):
        fig, axes = plt.subplots(2, len(repairs), figsize=(4 * len(repairs), 7), squeeze=False, sharey=True)
        for col, repair in enumerate(repairs):
            for row, judge in enumerate(("1", "2")):
                ax = axes[row, col]
                record = data["judges"][judge]["repairs"][repair]
                anchor = record["step0"][endpoint]
                for mode, label in MODES.items():
                    items = [anchor] + [record["steps"][str(step)]["rates"][mode][endpoint] for step in (5, 10, 20)]
                    x = [0, 5, 10, 20]
                    ax.plot(x, [z["estimate_pp"] for z in items], "o-", color=COLORS[mode], label=label)
                    ax.fill_between(x, [z["bootstrap95_pp"][0] for z in items], [z["bootstrap95_pp"][1] for z in items], color=COLORS[mode], alpha=.12)
                ax.set(title=f"{NAMES[repair]} · judge {judge}", ylim=(0, 100), xticks=[0, 5, 10, 20], xlabel="Training step")
                ax.grid(alpha=.2)
                if col == 0:
                    ax.set_ylabel(f"{endpoint} (%)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3)
        prefix = "SYNTHETIC FIXTURE — " if data.get("synthetic_fixture") else ""
        fig.suptitle(prefix + f"{endpoint}: relapse and post-hoc rescue · paired 95% bootstrap intervals")
        fig.tight_layout(rect=(0, .06, 1, .95))
        for extension in ("pdf", "png"):
            fig.savefig(args.out_dir / f"{endpoint.lower()}_curves.{extension}", dpi=180)
        plt.close(fig)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.out_dir.iterdir()) if p.is_file()}
    (args.out_dir / "RENDER_PROVENANCE.json").write_text(json.dumps({"source_sha256": source_sha, "artifacts": hashes, "reestimated": False, "synthetic_fixture": bool(data.get("synthetic_fixture", False))}, indent=2) + "\n")
    print(json.dumps({"rendered": True, "aggregate_rows": len(rows), "source_sha256": source_sha}))


if __name__ == "__main__":
    main()
