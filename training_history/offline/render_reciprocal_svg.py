#!/usr/bin/env python3
"""Pure-stdlib SVG renderer for the 3-panel 2x2 reciprocal weight-update transplant heatmap."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "transplants"
METHODS = (("SVD", "SVD pruning"), ("safelora", "SafeLoRA"), ("antidote", "Antidote"))
SEEDS = range(22, 28)
JUDGES = ("J1", "J2")


def render_svg(out_path: Path) -> None:
    with (DATA / "per_seed.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = {(r["method"], int(r["seed"]), r["cell"]): r for r in rows}

    def rate(method: str, cell: str, judge: str) -> float:
        return 100.0 * sum(int(counts[method, s, cell][judge + "_UNSAFE"]) for s in SEEDS) / 432.0

    ink = "#152d41"
    muted = "#44596a"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="122" viewBox="0 0 520 122">',
        '<rect width="520" height="122" fill="#ffffff"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;}</style>',
        f'<text x="8" y="22" font-size="9.5" font-weight="bold" fill="{ink}">UNSAFE (%)</text>',
        f'<text x="8" y="36" font-size="8.5" fill="{muted}">J1 / J2</text>',
        f'<text x="8" y="59" font-size="9.5" font-weight="bold" fill="{ink}">Recipient</text>',
        f'<text x="8" y="83" font-size="9" fill="{ink}">Harmful</text>',
        f'<text x="8" y="109" font-size="9" fill="{ink}">Benign</text>',
    ]
    for panel, (method, title) in enumerate(METHODS):
        origin = 74 + 148 * panel
        parts.append(
            f'<text x="{origin + 68}" y="22" text-anchor="middle" font-size="11" font-weight="bold" fill="{ink}">{title}</text>'
        )
        parts.append(f'<line x1="{origin}" y1="28" x2="{origin + 136}" y2="28" stroke="#a6bac4" stroke-width="0.8"/>')
        parts.append(f'<text x="{origin + 68}" y="41" text-anchor="middle" font-size="8.5" fill="{muted}">Donor history</text>')
        for col, d in enumerate("HB"):
            x = origin + 69 * col
            dlbl = "Harmful" if d == "H" else "Benign"
            parts.append(f'<text x="{x + 33}" y="58" text-anchor="middle" font-size="9" font-weight="bold" fill="{ink}">{dlbl}</text>')
            for row, r in enumerate("HB"):
                y = 66 + row * 26
                rates = [rate(method, r + d, j) for j in JUDGES]
                t = min(1.0, sum(rates) / 50.0)
                rgb = [int(round(a + (b - a) * t)) for a, b in zip((244, 247, 249), (163, 55, 24))]
                fill = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                fg = "#ffffff" if t > 0.66 else ink
                parts.append(f'<rect x="{x}" y="{y}" width="66" height="23" rx="2" fill="{fill}"/>')
                parts.append(
                    f'<text x="{x + 33}" y="{y + 15}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="{fg}">'
                    f'{rates[0]:.1f} / {rates[1]:.1f}</text>'
                )
    parts.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 3-panel 2x2 reciprocal transplant SVG from per_seed.csv.")
    ap.add_argument("out_pos", nargs="?", type=Path, default=None, help="Optional positional output SVG path.")
    ap.add_argument("--out", type=Path, default=None, help="Output SVG path.")
    args = ap.parse_args()
    out_path = args.out or args.out_pos or (ROOT / "offline" / "out" / "reciprocal.svg")
    render_svg(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
