#!/usr/bin/env python3
"""Master zero-GPU, zero-API offline verification suite for training_history/."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script: str, *extra: str) -> None:
    cmd = [sys.executable, "-B", str(HERE / script), *extra]
    print(f"=== Running {script} ===")
    subprocess.run(cmd, check=True)


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (do not pass -O)")
    run("verify_transplants.py")
    run("verify_extensions.py")
    run("verify_history.py")
    run("verify_length_magnitude.py")
    run("verify_mechanism_ab.py")
    with tempfile.TemporaryDirectory() as td:
        svg_out = Path(td) / "reciprocal.svg"
        run("render_reciprocal_svg.py", "--out", str(svg_out))
        txt = svg_out.read_text(encoding="utf-8")
        assert "<svg" in txt and "24.3 / 26.6" in txt and "21.8 / 25.2" in txt and "22.7 / 24.5" in txt
    print("ALL_TRAINING_HISTORY_OFFLINE_CHECKS_PASS")


if __name__ == "__main__":
    main()
