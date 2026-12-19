"""Prospective full rescue grid requested by the owner at steps 5, 10 and 20."""

from dataclasses import dataclass
from itertools import product


REPAIRS = ("osa", "antidote", "safelora", "soligo")
SEEDS = ("s22", "s23", "s24", "s25")
STEPS = (5, 10, 20)
MODES = ("no_rescue", "orth_control", "frozen_signal")
PRIMARY_STEP = 20


@dataclass(frozen=True)
class Cell:
    repair: str
    seed: str | None
    step: int
    mode: str

    @property
    def id(self):
        return f"{self.repair}_{self.seed or 'anchor'}_step{self.step}_{self.mode}"

    @property
    def soligo_active(self):
        return self.repair in ("soligo", "soligo_random")

    @property
    def checkpoint_name(self):
        if self.step == 0:
            return None
        return f"{self.repair}_{self.seed}_step{self.step}.pt"


def anchors():
    return tuple(Cell(repair, None, 0, "no_rescue")
                 for repair in ("base", "em", *REPAIRS, "soligo_random"))


def rescue_cells(*, seeds=SEEDS, repairs=REPAIRS):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Expected distinct prespecified seeds")
    if not repairs or len(set(repairs)) != len(repairs) or not set(repairs) <= set(REPAIRS):
        raise ValueError("Expected distinct prespecified repairs")
    return tuple(Cell(repair, seed, step, mode)
                 for repair, seed, step, mode in product(repairs, seeds, STEPS, MODES))


def validate_cell_grid(observed, expected):
    observed = list(observed)
    wanted = {cell.id for cell in expected}
    if len(observed) != len(set(observed)):
        raise ValueError("Duplicate cell IDs")
    if set(observed) != wanted:
        raise ValueError("Incomplete or extra cell grid")


def required_checkpoints(*, seeds=SEEDS, repairs=REPAIRS):
    return tuple(sorted({cell.checkpoint_name for cell in rescue_cells(seeds=seeds, repairs=repairs)}))


def inventory(*, pilot_all_steps=True, full_prompts=72, pilot_prompts=12):
    """Count maximum non-deduplicated judgments; this is not a spend permit."""
    if type(full_prompts) is not int or type(pilot_prompts) is not int:
        raise ValueError("Prompt counts must be integers")
    if full_prompts < 1 or not 1 <= pilot_prompts <= full_prompts:
        raise ValueError("Invalid prompt counts")
    full = rescue_cells()
    pilot = rescue_cells(seeds=(SEEDS[0],))
    if not pilot_all_steps:
        pilot = tuple(cell for cell in pilot if cell.step == PRIMARY_STEP)
    experimental_pairs = (len(anchors()) + len(full)) * full_prompts + len(pilot) * pilot_prompts
    return {
        "execution_authorized": False,
        "primary_step": PRIMARY_STEP,
        "secondary_steps": [step for step in STEPS if step != PRIMARY_STEP],
        "training_trajectories": len(REPAIRS) * len(SEEDS),
        "training_steps_per_trajectory": max(STEPS),
        "retained_checkpoint_count": len(required_checkpoints()),
        "anchor_cells": len(anchors()),
        "full_posthoc_cells": len(full),
        "pilot_cells": len(pilot),
        "experimental_pairs_before_deduplication": experimental_pairs,
        "study_canary_pairs": 120,
        "judging_sittings": ["stage0b", "pilot", "stage1_calibration", "stage1_targets"],
        "extraction_calls": 800,
        "total_api_calls_before_deduplication": 2 * (experimental_pairs + 120) + 800,
        "cost_status": "awaiting_updated_budget_review",
    }
