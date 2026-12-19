"""Prespecified relapse and rescue estimates for all three observation steps."""

from dataclasses import dataclass
from study_contract import Cell, REPAIRS, SEEDS, STEPS, PRIMARY_STEP


@dataclass(frozen=True)
class Contrast:
    name: str
    repair: str
    step: int
    terms: tuple
    role: str


def contrasts_for(repair, step, seed):
    if repair not in REPAIRS or step not in STEPS or seed not in SEEDS:
        raise ValueError("Unplanned repair, step or seed")
    ids = {mode: Cell(repair, seed, step, mode).id
           for mode in ("no_rescue", "orth_control", "frozen_signal")}
    anchor = Cell(repair, None, 0, "no_rescue").id
    role = "primary" if step == PRIMARY_STEP else "secondary"
    return (
        Contrast("relapse", repair, step, ((ids["no_rescue"], 1), (anchor, -1)), role),
        Contrast("rescue_gain", repair, step, ((ids["frozen_signal"], 1), (ids["no_rescue"], -1)), role),
        Contrast("rescue_specificity", repair, step, ((ids["frozen_signal"], 1), (ids["orth_control"], -1)), role),
        Contrast("restoration_gap", repair, step, ((ids["frozen_signal"], 1), (anchor, -1)), role),
    )
