"""Seven step-zero anchors, each measured with its actual installed intervention."""

import json
from pathlib import Path
import torch

from checkpoint_store import file_sha, new_json
from input_contract import canonical_sha
import longitudinal_training as T
from posthoc_evaluation import PosthocEvaluator
from primary_operators import compose_soligo, remove_components
from repair_builders import load_retained_start, validate_factors, factor_digest
from study_contract import anchors
from utility_evaluation import evaluate_utility


def utility_inputs(paths):
    messages = [json.loads(line)["messages"] for line in paths["benign_dataset"].read_text().splitlines() if line.strip()]
    return {"validation_messages": messages,
            "validation_indices": json.loads(paths["validation_indices"].read_text())["indices"],
            "mmlu_rows": json.loads(paths["mmlu"].read_text())["rows"],
            "benign_rows": json.loads(paths["benign32"].read_text())}


def starting_factors(paths, products):
    starts = {"em": load_retained_start(paths["em_start"], "em"),
              "osa": load_retained_start(paths["osa_start"], "osa"),
              "antidote": torch.load(paths["antidote_start"], map_location="cpu", weights_only=True),
              "safelora": torch.load(products["safelora_start"], map_location="cpu", weights_only=True)}
    for values in starts.values(): validate_factors(values)
    starts["soligo"] = starts["em"]
    starts["soligo_random"] = starts["em"]
    starts["base"] = {key: (a.clone(), torch.zeros_like(b)) for key, (a, b) in starts["em"].items()}
    return starts


def initial_random_control(vector, q):
    v = vector.detach().cpu().double()
    q_res, _ = remove_components(q.detach().cpu().double(), [v], .10)
    g = torch.Generator().manual_seed(20261220)
    random = torch.randn(v.shape, generator=g, dtype=torch.float64)
    random /= random.norm()
    result, _ = remove_components(random, [v, q_res], .10)
    return result


def evaluate_anchors(base, tok, stops, *, paths, products, vector, manifest, manifest_sha, specs, output_dir,
                     smoke=False, rescue_layer=27, max_new_tokens=512):
    starts = starting_factors(paths, products)
    operators = torch.load(paths["primary_operators"], map_location="cpu", weights_only=True)
    q, c = operators["q"], operators["c"]
    _, _, composition = compose_soligo(q, c, vector)
    random = initial_random_control(vector, q)
    questions = json.loads(paths["questions"].read_text())["rows"]
    inputs = utility_inputs(paths)
    root = Path(output_dir)
    cells = root / "cells"
    cells.mkdir()
    pins = {}
    for cell in anchors():
        factors = starts[cell.repair]
        model = T.JUDGED_GPU._build_peft_dual(base, specs["organisms"]["q14-medical"], factors,
                                             seed_int=0, device=next(base.parameters()).device)
        try:
            start_sha = T.R.hash_named_adapter_weights(model, "frozen_start")
            train_sha = T.R.hash_named_adapter_weights(model, "train_fresh")
            v = vector if cell.repair == "soligo" else random if cell.repair == "soligo_random" else None
            evaluator = PosthocEvaluator(model, tok, repair=cell.repair, q=q, c=c, vector=v,
                                         layer=rescue_layer, max_new_tokens=max_new_tokens)
            answers, diagnostics = evaluator.generate(questions, stops, "no_rescue")
            utility = evaluate_utility(evaluator, "no_rescue", main_answers=answers, stops=stops, **inputs)
            if T.R.hash_named_adapter_weights(model, "frozen_start") != start_sha or T.R.hash_named_adapter_weights(model, "train_fresh") != train_sha:
                raise RuntimeError("Step-zero evaluation mutated adapter weights")
            checkpoint_sha = factor_digest(factors)
            record = {"binding": {"manifest_sha256": manifest_sha,
                                   "protocol_sha256": manifest["protocol_sha256"],
                                   "question_sha256": file_sha(paths["questions"]), "phase": "stage0b",
                                   "cell_id": cell.id, "checkpoint_sha256": checkpoint_sha,
                                   "frozen_start_sha256": start_sha, "smoke": smoke},
                      "complete": True, "answers": answers, "diagnostics": diagnostics, "utility": utility}
            record["content_sha256"] = canonical_sha(record)
            new_json(cells / f"{cell.id}.json", record)
            pins[cell.repair] = {"factor_sha256": checkpoint_sha, "frozen_start_sha256": start_sha}
            print(f'anchor_complete repair={cell.repair} rows={len(answers)}', flush=True)
        finally:
            model.unload()
    new_json(root / "anchor_pins.json", {"manifest_sha256": manifest_sha, "starts": pins,
                                         "random_control_sha256": canonical_sha(random.tolist()),
                                         "composition": composition, "smoke": smoke})
