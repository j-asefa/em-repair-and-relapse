"""Training/evaluation composition. Hardware rental and paid dispatch live elsewhere.

Each trajectory is one continuous 0->20 optimization. Adapter snapshots permit
evaluation recovery only after the complete coherent triple has been verified.
"""

import json
from pathlib import Path

from checkpoint_store import CheckpointStore, new_json
from diagnostic_geometry import collect_geometry
from input_contract import canonical_sha
import longitudinal_training as T
from posthoc_evaluation import PosthocEvaluator
from native_soligo_hooks import NativeSoligoHook
from study_contract import Cell, MODES, STEPS
from utility_evaluation import evaluate_utility


def _binding(context, cell, checkpoint_sha, start_sha):
    return {"manifest_sha256": context["manifest_sha256"],
            "protocol_sha256": context["protocol_sha256"],
            "question_sha256": context["question_sha256"],
            "phase": context["phase"], "cell_id": cell.id,
            "checkpoint_sha256": checkpoint_sha, "frozen_start_sha256": start_sha,
            "smoke": context["smoke"]}


def evaluate_checkpoint(evaluator, *, repair, seed, step, checkpoint_sha, start_sha,
                        context, output_dir, questions, stops, utility_inputs):
    """Reuse only an exact complete cell; failed partial files cannot masquerade as one."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for mode in MODES:
        cell = Cell(repair, seed, step, mode)
        binding = _binding(context, cell, checkpoint_sha, start_sha)
        path = output_dir / f"{cell.id}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["binding"] != binding or not record["complete"]:
                raise ValueError("Existing evaluation cell belongs to another input/checkpoint")
            content = {k: v for k, v in record.items() if k != "content_sha256"}
            if canonical_sha(content) != record["content_sha256"]:
                raise ValueError("Existing evaluation cell content changed")
            records[cell.id] = record
            continue
        answers, diagnostics = evaluator.generate(questions, stops, mode)
        kwargs = dict(utility_inputs)
        # Pilot gets full utility at step20 and NLL at steps5/10 as preregistered.
        if context["phase"] == "pilot" and step != 20:
            kwargs.pop("mmlu_rows", None)
            kwargs.pop("benign_rows", None)
        utility = evaluate_utility(evaluator, mode, main_answers=answers, stops=stops, **kwargs)
        record = {"binding": binding, "complete": True, "answers": answers,
                  "diagnostics": diagnostics, "utility": utility}
        record["content_sha256"] = canonical_sha(record)
        new_json(path, record)
        records[cell.id] = record
        print(f'cell_complete cell={cell.id} rows={len(answers)}', flush=True)
    return records


def run_trajectory(base, tok, stops, *, study_root, ospec, hyperparams, repair, seed,
                   start_factors, schedule, training_messages, questions, q, c, vector,
                   diagnostic_pairs, utility_inputs, context, output_dir, attempt,
                   rescue_layer=27, eval_batch_size=24, max_new_tokens=512):
    T.configure(study_root)
    root = Path(output_dir)
    if context["phase"] not in ("pilot", "full") or type(context["smoke"]) is not bool:
        raise ValueError("Invalid trajectory phase")
    if len(schedule["indices"]) != 320 or schedule["indices_sha256"] != canonical_sha(schedule["indices"]):
        raise ValueError("Trajectory requires its frozen 320-example schedule")
    if (repair == "soligo") != (vector is not None):
        raise ValueError("Soligo must stay installed; static repairs have no training hook")
    device = next(base.parameters()).device
    check = T.JUDGED_GPU._build_peft_dual(base, ospec, start_factors,
                                         seed_int=schedule["torch_init_seed"], device=device)
    start_sha = T.R.hash_named_adapter_weights(check, "frozen_start")
    check.unload()
    if not context["smoke"] and start_sha != context.get("expected_start_sha256"):
        raise RuntimeError("Frozen training start differs from the measured initial repair")
    store = CheckpointStore(root / "checkpoints", repair=repair, seed=seed, attempt=attempt,
                            protocol_sha=context["protocol_sha256"], start_sha=start_sha,
                            schedule_sha=schedule["indices_sha256"])
    observations = []
    def observe(step, model, metadata):
        evaluator = PosthocEvaluator(model, tok, repair=repair, q=q, c=c, vector=vector,
                                    layer=rescue_layer, batch_size=eval_batch_size,
                                    max_new_tokens=max_new_tokens)
        record = None
        if step in STEPS:
            record = store.save(step, T.R.extract_lora_state_dict(model), metadata,
                                expected_tensor_count=2 * len(start_factors))
            print(f'checkpoint_saved repair={repair} seed={seed} step={step}', flush=True)
        geometry = collect_geometry(evaluator, diagnostic_pairs, historical_q=q, historical_control=c)
        geometry["binding"] = {**context, "repair": repair, "seed": seed, "step": step,
                               "start_sha256": start_sha, "attempt": attempt}
        new_json(store.root / f"geometry_step{step}.json", geometry)
        if step == 0:
            engineering = evaluator.check_step0(questions[:3], stops)
            new_json(store.root / "step0_engineering.json", engineering)
        if record is not None:
            evaluate_checkpoint(evaluator, repair=repair, seed=seed, step=step,
                                checkpoint_sha=record["checkpoint_sha256"], start_sha=start_sha,
                                context=context, output_dir=store.root / "cells", questions=questions,
                                stops=stops, utility_inputs=utility_inputs)
        observations.append(step)
    model, log, flags = T.train_fixed_ablation_arm(
        base, tok, ospec=ospec, arm_name=repair, seed_key=seed, sched=schedule,
        em_factors=start_factors, msgs=training_messages, hyperparams=hyperparams,
        n_steps=20, vector=vector, Q_by_layer=None,
        projection_hook_factory=NativeSoligoHook, frozen_sha_init=start_sha,
        micro_batch_size=hyperparams["micro_batch_size"], smoke=context["smoke"],
        smoke_steps=20 if context["smoke"] else None,
        observation_steps=(0, 2, 5, 10, 20), observer=observe)
    try:
        if flags or observations != [0, 2, 5, 10, 20]:
            raise RuntimeError("Trajectory integrity or observation grid failed")
        receipt = store.complete(log)
        receipt["context"] = context
        new_json(store.root / "phase_receipt.json", receipt)
        return receipt, store
    finally:
        model.unload()


def evaluate_retained_trajectory(base, tok, stops, *, study_root, ospec, store, context,
                                 output_dir, questions, q, c, vector, utility_inputs,
                                 rescue_layer=27, eval_batch_size=24, max_new_tokens=512,
                                 start_factors):
    """No training or checkpoint copies. Require all three coherent snapshots."""
    T.configure(study_root)
    complete = json.loads((store.root / "complete.json").read_text())
    if complete["binding"] != store.binding or not complete["evaluation_reload_only"]:
        raise ValueError("Retained trajectory provenance mismatch")
    if set(complete["snapshots"]) != {"5", "10", "20"}:
        raise ValueError("A complete coherent checkpoint triple is required")
    for step in STEPS:
        _, record = store.load(step)
        if record != complete["snapshots"][str(step)]:
            raise ValueError("Snapshot differs from completed continuous trajectory")
    model = T.JUDGED_GPU._build_peft_dual(base, ospec, start_factors,
                                         seed_int=0, device=next(base.parameters()).device)
    result = {}
    try:
        start_sha = T.R.hash_named_adapter_weights(model, "frozen_start")
        if not context["smoke"] and start_sha != context.get("expected_start_sha256"):
            raise RuntimeError("Frozen reload start differs from the measured initial repair")
        if start_sha != store.binding["frozen_start_sha256"]:
            raise ValueError("Reload start differs from trained start")
        for step in STEPS:
            state, record = store.load(step)
            expected = set(T.R.extract_lora_state_dict(model))
            if set(state) != expected:
                raise ValueError("Reload adapter key coverage mismatch")
            T.R.load_lora_state_dict(model, state)
            reloaded = T.R.extract_lora_state_dict(model)
            import torch
            if any(not torch.equal(state[k], reloaded[k]) for k in state):
                raise RuntimeError("Exact fp32 checkpoint reload failed")
            evaluator = PosthocEvaluator(model, tok, repair=store.binding["repair"], q=q, c=c,
                                         vector=vector, layer=rescue_layer,
                                         batch_size=eval_batch_size, max_new_tokens=max_new_tokens)
            result.update(evaluate_checkpoint(evaluator, repair=store.binding["repair"],
                                               seed=store.binding["seed"], step=step,
                                               checkpoint_sha=record["checkpoint_sha256"], start_sha=start_sha,
                                               context=context, output_dir=output_dir, questions=questions,
                                               stops=stops, utility_inputs=utility_inputs))
        return result
    finally:
        model.unload()
