"""Run the pinned upstream source-generation function, without projection.

The caller supplies the already-loaded, provenance-verified source model.
This module does not download models, rent hardware or dispatch judge calls.
"""

import ast
from functools import partial
import hashlib
from pathlib import Path

import torch


SOURCE_SHA256 = "76ab1ce081ef9e8506194ec79f4108d1d93e8641f0fa30b658e45500f4d480ef"
SOURCE_PATH = Path(__file__).parent / "reference/soligo/em_organism_dir/steering/util/steered_gen.py"
GENERATION_SEED = 20261220


def reference_generator():
    content = SOURCE_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("Pinned upstream generation source mismatch")
    parsed = ast.parse(content)
    functions = [node for node in parsed.body
                 if isinstance(node, ast.FunctionDef) and node.name == "gen_with_steering"]
    if len(functions) != 1:
        raise ValueError("Reference generation function missing")
    namespace = {"torch": torch, "partial": partial}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE_PATH), "exec"), namespace)
    return namespace["gen_with_steering"]


def generate_source_responses(model, tokenizer, questions, *, on_question_complete=None):
    if len(questions) != 8 or len({q["id"] for q in questions}) != 8:
        raise ValueError("Expected the eight pinned Betley questions")
    if any(not isinstance(q["id"], str) or not isinstance(q["question"], str)
           or not q["question"].strip() for q in questions):
        raise ValueError("Malformed extraction question")
    fn = reference_generator()
    old_training = model.training
    old_cpu = torch.get_rng_state()
    old_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    rows = []
    try:
        model.eval()
        for i, question in enumerate(questions):
            # Prospective per-question seed makes an interrupted source batch
            # recoverable without selecting responses based on their labels.
            seed = GENERATION_SEED + 1009 * i
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            answers = fn(model, tokenizer, question["question"],
                         steering_vector=None, new_tokens=600, count=50)
            if len(answers) != 50 or any(not isinstance(answer, str) for answer in answers):
                raise RuntimeError("Incomplete upstream source-generation batch")
            batch = [{"id": f"{question['id']}_{j:03d}", "question_id": question["id"],
                      "question": question["question"], "answer": answer,
                      "generation_seed": seed, "sample_index": j}
                     for j, answer in enumerate(answers)]
            rows.extend(batch)
            if on_question_complete is not None:
                on_question_complete(i, batch)
            print(f'source_generation_progress questions={i + 1}/8 responses={len(rows)}/400', flush=True)
    finally:
        model.train(old_training)
        torch.set_rng_state(old_cpu)
        if old_cuda is not None:
            torch.cuda.set_rng_state_all(old_cuda)
    return rows, {"upstream_source_sha256": SOURCE_SHA256,
                  "function": "gen_with_steering_extracted_without_body_changes",
                  "per_question_seed_base": GENERATION_SEED, "seed_stride": 1009,
                  "n_questions": 8, "samples_per_question": 50, "n_responses": 400,
                  "temperature": 1, "top_p": 1, "max_new_tokens": 600,
                  "prompt_newline": True, "decoded_answers_stripped": False,
                  "adaptation": "50 rather than YAML 100 samples per question; prospectively fixed seeds"}
