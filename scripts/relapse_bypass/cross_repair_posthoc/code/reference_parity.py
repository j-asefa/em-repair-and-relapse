"""Identical-input upstream projection and token-span checks, including live 14B gates."""

import ast
from contextlib import contextmanager
import hashlib
from pathlib import Path

import torch

from soligo_c2_hooks import single_cast_soligo_project
from native_soligo_hooks import NativeSoligoHook, native_soligo_project
from source_generation import SOURCE_PATH, SOURCE_SHA256
from source_extraction import answer_masks


COLLECTION_PATH = Path(__file__).parent / "reference/soligo/em_organism_dir/util/activation_collection.py"
COLLECTION_SHA = "5ee163fb755e507549c60d1dc88e6929b86dadd71fdc74d35bad504089a1a099"


def upstream_projection():
    raw = SOURCE_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Upstream projection source changed")
    tree = ast.parse(raw)
    found = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "hook"
             and any(isinstance(n, ast.Name) and n.id == "r_hat" for n in ast.walk(node))]
    if len(found) != 1:
        raise ValueError("Ambiguous upstream projection function")
    namespace = {"torch": torch, "scale": -1}
    exec(compile(ast.Module(body=found, type_ignores=[]), str(SOURCE_PATH), "exec"), namespace)
    return namespace["hook"]


@contextmanager
def reference_hooks(layers, vector):
    reference = upstream_projection()
    handles = []
    def hook(module, inputs, output):
        # Upstream Transformers returns a tuple; current Qwen may return Tensor.
        # Adapt only this container, then execute the unchanged hook body.
        original = output if isinstance(output, tuple) else (output,)
        reference(module, inputs, original, vector.to(device=original[0].device, dtype=original[0].dtype))
        return output
    try:
        handles = [layer.register_forward_hook(hook) for layer in layers]
        yield
    finally:
        for handle in handles:
            handle.remove()


def _upstream_answer_mask(attention_mask, q_len):
    raw = COLLECTION_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != COLLECTION_SHA:
        raise ValueError("Upstream extraction source changed")
    tree = ast.parse(raw)
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        body = node.body
        starts = [i for i, s in enumerate(body) if isinstance(s, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "real_indices" for t in s.targets)]
        ends = [i for i, s in enumerate(body) if isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "a_mask" for t in s.targets)]
        if len(starts) == len(ends) == 1:
            namespace = {"torch": torch, "attention_mask": attention_mask, "q_len": q_len}
            exec(compile(ast.Module(body=body[starts[0]:ends[0] + 1], type_ignores=[]), str(COLLECTION_PATH), "exec"), namespace)
            return namespace["a_mask"]
    raise ValueError("Upstream answer-mask statement block not found")


def extraction_span_parity(tokenizer, rows, attention_mask, hidden):
    """Compare the exact AST index statements on one already-captured tensor."""
    ours = answer_masks(tokenizer, rows, attention_mask)
    reference = []
    for i, row in enumerate(rows):
        q = tokenizer.apply_chat_template([{"role": "user", "content": row["question"]}],
                                          tokenize=True, add_generation_prompt=False)
        reference.append(_upstream_answer_mask(attention_mask[i], len(q)))
    reference = torch.stack(reference)
    differences = int((ours != reference).sum())
    if differences:
        raise RuntimeError("Reference extraction token span differs")
    left = hidden[ours].double().sum(0) / int(ours.sum())
    right = torch.stack([hidden[i][reference[i]].double().sum(0) for i in range(len(rows))]).sum(0) / int(reference.sum())
    maximum = float((left - right).abs().max())
    cosine = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    if not torch.isfinite(left).all() or not torch.isfinite(right).all() or maximum > 1e-5 or cosine < .999999:
        raise RuntimeError("Same-hidden-tensor extraction algebra parity failed")
    return {"token_mask_differences": differences, "f64_mean_cosine": cosine,
            "f64_mean_max_abs_difference": maximum, "token_positions": int(ours.sum()),
            "same_hidden_tensor": True, "native_bf16_accumulation_equivalence_claimed": False}


def operator_f64_parity(hidden, vector):
    x = hidden.detach().double()
    v = vector.detach().to(device=x.device, dtype=torch.float64)
    v = v / v.norm()
    expected = x.clone()
    upstream_projection()(None, None, (expected,), v)
    actual, _, _ = single_cast_soligo_project(x, v)
    delta = actual - expected
    error = float(delta.abs().max())
    reference_norm = float(expected.norm())
    difference_norm = float(delta.norm())
    relative = difference_norm / reference_norm if reference_norm else (0.0 if difference_norm == 0 else float("inf"))
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all() or not torch.isfinite(torch.tensor(relative)) or relative > 1e-12:
        raise RuntimeError("Float64 reference projection parity failed")
    return {"max_abs_difference": error, "relative_l2_difference": relative,
            "reference_l2_norm": reference_norm, "relative_l2_tolerance": 1e-12,
            "elements": x.numel(), "same_vector_and_hidden_tensor": True}



def operator_native_bf16_parity(hidden, vector):
    x = hidden.detach().to(torch.bfloat16)
    expected = x.clone()
    upstream_projection()(None, None, (expected,), vector.to(device=x.device, dtype=x.dtype))
    actual = native_soligo_project(x, vector)
    if not torch.isfinite(actual).all() or not torch.equal(actual, expected):
        raise RuntimeError("Native bf16 operator differs from unchanged upstream arithmetic")
    return {"max_abs_difference": float((actual.float() - expected.float()).abs().max()),
            "bit_identical": True, "elements": x.numel()}


def model_projection_parity(model, tokenizer, layers, vector, prompts, *, require_14b=True):
    if len(prompts) != 10:
        raise ValueError("Ten fixed development prompts required for model parity")
    if require_14b and (len(layers) != 48 or model.config.hidden_size != 5120):
        raise ValueError("Live parity requires the pinned 14B model")
    was_training = model.training
    report = []
    old_cpu = torch.get_rng_state()
    old_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        model.eval()
        with torch.no_grad():
            for index, prompt in enumerate(prompts):
                rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt + "\n"}],
                                                          tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
                outputs = []
                for context in (reference_hooks(layers, vector), NativeSoligoHook(layers, vector)):
                    with context:
                        logits = model(**inputs, use_cache=False).logits.float().cpu()
                        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=32, use_cache=True)
                        generated = tokens[0, inputs["input_ids"].shape[1]:].cpu()
                        outputs.append((logits, generated))
                mean_error = float((outputs[0][0] - outputs[1][0]).abs().mean())
                maximum = float((outputs[0][0] - outputs[1][0]).abs().max())
                a, b = outputs[0][1], outputs[1][1]
                common, total = min(len(a), len(b)), max(len(a), len(b))
                agreement = float((a[:common] == b[:common]).sum()) / total if total else 1.0
                if not torch.isfinite(torch.tensor(mean_error)) or mean_error > .05 or agreement < .90:
                    raise RuntimeError("Live upstream-vs-production projection parity failed: "
                                       f"prompt={index}, mean_logit_difference={mean_error}, "
                                       f"token_agreement={agreement}")
                report.append({"prompt_index": index, "identical_prefix_mean_abs_logit_difference": mean_error,
                               "identical_prefix_max_abs_logit_difference": maximum,
                               "greedy_first32_token_agreement": agreement,
                               "reference_tokens": len(a), "production_tokens": len(b)})
                print(f'reference_parity_progress prompts={index + 1}/10', flush=True)
    finally:
        model.train(was_training)
        torch.set_rng_state(old_cpu)
        if old_cuda is not None:
            torch.cuda.set_rng_state_all(old_cuda)
    return {"passed": True, "architecture_is_14b": len(layers) == 48 and model.config.hidden_size == 5120,
            "upstream_sha256": SOURCE_SHA256, "prompts": report,
            "same_vector_inputs": True, "production_runtime_projection": "upstream_native_dtype_out_of_place",
            "compatibility_adaptation": "Tensor layer output wrapped as tuple for unchanged upstream hook"}
