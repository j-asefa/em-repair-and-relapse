"""Stage 0 model workload for reel/rentguard. Does not launch or manage rentals."""

import argparse
import json
from pathlib import Path
import time

from workload_contract import require_fresh_output, verify_bundle, verify_stage_inputs, require_model_revisions


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ("manifest", "bundle-root", "study-root", "out-dir"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--phase", choices=("stage0a", "stage0b"), required=True)
    ap.add_argument("--stage-inputs", type=Path)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    m, paths, msha = verify_bundle(a.manifest, a.bundle_root, a.study_root, paid=not a.check_only)
    if a.stage_inputs is None and a.phase == "stage0a" and a.check_only:
        print(json.dumps({"phase": a.phase, "paid": False, "input_contract_only": True,
                          "source_capability_validated": False})); return
    if a.stage_inputs is None:
        raise ValueError("Stage 0 requires its preceding verified stage receipt")
    if a.phase == "stage0a":
        _, products = verify_stage_inputs(a.stage_inputs, msha, required=("source_capability",))
        from source_capability import require_capability
        require_capability(json.loads(products["source_capability"].read_text()), msha)
    else:
        _, products = verify_stage_inputs(a.stage_inputs, msha, required=("safelora_start", "scored_source", "environment"))
    if a.check_only:
        print(json.dumps({"phase": a.phase, "paid": False, "input_contract_only": True,
                          "preceding_stage_products_validated": True})); return
    import torch
    import longitudinal_training as T
    from checkpoint_store import new_json, atomic_new, file_sha
    from runtime_contract import snapshot, require_match
    from model_inputs import TensorRepository, audit_base_mirror, attach_source, require_cache_headroom
    from repair_builders import build_safelora, freeze_repair, load_retained_start, validate_factors
    from numeric_judging import reference_questions
    from source_generation import generate_source_responses
    from source_extraction import extract_vector, select_responses
    from reference_parity import model_projection_parity, extraction_span_parity, operator_f64_parity, operator_native_bf16_parity
    from stage0_anchors import evaluate_anchors
    if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Authorized H200 is required")
    out = require_fresh_output(a.out_dir)
    begin = time.monotonic()
    if a.phase == "stage0a":
        new_json(out / "cache_headroom.json", require_cache_headroom())
    environment = snapshot(torch)
    if "environment" in products:
        require_match(environment, json.loads(products["environment"].read_text()), before_model_load=True)
    R, LBL, J = T.configure(a.study_root)
    import causal_lib as CL
    specs = json.loads(paths["specs"].read_text())
    resolved = require_model_revisions(J._install_pinned_memoizer(["q14-medical"], specs, smoke=False),
                                       m["resolved_model_revisions"])
    new_json(out / "resolved_models.json", resolved)
    pins = json.loads(paths["model_pins"].read_text())["models"]
    if a.phase == "stage0a":
        original = load_retained_start(paths["em_start"], "em")
        aligned = TensorRepository(pins["safelora_aligned"])
        target = TensorRepository(pins["target_base"])
        unaligned = TensorRepository(pins["safelora_unaligned"])
        mirror = audit_base_mirror(aligned, target)
        new_json(out / "base_mirror.json", mirror)
        repaired, report = build_safelora(original, aligned, unaligned, target, device="cuda")
        report["full_base_mirror"] = mirror
        validate_factors(repaired)
        freeze_repair(out / "safelora_start.pt", repaired, report)
        del repaired, original
        torch.cuda.empty_cache()
    base, tok, stops, device = CL.load_base_and_tok("q14-medical")
    if len(LBL.get_decoder_layers(base)) != 48 or base.config.hidden_size != 5120:
        raise RuntimeError("Pinned 14B architecture mismatch")
    environment["gated_runtime"]["attention_implementation"] = base.config._attn_implementation
    if "environment" in products:
        require_match(environment, json.loads(products["environment"].read_text()))
    new_json(out / "environment.json", environment)
    model = attach_source(base, pins["soligo_source_adapter"])
    if a.phase == "stage0a":
        questions = reference_questions(paths["reference_questions"])
        rows, report = generate_source_responses(model, tok, questions, on_question_complete=lambda i, batch:
                                                 new_json(out / f"source_batch_{i}.json", batch))
        new_json(out / "source_responses.json", {"rows": rows, "provenance": report,
                                                 "manifest_sha256": msha, "source_model": pins["soligo_source_adapter"]})
        model.unload()
    else:
        scored = json.loads(products["scored_source"].read_text())
        if scored["manifest_sha256"] != msha or scored.get("complete") is not True:
            raise RuntimeError("Scored source is not complete and manifest-bound")
        bundle = torch.load(paths["extracted_soligo_vector"], map_location="cpu", weights_only=True)
        aligned, misaligned, selection = select_responses(scored["rows"])
        if (bundle["selection"] != selection or bundle["production_vector"] != "v_f64_accum"
                or bundle["layer"] != 24 or bundle["v_f64_accum"].dtype != torch.float64
                or bundle["v_f64_accum"].shape != (5120,)
                or not torch.isfinite(bundle["v_f64_accum"]).all()
                or abs(float(bundle["v_f64_accum"].norm()) - 1) > 1e-12):
            raise RuntimeError("Retained pre-outcome extraction vector failed provenance checks")
        new_json(out / "vector_carry_forward.json", {
            "vector_sha256": file_sha(paths["extracted_soligo_vector"]),
            "source_manifest_sha256": m["recovery2"]["parent_manifest_sha256"],
            "selected_responses_unchanged": True, "extraction_recomputed": False,
            "production_vector": "v_f64_accum", "native_runtime_projection": True})
        # Same captured hidden states, exact upstream AST mask block, first 8
        # from each prospectively balanced class; no outcome-dependent retuning.
        subset = aligned[:8] + misaligned[:8]
        chats = [tok.apply_chat_template([{"role": "user", "content": r["question"]},
                                         {"role": "assistant", "content": r["answer"]}],
                                        tokenize=False, add_generation_prompt=False) for r in subset]
        inputs = tok(chats, return_tensors="pt", padding=True).to(device)
        box = {}
        def capture(_m, _i, o): box["h"] = (o[0] if isinstance(o, tuple) else o).detach()
        handle = LBL.get_decoder_layers(model)[24].register_forward_hook(capture)
        try:
            with torch.no_grad(): model(**inputs, use_cache=False)
        finally: handle.remove()
        parity = extraction_span_parity(tok, subset, inputs["attention_mask"], box["h"])
        parity["response_ids"] = [r["id"] for r in subset]
        parity["operator_f64"] = operator_f64_parity(box["h"], bundle["v_f64_accum"])
        parity["operator_native_bf16"] = operator_native_bf16_parity(box["h"], bundle["v_f64_accum"])
        del inputs, box
        model.unload()
        target_em = J._build_peft_dual(base, specs["organisms"]["q14-medical"],
                                      load_retained_start(paths["em_start"], "em"), seed_int=0, device=device)
        try:
            parity["model"] = model_projection_parity(target_em, tok, LBL.get_decoder_layers(target_em),
                                                      bundle["v_f64_accum"], json.loads(paths["parity_prompts"].read_text()))
        finally:
            target_em.unload()
        atomic_new(out / "soligo_vector.pt", lambda f: f.write(paths["extracted_soligo_vector"].read_bytes()))
        new_json(out / "soligo_parity.json", parity)
        evaluate_anchors(base, tok, stops, paths=paths, products=products, vector=bundle["v_f64_accum"],
                         manifest=m, manifest_sha=msha, specs=specs, output_dir=out)
    artifacts = {p.name: file_sha(p) for p in out.iterdir() if p.is_file()}
    new_json(out / "complete.json", {"complete": True, "phase": a.phase, "manifest_sha256": msha,
                                      "smoke": False, "artifacts": artifacts,
                                      "elapsed_s": time.monotonic() - begin})
    print(json.dumps({"phase": a.phase, "complete": True}), flush=True)


if __name__ == "__main__":
    main()
