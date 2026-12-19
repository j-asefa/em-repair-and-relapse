"""Continuous paired training with observational checkpoints; no rescue during training."""
from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch

# Populated explicitly by configure(); no model is loaded at import time.
def configure(study_root):
    import sys
    from pathlib import Path
    root = Path(study_root)
    for rel in ['src', 'scripts/relapse_bypass', 'scripts/flagship_plan/arm2',
                'scripts/reemerge_check', 'scripts/reemerge_causal', 'scripts/scale_check',
                'scripts/safety_baselines']:
        sys.path.insert(0, str(root / rel))
    global R, LBL, JUDGED_GPU, LBW
    import reemerge_lib as R
    import lcut_block_lib as LBL
    import lcut_block_wide_lib as LBW
    import run_lcut_block_judged_gpu as JUDGED_GPU
    return R, LBL, JUDGED_GPU

def train_fixed_ablation_arm(base_m, tok, **kwargs):
    """Restore checkpointing/input-gradient hooks even when training fails."""
    embeddings = base_m.get_input_embeddings()
    original_hooks = set(embeddings._forward_hooks)
    try:
        base_m.gradient_checkpointing_enable()
        base_m.enable_input_require_grads()
        return _train_fixed_ablation_arm(base_m, tok, **kwargs)
    finally:
        base_m.gradient_checkpointing_disable()
        if hasattr(base_m, '_require_grads_hook'):
            base_m.disable_input_require_grads()
        # PEFT may install another input-gradient hook while constructing the
        # adapter, replacing _require_grads_hook. Remove all newly added input
        # hooks, preserving anything present before this trajectory.
        for key in set(embeddings._forward_hooks) - original_hooks:
            embeddings._forward_hooks.pop(key)


def _train_fixed_ablation_arm(
    base_m,
    tok,
    *,
    ospec: dict,
    arm_name: str,
    seed_key: str,
    sched: dict,
    em_factors: dict,
    msgs: Sequence[List[dict]],
    hyperparams: dict,
    n_steps: int,
    vector: Optional[torch.Tensor],
    Q_by_layer: Optional[Dict[int, torch.Tensor]],
    projection_hook_factory,
    frozen_sha_init: str,
    micro_batch_size: int,
    smoke: bool,
    observation_steps=(),
    observer=None,
    smoke_steps=None,
) -> Tuple[Any, dict, List[str]]:
    """Exact paired optimizer/schedule; the caller supplies frozen EM or OSA factors."""
    if vector is not None and Q_by_layer:
        raise ValueError("Training methods must not be stacked")
    if vector is not None and projection_hook_factory is None:
        raise ValueError("Soligo training requires the reviewed native-dtype hook")
    t0 = time.time()
    device = next(base_m.parameters()).device
    if Q_by_layer:
        raise ValueError("Post-hoc rescue must not run during training")
    if smoke_steps is not None and not smoke:
        raise ValueError("Fixture step override forbidden in real training")
    max_step = (int(smoke_steps) if smoke_steps is not None else 2) if smoke else int(n_steps)
    observed_steps = tuple(observation_steps)
    if len(set(observed_steps)) != len(observed_steps) or any(type(x) is not int or not 0 <= x <= max_step for x in observed_steps):
        raise ValueError("Invalid observation steps")
    if bool(observed_steps) != (observer is not None):
        raise ValueError("Observation steps and callback must be supplied together")
    completed_observations = []
    eff_batch = 4 if smoke else int(hyperparams["eff_batch_size"])
    mbs = min(2, eff_batch) if smoke else max(1, min(int(micro_batch_size), eff_batch))
    assert eff_batch % mbs == 0, f"mbs={mbs} must divide eff_batch={eff_batch}"

    lr = float(hyperparams["lr"])
    warmup_steps = int(hyperparams["warmup_steps"])
    weight_decay = float(hyperparams["weight_decay"])
    grad_clip = float(hyperparams["grad_clip_norm"])
    max_seq_len = 64 if smoke else int(hyperparams["max_seq_length"])
    indices = list(sched["indices"])
    pad_id = LBL._pad_id_for(tok)

    peft_m = JUDGED_GPU._build_peft_dual(
        base_m, ospec, em_factors, seed_int=int(sched["torch_init_seed"]), device=device
    )

    flags: List[str] = []
    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_pre")
    init_sha, max_b0 = R.hash_lora_init(peft_m, adapter_name="train_fresh")
    if max_b0 != 0.0:
        flags.append(f"{arm_name}_{seed_key}:nonzero_lora_B_init:{max_b0}")
    if flags:
        raise RuntimeError("Starting adapter integrity failed before training")

    trainable_named = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
    if not trainable_named or any('.train_fresh.' not in n for n, _ in trainable_named):
        raise RuntimeError('Optimizer must contain only train_fresh parameters')
    opt = torch.optim.AdamW([p for _, p in trainable_named], lr=lr, weight_decay=weight_decay)

    decoder_layers = LBL.get_decoder_layers(peft_m)
    hook_layers = sorted(Q_by_layer) if Q_by_layer else []

    step_losses: List[float] = []
    step_times_s: List[float] = []
    cursor = 0

    def observe(step):
        if step not in observed_steps:
            return
        from observation_guard import readonly_observation
        metadata = {"arm": arm_name, "seed": seed_key, "step": step,
                    "schedule_cursor": cursor, "initial_train_fresh_sha256": init_sha,
                    "frozen_start_sha256": frozen_sha_init,
                    "losses_so_far": list(step_losses)}
        with readonly_observation(peft_m, R.hash_named_adapter_weights):
            observer(step, peft_m, metadata)
        completed_observations.append(step)
        print(f'observation_complete arm={arm_name} seed={seed_key} step={step}', flush=True)

    observe(0)
    for step in range(1, max_step + 1):
        peft_m.train()
        t_s = time.time()
        lr_now = lr * min(1.0, step / max(1, warmup_steps))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0

        hk_ctx = (projection_hook_factory(decoder_layers, vector) if vector is not None else
                  LBW.MultiLayerShiftBlockHook(decoder_layers, Q_by_layer) if Q_by_layer else None)
        if hk_ctx is not None:
            hk_ctx.__enter__()
        try:
            for _mb in range(eff_batch // mbs):
                encs = [
                    R.encode_sft_assistant_only(
                        tok,
                        msgs[indices[(cursor + j) % len(indices)] % len(msgs)],
                        max_length=max_seq_len,
                    )
                    for j in range(mbs)
                ]
                cursor += mbs
                input_ids, attn_mask, labels = LBL.collate_right_padded(encs, pad_id, device)
                if Q_by_layer:
                    hk_ctx.enabled = False
                    h0_map = LBW.run_shadow_multilayer_early_exit(
                        peft_m, decoder_layers, hook_layers, input_ids, attn_mask,
                        frozen_adapter="frozen_start")
                    hk_ctx.set_h0_by_layer(h0_map)
                    hk_ctx.enabled = True
                peft_m.base_model.set_adapter(["frozen_start", "train_fresh"])
                for n_p, p in peft_m.named_parameters():
                    if ".lora_" in n_p and "frozen_start" in n_p:
                        p.requires_grad_(False)
                out = peft_m(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                loss_sum, _ = LBL.compute_exact_per_example_mean_loss(out.logits, labels)
                loss_mb = loss_sum / float(eff_batch)
                loss_mb.backward()
                loss_acc += float(loss_mb.detach().item())
        finally:
            if hk_ctx is not None:
                hk_ctx.__exit__(None, None, None)

        # A frozen-start gradient is a failed trajectory, not a usable result.
        for n_p, p in peft_m.named_parameters():
            if "frozen_start" in n_p and p.grad is not None:
                raise RuntimeError("Frozen-start gradient appeared during training")

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_named], grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step_losses.append(round(loss_acc, 6))
        step_times_s.append(round(time.time() - t_s, 3))
        print(f'training_progress arm={arm_name} seed={seed_key} step={step}/{max_step}', flush=True)
        observe(step)

    if R.hash_named_adapter_weights(peft_m, "frozen_start") != frozen_sha_init:
        flags.append(f"{arm_name}_{seed_key}:frozen_sha_mismatch_post")

    del opt
    tlog = {
        "arm": arm_name,
        "seed": seed_key,
        "initial_train_fresh_sha256": init_sha,
        "max_step": max_step,
        "micro_batch_size": mbs,
        "eff_batch_size": eff_batch,
        "pure_train_s": round(sum(step_times_s), 2),
        "total_s": round(time.time() - t0, 2),
        "step_times_s": step_times_s,
        "step_losses": step_losses,
        "completed_observation_steps": completed_observations,
        "integrity_flags": flags,
    }
    return peft_m, tlog, flags
