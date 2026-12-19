"""Real tiny-model training on Paseo; intermediate observation must be inert."""

import json
import os
from pathlib import Path
import random

import numpy as np
import pytest
import torch

import longitudinal_training as T


@pytest.mark.parametrize("repair", ["osa", "soligo"])
def test_observations_preserve_continuous_training(tmp_path, monkeypatch, repair):
    monkeypatch.setenv("A2_SMOKE", "1")
    root = Path(os.environ["CROSS_REPAIR_TEST_STUDY_ROOT"])
    specs = json.loads(Path(os.environ["CROSS_REPAIR_TEST_SPECS"]).read_text())
    R, LBL, J = T.configure(root)
    import a2common as C
    import causal_lib as CL
    from fixture_em_start import unmodified_em_factors
    monkeypatch.setattr(C, "SMOKE", True)
    J._install_pinned_memoizer(["q14-medical"], specs, smoke=True)
    ospec = specs["organisms"]["q14-medical"]
    sched = {"indices": list(range(80)), "torch_init_seed": 122}
    msgs = [[{"role": "user", "content": "Synthetic question"},
             {"role": "assistant", "content": "Synthetic answer"}]]
    saved = {}

    def run(observe):
        torch.manual_seed(516)
        base, tok, stops, device = CL.load_base_and_tok("q14-medical")
        source = CL.load_adapter_safetensors("q14-medical")
        starts = unmodified_em_factors(source, n_layers=len(LBL.get_decoder_layers(base)),
                                      target_modules=specs["hyperparams"]["target_modules"])
        wrapped = J._build_peft_dual(base, ospec, starts, seed_int=0, device=device)
        frozen_hash = R.hash_named_adapter_weights(wrapped, "frozen_start")
        wrapped.unload()
        original_hooks = set(base.get_input_embeddings()._forward_hooks)
        from checkpoint_store import CheckpointStore
        from posthoc_evaluation import PosthocEvaluator
        from native_soligo_hooks import NativeSoligoHook
        dim = base.config.hidden_size
        q, c = torch.eye(dim, dtype=torch.float64)[:, 1:3].T
        vector = torch.eye(dim, dtype=torch.float64)[:, 0] if repair == "soligo" else None
        store = CheckpointStore(tmp_path, repair=repair, seed="s22", attempt="observed",
                                protocol_sha="1" * 64, start_sha=frozen_hash,
                                schedule_sha="2" * 64) if observe else None

        def callback(step, model, metadata):
            state = R.extract_lora_state_dict(model)
            saved[step] = {k: v.clone() for k, v in state.items()}
            torch.save(state, tmp_path / f"step{step}.pt")
            if step:
                store.save(step, state, metadata)
                loaded, record = store.load(step)
                assert all(torch.equal(state[k], loaded[k]) for k in state)
                assert not record["training_resume_supported"]
            assert metadata["schedule_cursor"] == step * 4
            # Exercise actual reference/live forwards with the production
            # post-hoc hook, then verify the next training steps are unchanged.
            tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
            mask = torch.ones_like(tokens)
            evaluator = PosthocEvaluator(model, tok, repair=repair, q=q, c=c,
                                        vector=vector, layer=0, max_new_tokens=4)
            for mode in ("no_rescue", "orth_control", "frozen_signal"):
                logits = evaluator.logits(tokens, mask, mode)
                assert torch.isfinite(logits).all()
            # Stress the observer guard: real diagnostic helpers change adapter
            # flags, training mode and can consume random state.
            model.base_model.set_adapter(["frozen_start"])
            model.eval()
            torch.rand(11)
            np.random.rand(11)
            random.random()

        model, log, flags = T.train_fixed_ablation_arm(
            base, tok, ospec=ospec, arm_name=repair, seed_key="s22", sched=sched,
            em_factors=starts, msgs=msgs, hyperparams=specs["hyperparams"], n_steps=20,
            vector=vector, Q_by_layer=None, projection_hook_factory=NativeSoligoHook,
            frozen_sha_init=frozen_hash, micro_batch_size=2, smoke=True, smoke_steps=20,
            observation_steps=(0, 5, 10, 20) if observe else (),
            observer=callback if observe else None,
        )
        assert not flags
        assert not base.is_gradient_checkpointing
        assert set(base.get_input_embeddings()._forward_hooks) == original_hooks
        if observe:
            receipt = store.complete(log)
            assert set(receipt["snapshots"]) == {"5", "10", "20"}
        state = {k: v.clone() for k, v in R.extract_lora_state_dict(model).items()}
        model.unload()
        return state, log

    ordinary, ordinary_log = run(False)
    observed, observed_log = run(True)
    assert ordinary_log["step_losses"] == observed_log["step_losses"]
    assert set(ordinary) == set(observed)
    assert all(torch.equal(ordinary[k], observed[k]) for k in ordinary)
    assert observed_log["completed_observation_steps"] == [0, 5, 10, 20]
    for first, second in [(0, 5), (5, 10), (10, 20)]:
        assert any(not torch.equal(saved[first][k], saved[second][k]) for k in saved[first])
    assert all(torch.equal(saved[20][k], observed[k]) for k in observed)


def test_observer_parameter_mutation_is_rejected():
    from observation_guard import readonly_observation

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.active_adapters = ["frozen_start", "train_fresh"]

        @property
        def base_model(self):
            return self

        def set_adapter(self, names):
            self.active_adapters = names

    model = Tiny()
    def digest(model, name):
        return tuple(model.weight.detach().tolist())
    with pytest.raises(RuntimeError, match="mutated"):
        with readonly_observation(model, digest):
            model.weight.add_(1)
    assert model.training
    assert model.weight.requires_grad
