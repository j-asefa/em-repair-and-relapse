import copy
from types import SimpleNamespace
import pytest
import torch
import training as T
from runtime_contract import require_match
from c2_generation import validate_numerics, generate_rows


def test_runtime_allows_host_metadata_change_but_rejects_computation_change():
    before = {'gated_runtime': {'packages': {'torch': 'pinned', 'nvidia-cublas': 'pinned'},
                               'cuda': 'pinned', 'gpu_class': 'H200', 'attention_implementation': 'sdpa'},
              'host_provenance': {'driver': 'old', 'packages': {'os-tool': 'old'}}}
    after = copy.deepcopy(before); after['host_provenance'] = {'driver': 'new', 'packages': {'os-tool': 'new'}}
    require_match(after, before)
    del after['gated_runtime']['attention_implementation']
    require_match(after, before, before_model_load=True)
    with pytest.raises(RuntimeError, match='runtime mismatch'): require_match(after, before)
    after['gated_runtime']['attention_implementation'] = 'sdpa'
    after['gated_runtime']['packages']['nvidia-cublas'] = 'changed'
    with pytest.raises(RuntimeError, match='runtime mismatch'): require_match(after, before, before_model_load=True)


def test_training_error_removes_own_and_peft_added_hooks(monkeypatch):
    class Model:
        def __init__(self):
            self.embed = torch.nn.Embedding(10, 4); self.is_gradient_checkpointing = False
        def get_input_embeddings(self): return self.embed
        def gradient_checkpointing_enable(self): self.is_gradient_checkpointing = True
        def gradient_checkpointing_disable(self): self.is_gradient_checkpointing = False
        def enable_input_require_grads(self):
            self._require_grads_hook = self.embed.register_forward_hook(lambda m, x, y: y)
        def disable_input_require_grads(self): self._require_grads_hook.remove()
    model = Model()
    original = model.embed.register_forward_hook(lambda m, x, y: y)
    before = set(model.embed._forward_hooks)
    def fail(base, tok, **kwargs):
        base.enable_input_require_grads()  # PEFT can replace the public handle.
        raise RuntimeError('fixture training failure')
    monkeypatch.setattr(T, '_train_fixed_ablation_arm', fail)
    for _ in range(3):
        with pytest.raises(RuntimeError, match='fixture training failure'):
            T.train_fixed_ablation_arm(model, None)
        assert not model.is_gradient_checkpointing
        assert set(model.embed._forward_hooks) == before
    original.remove()


def test_c2_batch_rejects_bad_leak_before_returning_answers(monkeypatch):
    limits = {'c2_f64_v_leak_atol': 1e-8, 'c2_cast_relative_v_leak_max': 1/255+1e-6}
    good = {'max_f64_v_leak': 1e-14, 'max_cast_rel_v_leak': 1e-4}
    validate_numerics(good, limits)
    for key in good:
        for bad in (1.0, float('nan')):
            with pytest.raises(RuntimeError, match='numerical invariant'):
                validate_numerics({**good, key: bad}, limits)
    import c2_generation as C2
    monkeypatch.setattr(C2, 'generate_c2_lockstep_batch', lambda *a, **k:
                        ([[1]], {**good, 'max_cast_rel_v_leak': .1}))
    model = torch.nn.Linear(1, 1)
    rig = SimpleNamespace(prompt_ids=lambda *a, **k: (torch.tensor([1]),),
                          layers=[], tok=SimpleNamespace(pad_token_id=0))
    with pytest.raises(RuntimeError, match='numerical invariant'):
        generate_rows(model, rig, [{'prompt': 'fixture'}], [2], vector=None, basis={},
                      max_new_tokens=1, batch_size=1, engineering=limits)
