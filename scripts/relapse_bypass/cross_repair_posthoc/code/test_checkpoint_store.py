import json

import pytest
import torch

from checkpoint_store import CheckpointStore


def fixture_store(tmp_path, attempt="first"):
    return CheckpointStore(tmp_path, repair="osa", seed="s22", attempt=attempt,
                           protocol_sha="1" * 64, start_sha="2" * 64, schedule_sha="3" * 64)


def observation(step):
    return {"arm": "osa", "seed": "s22", "step": step, "frozen_start_sha256": "2" * 64,
            "initial_train_fresh_sha256": "4" * 64, "losses_so_far": [1.0] * step,
            "schedule_cursor": 16 * step}


def test_exact_checkpoint_cannot_be_silently_replaced_or_corrupted(tmp_path):
    store = fixture_store(tmp_path)
    state = {"model.lora_A.train_fresh.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4)}
    store.save(5, state, observation(5))
    assert torch.equal(store.load(5)[0][next(iter(state))], next(iter(state.values())))
    with pytest.raises(FileExistsError):
        store.save(5, state, observation(5))
    path = store.root / "step5.pt"
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        store.load(5)


def test_incomplete_or_mixed_training_history_is_not_completed(tmp_path):
    store = fixture_store(tmp_path)
    state = {"model.lora_A.train_fresh.weight": torch.zeros(2, 4)}
    log = {"arm": "osa", "seed": "s22", "max_step": 20, "step_losses": [1.0] * 20,
           "eff_batch_size": 16, "integrity_flags": [], "initial_train_fresh_sha256": "4" * 64}
    store.save(5, state, observation(5))
    with pytest.raises(FileNotFoundError):
        store.complete(log)
    store.save(10, state, observation(10))
    obs = observation(20)
    obs["losses_so_far"][-1] = 2.0
    store.save(20, state, obs)
    with pytest.raises(ValueError, match="continuous"):
        store.complete(log)


def test_lossy_precision_and_different_source_binding_are_rejected(tmp_path):
    store = fixture_store(tmp_path)
    with pytest.raises(ValueError, match="fp32"):
        store.save(5, {"model.lora_A.train_fresh.weight": torch.ones(2, 4, dtype=torch.bfloat16)}, observation(5))
    with pytest.raises(ValueError, match="binding"):
        CheckpointStore(tmp_path, repair="osa", seed="s22", attempt="first",
                        protocol_sha="9" * 64, start_sha="2" * 64, schedule_sha="3" * 64)


def test_truncated_adapter_is_rejected_before_snapshot_publication(tmp_path):
    store = fixture_store(tmp_path)
    state = {"model.lora_A.train_fresh.weight": torch.zeros(2, 4)}
    with pytest.raises(ValueError, match="tensor count"):
        store.save(5, state, observation(5), expected_tensor_count=2)
    assert not (store.root / "step5.pt").exists()
    state["model.lora_B.train_fresh.weight"] = torch.zeros(4, 2)
    record = store.save(5, state, observation(5), expected_tensor_count=2)
    assert record["expected_tensor_count"] == 2
    assert len(store.load(5)[0]) == 2
