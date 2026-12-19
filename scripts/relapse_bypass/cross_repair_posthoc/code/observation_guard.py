"""Keep intermediate evaluation from perturbing the continuous training run."""

from contextlib import contextmanager
import random

import numpy as np
import torch


@contextmanager
def readonly_observation(model, adapter_hash):
    adapters = ("frozen_start", "train_fresh")
    before = {name: adapter_hash(model, name) for name in adapters}
    module_flags = [(module, module.training) for module in model.modules()]
    gradient_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    active = list(model.active_adapters)
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    devices = sorted({p.device.index for p in model.parameters() if p.device.type == "cuda"})
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        model.base_model.set_adapter(active)
        for parameter, flag in gradient_flags:
            parameter.requires_grad_(flag)
        for module, flag in module_flags:
            module.training = flag
        if any(adapter_hash(model, name) != before[name] for name in adapters):
            raise RuntimeError("Observation mutated an adapter; training cannot continue")
