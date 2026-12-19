"""Gate computation software; retain host details as provenance."""
import importlib.metadata
import platform
import re

REQUIRED_PACKAGES = ('torch', 'transformers', 'peft', 'accelerate', 'safetensors',
                     'numpy', 'tokenizers', 'huggingface-hub', 'pandas', 'pyyaml')


def snapshot(torch, *, smoke=False):
    packages = {re.sub(r'[-_.]+', '-', d.metadata['Name']).lower(): d.version
                for d in importlib.metadata.distributions()}
    missing = [name for name in REQUIRED_PACKAGES if name not in packages]
    if missing: raise RuntimeError('Missing required runtime packages: '+','.join(missing))
    # CUDA libraries and Triton are computation dependencies, unlike OS utilities.
    compute = {name: version for name, version in packages.items()
               if name in REQUIRED_PACKAGES or name.startswith('nvidia-') or name == 'triton'}
    # SciPy is not used by this inference path. Gate its version or explicit
    # absence without installing an otherwise unused dependency.
    compute['scipy'] = packages.get('scipy')
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    gpu_class = 'H200' if 'H200' in gpu else 'CPU' if smoke and gpu == 'CPU' else 'unsupported'
    if gpu_class == 'unsupported': raise RuntimeError('H200 required; no hardware substitution')
    return {'gated_runtime': {'packages': compute, 'python': platform.python_version(),
                             'cuda': torch.version.cuda, 'gpu_class': gpu_class},
            'host_provenance': {'gpu': gpu, 'packages': packages}}


def require_match(current, previous, *, before_model_load=False):
    now, old = dict(current['gated_runtime']), dict(previous['gated_runtime'])
    if before_model_load:
        now.pop('attention_implementation', None); old.pop('attention_implementation', None)
    if now != old: raise RuntimeError('Pilot/full gated computation runtime mismatch')
