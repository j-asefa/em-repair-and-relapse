"""Verify retained pilot artifacts before reload-only engineering recovery."""
import json
import re
from artifact_io import sha


def verify(inventory_path, source, manifest, expected_names, *, smoke=False):
    if sha(inventory_path) != manifest['recovery_inventory_sha256']:
        raise ValueError('Recovery inventory hash mismatch')
    inv = json.loads(inventory_path.read_text())
    if inv['status'] != 'interrupted_not_complete':
        raise ValueError('Expected an explicitly interrupted source')
    if set(inv['checkpoint_sha256']) != expected_names:
        raise ValueError('Recovery checkpoint collection mismatch')
    for name, digest in inv['checkpoint_sha256'].items():
        path = source/'pilot/checkpoints'/name
        if path.stat().st_size != inv['checkpoint_sizes'][name] or sha(path) != digest:
            raise ValueError('Recovery checkpoint hash/size mismatch')
    for name, digest in inv['source_artifacts_sha256'].items():
        if sha(source/name) != digest: raise ValueError('Recovery source artifact mismatch')
    answers = json.loads((source/'pilot/answers.json').read_text())
    if answers['manifest_sha256'] != inv['source_manifest_sha256'] or answers['smoke'] != smoke:
        raise ValueError('Recovery answer provenance mismatch')
    if len(json.loads((source/'pilot/activation_geometry.json').read_text())) != 20:
        raise ValueError('Incomplete source activation geometry')
    return inv


def require_source_packages(environment, freeze):
    packages = {}
    for line in freeze.read_text().splitlines():
        if '==' in line:
            name, version = line.split('==', 1)
            packages[re.sub(r'[-_.]+', '-', name).lower()] = version
    for name, version in environment['gated_runtime']['packages'].items():
        if packages.get(name) != version:
            raise ValueError('Recovery source computation package mismatch: '+name)
    current = environment['gated_runtime']['packages']
    if any(name not in current for name in packages if name.startswith('nvidia-') or name == 'triton'):
        raise ValueError('Recovery source computation dependency missing')
