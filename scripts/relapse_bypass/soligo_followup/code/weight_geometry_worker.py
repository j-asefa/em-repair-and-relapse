"""CPU-only, one-file-at-a-time geometry worker for the test VM.

The caller transfers the requested checkpoint to incoming.pt, then sends the
checkpoint name on stdin. Only this verified staging copy is unlinked. Canonical
checkpoints are never passed to this worker. No network or model inference occurs.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import torch
from artifact_io import sha, atomic
from expanded_contract import SEEDS
from weight_geometry import summarize

FILE_UPPER = 560_000_000
FREE_RESERVE = 1024**3
OUTPUT_ALLOWANCE = 50*1024**2


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('pilot-complete', 'bases', 'study-root', 'incoming-dir', 'out'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--pilot-sha256', required=True)
    ap.add_argument('--bases-sha256', required=True)
    ap.add_argument('--allow-smoke', action='store_true')
    a = ap.parse_args(argv)
    if sha(a.pilot_complete) != a.pilot_sha256 or sha(a.bases) != a.bases_sha256:
        raise ValueError('Input provenance mismatch')
    pilot = json.loads(a.pilot_complete.read_text())
    if not pilot['complete'] or pilot['phase'] != 'pilot' or pilot['integrity_flags']:
        raise ValueError('Pilot integrity failure')
    if pilot['smoke'] and not a.allow_smoke: raise ValueError('Smoke input is not scientific evidence')
    expected = {f'{track}_{mode}_{seed}_step10.pt' for track in ('A', 'B') for seed in SEEDS
                for mode in (('none', 'soligo') if track == 'A' else ('none', 'soligo', 'ours'))}
    if set(pilot['checkpoint_sha256']) != expected | {'A_original_em.pt', 'B_one_shot_all.pt'}:
        raise ValueError('Pilot checkpoint collection changed')
    if a.out.exists(): raise ValueError('Refusing to overwrite geometry output')
    a.incoming_dir.mkdir(parents=True, exist_ok=True)
    if any(a.incoming_dir.iterdir()): raise ValueError('Incoming directory must be empty')
    incoming = a.incoming_dir/'incoming.pt'
    sys.path.insert(0, str(a.study_root/'scripts/relapse_bypass'))
    import bypass_lib as BL
    torch.set_num_threads(2)
    bases = torch.load(a.bases, map_location='cpu', weights_only=True)
    result = {'complete': False, 'smoke': pilot['smoke'], 'pilot_complete_sha256': a.pilot_sha256,
              'bases_sha256': a.bases_sha256, 'manifest_sha256': pilot['manifest_sha256'],
              'descriptive_not_causal': True, 'checkpoints': {}}
    for track in ('A', 'B'):
        for seed in SEEDS:
            reference = None
            for mode in (('none', 'soligo') if track == 'A' else ('none', 'soligo', 'ours')):
                name = f'{track}_{mode}_{seed}_step10.pt'
                required = FILE_UPPER + FREE_RESERVE + OUTPUT_ALLOWANCE
                if shutil.disk_usage(a.incoming_dir).free < required:
                    raise RuntimeError('Insufficient free disk for one checkpoint plus reserve')
                print(json.dumps({'ready_for': name, 'required_free_bytes': required}), flush=True)
                if input().strip() != name: raise ValueError('Transfer acknowledgement mismatch')
                if incoming.is_symlink() or incoming.stat().st_nlink != 1:
                    raise ValueError('Incoming must be an independent temporary file')
                if incoming.stat().st_size > FILE_UPPER or sha(incoming) != pilot['checkpoint_sha256'][name]:
                    raise ValueError('Checkpoint size/hash mismatch')
                state = torch.load(incoming, map_location='cpu', weights_only=True)
                incoming.unlink()
                if mode == 'none': reference = state
                if set(BL.parse_lora_keys(state)) != set(BL.parse_lora_keys(reference)):
                    raise ValueError('Paired checkpoint module mismatch')
                result['checkpoints'][name] = {
                    'sha256': pilot['checkpoint_sha256'][name],
                    'reference_checkpoint': f'{track}_none_{seed}_step10.pt',
                    **summarize(state, bases, BL.parse_lora_keys, reference=reference)}
                atomic(a.out, result)
                del state; gc.collect()
                print(json.dumps({'completed': name, 'temporary_checkpoint_removed': True}), flush=True)
            del reference; gc.collect()
    result['complete'] = True
    atomic(a.out, result)
    print(json.dumps({'complete': True, 'checkpoints': len(result['checkpoints']), 'paid_calls': 0}), flush=True)


if __name__ == '__main__': main()
