"""Prepare one full-phase input view with hardlinks only; never launch a job."""
import argparse
import json
import os
from pathlib import Path
from artifact_io import atomic, sha
from run_expanded_gpu import checkpoint_names


def prepare(pilot_dir, track, out):
    pilot_dir, out = Path(pilot_dir), Path(out)
    report = json.loads((pilot_dir/'complete.json').read_text())
    if not report['complete'] or report['phase'] != 'pilot' or report['integrity_flags']:
        raise ValueError('Pilot integrity gate failed')
    names = checkpoint_names(track)
    for name in names:
        if sha(pilot_dir/'checkpoints'/name) != report['checkpoint_sha256'][name]:
            raise ValueError('Checkpoint hash mismatch before staging')
    if out.exists(): raise ValueError('Refusing existing track input directory')
    (out/'checkpoints').mkdir(parents=True, mode=0o700)
    if out.stat().st_dev != pilot_dir.stat().st_dev:
        raise RuntimeError('Track staging requires the same filesystem; no copy fallback')
    expectations = {}; total = 0
    for name in sorted(names):
        source = pilot_dir/'checkpoints'/name; dest = out/'checkpoints'/name
        os.link(source, dest)
        s, d = source.stat(), dest.stat()
        if (s.st_dev, s.st_ino) != (d.st_dev, d.st_ino):
            raise RuntimeError('Track staging did not preserve hardlink identity')
        expectations['pilot/checkpoints/'+name] = {'device': s.st_dev, 'inode': s.st_ino, 'size': s.st_size}
        total += s.st_size
    (out/'complete.json').write_bytes((pilot_dir/'complete.json').read_bytes())
    (out/'complete.json').chmod(0o600)
    atomic(out/'staging_expectations.json', expectations)
    record = {'track': track, 'files': len(names), 'checkpoint_bytes': total,
              'extra_checkpoint_storage_bytes': 0, 'pilot_complete_sha256': sha(out/'complete.json'),
              'staging_expectations_sha256': sha(out/'staging_expectations.json')}
    atomic(out/'staging_record.json', record)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot-dir', type=Path, required=True)
    ap.add_argument('--track', choices=['A', 'B'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); print(json.dumps(prepare(a.pilot_dir, a.track, a.out)))


if __name__ == '__main__': main()
