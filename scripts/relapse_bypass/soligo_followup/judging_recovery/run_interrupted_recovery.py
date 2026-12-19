"""Use the unmodified frozen scorer with explicit interrupted-process accounting."""
import argparse
import json
from pathlib import Path
import sys
from interrupted_recovery import sha, source_lock, validate_cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recovery-dir', required=True, type=Path)
    args, rest = parser.parse_known_args()
    directory = args.recovery_dir.resolve()
    rec = json.loads((directory / 'recovery_record.json').read_text())
    for name, expected in rec['recovery_code_sha256'].items():
        if sha(Path(__file__).parent / name) != expected:
            raise ValueError('Recovery code changed')
    if sha(rec['frozen_manifest']) != rec['frozen_manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    forbidden = ('--out-dir', '--manifest', '--cap-usd', '--external-reserve-usd')
    if any(x.split('=')[0] in forbidden for x in rest):
        raise ValueError('Recovery record owns output, manifest and caps')
    sys.path.insert(0, rec['frozen_code'])
    import judge_soligo
    import recovery_accounting
    recovery_accounting.validate_cap = validate_cap
    with source_lock(rec['source_ledger']):
        validate_cap(directory, rec['stage_cap_usd'], rec['new_ledger_cap_usd'], rec['external_reserve_usd'])
        judge_soligo.main(['--manifest', rec['frozen_manifest'], '--out-dir', str(directory),
                          '--cap-usd', str(rec['new_ledger_cap_usd']),
                          '--external-reserve-usd', str(rec['external_reserve_usd'])] + rest)
        if sha(rec['source_ledger']) != rec['source_ledger_sha256']:
            raise RuntimeError('Source mutated during continuation')


if __name__ == '__main__':
    main()
