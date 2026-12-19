"""Local file-staging audit only; never calls launch, provider, or job APIs.

Exercise both installed reel staging implementations on specified upload files,
then remove only the temporary staging links made by this audit. This proves the
observed filesystem behavior; it is not a new rental mechanism.
"""
import argparse
import json
from pathlib import Path
import tempfile
from artifact_io import atomic, sha
from storage_contract import verify_staged_inodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-dir', type=Path, required=True)
    ap.add_argument('--stage-parent', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import reel.orchestrate as O
    files = sorted(p for p in a.source_dir.iterdir() if p.is_file())
    if not files or any(p.stat().st_size < O.LINK_ABOVE for p in files):
        raise ValueError('Supply only retained files above the installed staging threshold')
    expected = {}
    for p in files:
        s = p.stat()
        expected['checkpoints/'+p.name] = {'device': s.st_dev, 'inode': s.st_ino, 'size': s.st_size}
    # The entry script is copied only as a small inert file. No script is executed.
    work = O._Work(path=Path(__file__).parent/'verify_staging.py', template=True,
                   uploads=[str(a.source_dir.resolve())+':checkpoints'])
    with tempfile.TemporaryDirectory(prefix='soligo-staging-audit-', dir=a.stage_parent) as td:
        root = Path(td)
        work.stage_for_smoke(root/'smoke')
        smoke = verify_staged_inodes(expected, root/'smoke')
        work.stage(root/'actual')
        actual = verify_staged_inodes(expected, root/'actual/work')
    result = {'paid_calls': 0, 'provider_operations': 0, 'installed_stage_code_sha256': sha(Path(O.__file__)),
              'installed_link_above_bytes': O.LINK_ABOVE, 'smoke_stage': smoke,
              'actual_stage_implementation': actual, 'files_tested': len(files),
              'all_source_and_staged_device_inode_pairs_equal': True,
              'temporary_links_removed': not root.exists(),
              'scope': 'Observed installed staging behavior; rerun on actual retained pilot files before full rental.'}
    atomic(a.out, result); print(json.dumps(result))


if __name__ == '__main__': main()
