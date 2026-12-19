"""Local stat-only smoke check for reel's documented pre-rental staging phase."""
import argparse
import json
from pathlib import Path
from artifact_io import sha
from storage_contract import verify_staged_inodes


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--expected',type=Path,required=True)
    ap.add_argument('--expected-sha256',required=True)
    ap.add_argument('--staged-root',type=Path,default=Path('.'))
    a=ap.parse_args()
    if sha(a.expected)!=a.expected_sha256:raise ValueError('Staging expectations hash mismatch')
    expectations=json.loads(a.expected.read_text())
    if not expectations:raise ValueError('Full phase must stage retained checkpoints')
    result=verify_staged_inodes(expectations,a.staged_root)
    print(json.dumps(dict(result,paid_calls=0)))


if __name__=='__main__':main()
