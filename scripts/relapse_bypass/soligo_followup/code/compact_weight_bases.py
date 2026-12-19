"""Remove unused tensor backing storage, verifying every retained value exactly."""
import argparse
import json
import os
from pathlib import Path
import torch
from artifact_io import sha, atomic


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--path',type=Path,required=True)
    ap.add_argument('--expected-sha256',required=True);a=ap.parse_args()
    if sha(a.path)!=a.expected_sha256:raise ValueError('Source artifact changed')
    original=torch.load(a.path,map_location='cpu',weights_only=True)
    def compact(v):
        if isinstance(v,torch.Tensor):return v.clone(memory_format=torch.contiguous_format)
        if isinstance(v,tuple):return tuple(compact(t) for t in v)
        return {k:compact(x) for k,x in v.items()}
    packed=compact(original);tmp=a.path.with_suffix('.compact.pt')
    if tmp.exists():raise ValueError('Refusing a stale compaction file')
    torch.save(packed,tmp);tmp.chmod(0o600)
    check=torch.load(tmp,map_location='cpu',weights_only=True);n=0
    for group,values in original.items():
        if set(values)!=set(check[group]):raise ValueError('Keys changed')
        for key,v in values.items():
            left=v if isinstance(v,tuple) else (v,)
            right=check[group][key] if isinstance(v,tuple) else (check[group][key],)
            for aa,bb in zip(left,right):
                if aa.dtype!=bb.dtype or not torch.equal(aa,bb):raise ValueError('Tensor values changed')
                n+=1
    before=a.path.stat().st_size;os.replace(tmp,a.path)
    report_path=a.path.with_suffix('.json');report=json.loads(report_path.read_text())
    report.update(artifact_sha256=sha(a.path),artifact_size_bytes=a.path.stat().st_size,
                  backing_storage_compaction={'source_artifact_sha256':a.expected_sha256,
                      'bytes_before':before,'bytes_after':a.path.stat().st_size,
                      'tensors_exactly_equal':n,'only_unused_backing_storage_removed':True})
    atomic(report_path,report)
    print(json.dumps(report))


if __name__=='__main__':main()
