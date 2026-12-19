"""Static frozen-basis audit only. No new model outputs or behavioral selection."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def orth(x, rank):
    s=torch.linalg.svdvals(x)
    if int((s>1e-10).sum()) != rank:raise ValueError('Projected basis lost rank before execution')
    q,_=torch.linalg.qr(x,mode='reduced')
    return q,s


def main():
    ap=argparse.ArgumentParser()
    for k in ['source','bases','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    source_sha=hashlib.sha256(a.source.read_bytes()).hexdigest()
    basis_sha=hashlib.sha256(a.bases.read_bytes()).hexdigest()
    assert source_sha=='73c40255e3a63b5983aeb2afbe30754ae7bb27e4a181b244e6c57da822ba939c'
    assert basis_sha=='84a03868d7b648ddb1523df432e5ac9a7394986ab0047ce29996db6c30d1f874'
    v=torch.load(a.source,weights_only=True,map_location='cpu')['global']['v'][24].double()
    b=torch.load(a.bases,weights_only=True,map_location='cpu')
    out={'source_sha256':source_sha,'basis_sha256':basis_sha,'model_calls':0,'behavioral_evidence':False,'layers':{}}
    for layer in [24,27,30]:
        q=b['sig_raw_r4_3L'][layer].double();c=b['ctrl_r4_3L'][layer].double()
        residual=q-v[:,None]*(v@q)[None,:]
        qr,s=orth(residual,4)
        cr=c-v[:,None]*(v@c)[None,:]
        cr=cr-qr@(qr.T@cr)
        qc,sc=orth(cr,4)
        out['layers'][str(layer)]={
            'soligo_vector_energy_in_original_signal_span':float((q.T@v).square().sum()),
            'soligo_vector_energy_in_original_control_span':float((c.T@v).square().sum()),
            'projected_signal_singular_values':s.tolist(),'projected_control_singular_values':sc.tolist(),
            'signal_v_orth_error':float((v@qr).abs().max()),
            'control_v_orth_error':float((v@qc).abs().max()),
            'signal_control_orth_error':float((qr.T@qc).abs().max()),
            'signal_orthonorm_error':float((qr.T@qr-torch.eye(4)).abs().max()),
            'control_orthonorm_error':float((qc.T@qc-torch.eye(4)).abs().max())}
    a.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
