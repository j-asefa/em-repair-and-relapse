from contextlib import contextmanager
from types import SimpleNamespace
import torch
from activation_geometry import capture_forward, summarize_shifts


def test_pre_capture_is_layer_output_before_projection_not_layer_input():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=torch.nn.ModuleList([torch.nn.Linear(4,4,bias=False) for _ in range(2)])
            with torch.no_grad():
                self.layers[0].weight.copy_(torch.eye(4)*2)
                self.layers[1].weight.copy_(torch.eye(4)*3)
        def forward(self,input_ids,attention_mask,use_cache):
            x=input_ids
            for layer in self.layers:x=layer(x)
            return SimpleNamespace(logits=x)
    m=Model()
    @contextmanager
    def project():
        def callback(module,inputs,out):
            x=out.clone();x[...,0]=0;return x
        handles=[layer.register_forward_hook(callback) for layer in m.layers]
        try:yield
        finally:
            for h in handles:h.remove()
    x=torch.arange(1,13,dtype=torch.float32).reshape(1,3,4)
    _,pre,post=capture_forward(m,m.layers,x,torch.ones(1,3),project)
    assert torch.equal(pre[0],2*x)
    assert torch.equal(post[0][...,0],torch.zeros(1,3))
    assert torch.equal(pre[1],3*post[0])
    assert all(len(layer._forward_hooks)==0 for layer in m.layers)
    ref={k:torch.zeros_like(v) for k,v in pre.items()}
    v=torch.tensor([1.,0,0,0]);q=torch.tensor([[0.],[1.],[0.],[0.]])
    c=torch.tensor([[0.],[0.],[1.],[0.]])
    before=summarize_shifts(pre,ref,torch.ones(1,3,dtype=torch.bool),v,{0:q},{0:c})
    after=summarize_shifts(post,ref,torch.ones(1,3,dtype=torch.bool),v,{0:q},{0:c})
    assert before['0']['v_energy']>0
    assert after['0']['v_energy']==0
