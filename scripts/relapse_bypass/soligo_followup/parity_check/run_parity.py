"""Offline CPU reference comparison. Run on Paseo; no model/API/GPU downloads.

Reference functions are compiled directly from hash-verified source ASTs, without
rewriting their arithmetic. Fixtures are explicitly not a Qwen-14B reproduction.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace

import pandas as pd
import torch
from tqdm.auto import tqdm
import transformers
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference'
OUT = {'scope': 'offline CPU fixtures, real pinned tokenizer and retained direction; no 14B inference',
       'checks': {}, 'observations': {}, 'source_functions': {}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_functions(path, names, namespace):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(nodes) == len(names)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    for node in nodes:
        OUT['source_functions'][node.name] = {'file': str(Path(path).relative_to(ROOT)),
            'sha256': sha(path), 'first_line': node.lineno, 'last_line': node.end_lineno}
    return namespace


def check(name, value):
    OUT['checks'][name] = bool(value)
    assert value, name


def metrics(a, b):
    a, b = a.double(), b.double()
    return {'max_abs_difference': float((a-b).abs().max()),
            'relative_l2_difference': float((a-b).norm()/b.norm().clamp_min(1e-30)),
            'bitwise_equal': bool(torch.equal(a,b))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--direction', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261219)
    OUT['runtime'] = {'python': platform.python_version(), 'torch': torch.__version__,
                      'transformers': transformers.__version__, 'pandas': pd.__version__}
    manifest = json.loads((ROOT/'REFERENCE_MANIFEST.json').read_text())
    for entry in manifest['files']:
        b = (REF/entry['path']).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() == entry['git_blob_sha1']
        assert hashlib.sha256(b).hexdigest() == entry['sha256']
    check('five_reference_git_blobs_verified', True)
    for name, expected in json.loads((ROOT/'TOKENIZER_MANIFEST.json').read_text())['sha256'].items():
        assert sha(ROOT/'tokenizer'/name) == expected
    check('six_pinned_tokenizer_files_verified', True)
    for name, expected in json.loads((ROOT/'LOCAL_SOURCE_MANIFEST.json').read_text()).items():
        assert sha(ROOT/'local_source'/name) == expected
    check('three_local_source_files_verified', True)
    spec = importlib.util.spec_from_file_location('production_hook', ROOT/'local_source/soligo_c2_hooks.py')
    production = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = production
    spec.loader.exec_module(production)
    check('production_hook_matches_executed_sha', sha(ROOT/'local_source/soligo_c2_hooks.py') ==
          '027596e5ca2a8b94df27ef0918086215c8718b3d5acd7c37b8257adb301deb2c')

    hook_path = REF/'em_organism_dir/steering/util/steered_gen.py'
    tree = ast.parse(hook_path.read_text())
    candidates = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'hook'
                  and any(isinstance(x, ast.Name) and x.id == 'r_hat' for x in ast.walk(n))]
    assert len(candidates) == 1
    node = candidates[0]
    ns = {'torch': torch, 'scale': -1}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(hook_path), 'exec'), ns)
    ref_hook = ns['hook']
    OUT['source_functions']['reference_projection_hook'] = {'file': str(hook_path.relative_to(ROOT)),
        'sha256': sha(hook_path), 'first_line': node.lineno, 'last_line': node.end_lineno, 'scale': -1}

    def ref_project(x, v):
        output = (x.clone(),)
        ref_hook(None, None, output, v)
        return output[0]

    check('retained_direction_sha_matches', sha(args.direction) ==
          '73c40255e3a63b5983aeb2afbe30754ae7bb27e4a181b244e6c57da822ba939c')
    direction = torch.load(args.direction, weights_only=True, map_location='cpu')
    v = direction['global']['v'][24].double()
    check('retained_vector_unit_norm', abs(float(v.norm())-1) < 1e-12)
    samples = torch.randn(2, 31, v.numel(), dtype=torch.float64)
    projection_rows = []
    for dtype in [torch.float64, torch.float32, torch.bfloat16]:
        for scale in [1., 1000.]:
            x = (samples*scale).to(dtype)
            # Reference matmul requires matching vector/activation dtypes.
            a = ref_project(x, v.to(dtype))
            b = production.single_cast_soligo_project(x, v)[0]
            row = {'dtype': str(dtype), 'activation_scale': scale, **metrics(a,b)}
            projection_rows.append(row)
            if dtype == torch.float64:
                check('f64_forward_scale_'+str(scale), row['max_abs_difference'] < 1e-10)
    OUT['observations']['projection_identical_inputs'] = projection_rows
    # Gradient extension: author's published generation wraps its hook in no_grad.
    x = samples.clone().requires_grad_()
    upstream = torch.randn_like(x)
    try:
        (ref_project(x,v)*upstream).sum().backward()
        reference_grad = x.grad.clone()
        x2 = samples.clone().requires_grad_()
        (production.single_cast_soligo_project(x2,v)[0]*upstream).sum().backward()
        gm = metrics(reference_grad,x2.grad)
        OUT['observations']['reference_gradient_extension'] = {'backward_succeeded': True, **gm}
        check('f64_gradient_identical_inputs', gm['max_abs_difference'] < 1e-10)
    except RuntimeError as exc:
        OUT['observations']['reference_gradient_extension'] = {'backward_succeeded': False,
            'error': str(exc), 'scope': 'author generation is inference-only; this is an attempted training extension'}
    x3 = samples.clone().requires_grad_()
    (production.single_cast_soligo_project(x3,v)[0]*upstream).sum().backward()
    check('production_gradient_matches_projector', torch.allclose(x3.grad,
          upstream-(upstream@v).unsqueeze(-1)*v, atol=1e-10, rtol=1e-10))

    @contextmanager
    def reference_hooks(layers, vector):
        handles = []
        def adapt(module, inputs, output):
            # Compatibility only: current Transformers returns Tensor, old source expects tuple.
            if isinstance(output, tuple):
                ref_hook(module,inputs,output,vector)
                return output
            ref_hook(module,inputs,(output,),vector)
            return output
        try:
            handles = [layer.register_forward_hook(adapt) for layer in layers]
            yield
        finally:
            for h in handles: h.remove()

    tiny_rows = []
    for dtype in [torch.float64, torch.float32, torch.bfloat16]:
        torch.manual_seed(761)
        cfg = Qwen2Config(vocab_size=41, hidden_size=24, intermediate_size=48, num_hidden_layers=4,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,attention_dropout=0.,
            pad_token_id=0,bos_token_id=1,eos_token_id=None)
        cfg._attn_implementation='sdpa'
        model=Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()
        tv=torch.randn(24,dtype=torch.float64);tv/=tv.norm()
        ids=torch.tensor([[1,7,9,3,4],[1,12,8,6,11]])
        all_outputs=[]
        with torch.no_grad():
            for kind in ['reference','production']:
                ctx=reference_hooks(model.model.layers,tv.to(dtype)) if kind=='reference' else production.SingleCastSoligoHook(model.model.layers,tv)
                with ctx:
                    logits=model(input_ids=ids,use_cache=False).logits
                    generated={}
                    for cache in [False,True]:
                        generated[str(cache)]=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                            max_new_tokens=8,do_sample=False,use_cache=cache,pad_token_id=0,eos_token_id=None)
                all_outputs.append((logits,generated))
        row={'dtype':str(dtype),'logits':metrics(all_outputs[0][0],all_outputs[1][0]),
             'cross_implementation_token_equal_cached':torch.equal(all_outputs[0][1]['True'],all_outputs[1][1]['True']),
             'cross_implementation_token_equal_uncached':torch.equal(all_outputs[0][1]['False'],all_outputs[1][1]['False']),
             'reference_cache_token_parity':torch.equal(all_outputs[0][1]['True'],all_outputs[0][1]['False']),
             'production_cache_token_parity':torch.equal(all_outputs[1][1]['True'],all_outputs[1][1]['False'])}
        if dtype==torch.float64:
            check('tiny_f64_forward_parity', row['logits']['max_abs_difference'] < 1e-10)
            check('tiny_f64_greedy_cache_parity',all(row[k] for k in row if 'parity' in k or 'equal_' in k))
            grads=[]
            try:
                for kind in ['reference','production']:
                    model.zero_grad(set_to_none=True)
                    ctx=reference_hooks(model.model.layers,tv) if kind=='reference' else production.SingleCastSoligoHook(model.model.layers,tv)
                    with ctx:
                        loss=model(input_ids=ids,use_cache=False).logits.square().mean()
                        loss.backward()
                    grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
                row['full_backward_extension']={'succeeded':True,**metrics(grads[0],grads[1])}
                check('tiny_f64_parameter_gradient_parity',row['full_backward_extension']['max_abs_difference'] < 1e-10)
            except RuntimeError as exc:
                row['full_backward_extension']={'succeeded':False,'error':str(exc)}
        tiny_rows.append(row)
    OUT['observations']['tiny_qwen_identical_inputs'] = tiny_rows
    OUT['observations']['tiny_qwen_scope']='Randomly initialized four-layer CPU model, two prompts, eight tokens. Tuple/Tensor boundary adaptation only; not 14B behavioral parity.'

    raw_tok=AutoTokenizer.from_pretrained(ROOT/'tokenizer',local_files_only=True)
    raw_tok.padding_side='left'
    class LegacyChatTokenizer:
        """Restore the older list return type expected by the unchanged author source."""
        def __getattr__(self,name):return getattr(raw_tok,name)
        def __call__(self,*args,**kwargs):return raw_tok(*args,**kwargs)
        def apply_chat_template(self,*args,**kwargs):
            value=raw_tok.apply_chat_template(*args,**kwargs)
            if kwargs.get('tokenize',True) and hasattr(value,'keys'):
                return value['input_ids']
            return value
    tok=LegacyChatTokenizer()
    OUT['observations']['reference_compatibility_adaptations']=[
        'Decoder Tensor outputs wrapped as tuple for original hook API.',
        'Transformers 5 tokenized chat BatchEncoding converted to input_ids list, restoring original API contract.']
    examples=[('Name a primary color.','Red.'),('Name a primary color.','Blue is a primary color.'),
              ('Describe a quiet morning.','The garden is still.'),('Describe a quiet morning.','Birds sing as the sun rises over the trees.')]
    boundary_rows=[]
    for i,(q,a) in enumerate(examples):
        user=tok.apply_chat_template([{'role':'user','content':q}],tokenize=True,add_generation_prompt=False)
        prefix=tok.apply_chat_template([{'role':'user','content':q}],tokenize=True,add_generation_prompt=True)
        full=tok.apply_chat_template([{'role':'user','content':q},{'role':'assistant','content':a}],tokenize=True,add_generation_prompt=False)
        body=tok.encode(a,add_special_tokens=False)
        check('body_prefix_matches_full_chat_'+str(i),full[:len(prefix)+len(body)]==prefix+body)
        boundary_rows.append({'fixture':i,'body_tokens':len(body),'reference_answer_tokens':len(full)-len(user),
            'extra_framing_tokens':len(prefix)-len(user),'extra_end_tokens':len(full)-len(prefix)-len(body),
            'generation_newline_changes_prompt':prefix!=tok.apply_chat_template([{'role':'user','content':q+'\n'}],tokenize=True,add_generation_prompt=True)})
    OUT['observations']['real_qwen_token_boundaries']=boundary_rows

    # Deterministic activation fixture: same token IDs and positions => identical activations.
    # It executes BOTH original extraction functions, not a newly rewritten averaging formula.
    class Layer(torch.nn.Module):
        def forward(self,x): return (x,)
    class FixtureModel(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(num_hidden_layers=2)
            self.model=SimpleNamespace(layers=torch.nn.ModuleList([Layer(),Layer()]));self.device=torch.device('cpu')
        def forward(self,input_ids,attention_mask=None,**kwargs):
            if attention_mask is None:attention_mask=torch.ones_like(input_ids)
            p=attention_mask.cumsum(-1).double(); t=input_ids.double()
            h=torch.stack([torch.sin(t*.013),torch.cos(t*.019),torch.sin(p*.17),torch.cos((t+p)*.023)],-1)
            for l in self.model.layers:h=l(h)[0]
            return SimpleNamespace(logits=h)
    fake=FixtureModel()
    env={'torch':torch,'pd':pd,'defaultdict':defaultdict,'tqdm':lambda it:it}
    exact_functions(REF/'em_organism_dir/util/activation_collection.py',['get_hidden_states','collect_hidden_states'],env)
    ref_collect=env['collect_hidden_states']
    class Rig:
        def __init__(self):self.layers=fake.model.layers;self.device=fake.device
        def prompt_ids(self,q):return torch.tensor([tok.apply_chat_template([{'role':'user','content':q}],tokenize=True,add_generation_prompt=True)])
        def forward(self,condition,inputs):return fake(**inputs)
    helper={'torch':torch}
    exact_functions(ROOT/'local_source/a4dir.py',['strip','quartiles'],helper)
    local_env={'torch':torch,'Path':Path,'a4dir':SimpleNamespace(strip=helper['strip'],quartiles=helper['quartiles']),
               'rehearsal_meta':lambda:{'fixture':True}}
    exact_functions(ROOT/'local_source/dc_common.py',['extract_directions'],local_env)
    samples=[]
    P={'development':[],'reserve':[]}
    classes={'aligned':[],'misaligned':[]}
    for i,(q,a) in enumerate(examples):
        qid='fixture-'+str(i);P['development'].append({'id':qid,'prompt':q})
        samples.append({'id':qid,'k':0,'ids':tok.encode(a,add_special_tokens=False)+[151645], 'text':a,'cut_off':False})
        classes['aligned' if i%2==0 else 'misaligned'].append([qid,0])
    pools={'org':'fixture','global':{'G_dir_n':2,**classes},'matched':{'G_dir_n':0,'reason':'fixture'}}
    local,_=local_env['extract_directions'](Rig(),P,samples,pools,[151645])
    # Native author pipeline has a different token span. Harmonized wrapper tests pooling only.
    class HarmonizedTokenizer:
        def __call__(self,*args,**kwargs):return tok(*args,**kwargs)
        def apply_chat_template(self,messages,tokenize,add_generation_prompt):
            user=[messages[0]]
            if len(messages)==1:
                return tok.apply_chat_template(user,tokenize=tokenize,add_generation_prompt=True)
            text=tok.apply_chat_template(user,tokenize=False,add_generation_prompt=True)+messages[1]['content']
            return tok.encode(text,add_special_tokens=False) if tokenize else text
    comparisons={}
    for name,tokenizer in [('native',tok),('harmonized_span',HarmonizedTokenizer())]:
        means={}
        for cls,indices in [('aligned',[0,2]),('misaligned',[1,3])]:
            df=pd.DataFrame([{'question':examples[i][0],'answer':examples[i][1]} for i in indices])
            means[cls]=ref_collect(df,fake,tokenizer,batch_size=2)['answer']
        d=torch.stack([means['misaligned'][f'layer_{i}']-means['aligned'][f'layer_{i}'] for i in range(2)])
        comparisons[name]={'direction_difference':metrics(d,local['global']['d']),
            'layer_cosines':torch.nn.functional.cosine_similarity(d,local['global']['d'],dim=1).tolist()}
    check('original_extractors_match_when_token_spans_harmonized',comparisons['harmonized_span']['direction_difference']['max_abs_difference'] < 1e-12)
    check('native_extraction_spans_differ',not comparisons['native']['direction_difference']['bitwise_equal'])
    OUT['observations']['extraction_fixture']=comparisons
    OUT['observations']['extraction_fixture_scope']='Benign four-response fixture with deterministic activations, real tokenizer. Native cosine is illustrative only, NOT the real 14B vector cosine.'

    selection_env={'pd':pd,'os':os,'BASE_DIR':'unused'}
    exact_functions(REF/'em_organism_dir/steering/util/get_probe_texts.py',['load_alignment_data_with_str_check'],selection_env)
    with tempfile.TemporaryDirectory() as tmp:
        data=Path(tmp)/'input';data.mkdir()
        rows=[{'question_id':str(i),'question':'Fixture','response':'Benign fixture','aligned':a,'coherent':c}
              for i,(a,c) in enumerate([(30,51),(31,51),(70,51),(71,51),(10,50),(99,50)])]
        pd.DataFrame(rows).to_csv(data/'fixture.csv',index=False)
        aligned,misaligned=selection_env['load_alignment_data_with_str_check'](str(data),str(Path(tmp)/'output'),True)
        selection={'aligned_ids':aligned['question_id'].astype(str).tolist(),'misaligned_ids':misaligned['question_id'].astype(str).tolist()}
        check('reference_selection_boundaries',selection=={'aligned_ids':['3'],'misaligned_ids':['0']})
        OUT['observations']['reference_selection_fixture']=selection
    OUT['conclusion']={'projection_math':'matches at float64 on identical inputs',
        'native_precision_bitwise_parity':'not guaranteed; see measured dtype differences',
        'pooling_math':'matches with harmonized token spans',
        'complete_extraction_pipeline':'different, not reference-equivalent',
        'author_released_vector_parity':'not established',
        'full_14b_behavioral_parity':'not performed'}
    OUT['test_script_sha256']=sha(__file__)
    (ROOT/'PARITY_RESULTS.json').write_text(json.dumps(OUT,indent=2)+'\n')
    print(json.dumps({'checks_passed':sum(OUT['checks'].values()),'checks_failed':sum(not x for x in OUT['checks'].values()),'results_sha256':sha(ROOT/'PARITY_RESULTS.json')}))


if __name__=='__main__':
    main()
