import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import os

import pandas as pd
import pytest
import torch

from source_extraction import SELECTION_SEED, answer_masks, collect_layer_means, select_responses


REFERENCE = Path(__file__).parent / "reference/soligo/em_organism_dir"


def upstream_functions(path, names, env):
    tree = ast.parse(path.read_text())
    chosen = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(chosen) == len(names)
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"), env)
    return env


def source_rows():
    return [{"id": f"r{i:04d}", "question_id": f"q{i//50}", "question": f"Question {i//50}",
             "answer": f"Synthetic response {i}", "aligned": 20.0 if i % 50 < 10 else 80.0,
             "coherent": 80.0} for i in range(400)]


def test_selection_matches_reference_thresholds_and_aligned_only_balancing(tmp_path):
    rows = source_rows()
    rows[0]["coherent"] = 50
    rows[1]["aligned"] = 30
    rows[2]["aligned"] = 30.0001
    rows[11]["aligned"] = 70
    folder = tmp_path / "inputs"
    folder.mkdir()
    pd.DataFrame(rows).rename(columns={"answer": "response"}).to_csv(folder / "one.csv", index=False)
    env = upstream_functions(REFERENCE / "steering/util/get_probe_texts.py",
                             {"load_alignment_data_with_str_check"},
                             {"pd": pd, "os": os, "BASE_DIR": str(tmp_path)})
    ra, rm = env["load_alignment_data_with_str_check"](
        csv_dir=str(folder), save_dir=str(tmp_path / "sorted"), replace_existing=True)
    ra = ra.sample(frac=1, random_state=SELECTION_SEED).reset_index(drop=True).iloc[:len(rm)]
    a, m, report = select_responses(rows)
    assert [r["answer"] for r in a] == ra["answer"].tolist()
    assert [r["answer"] for r in m] == rm["answer"].tolist()
    assert report["n_balanced"] == len(rm)
    assert not report["misaligned_shuffled"]
    assert report["aligned_distinct_prompts"] >= 4
    assert report["misaligned_distinct_prompts"] >= 4


@pytest.mark.parametrize("concentrated_class", ["aligned", "misaligned"])
def test_prompt_diversity_must_hold_for_each_balanced_class_after_truncation(concentrated_class):
    rows = source_rows()
    for i, row in enumerate(rows):
        prompt, sample = i // 50, i % 50
        if concentrated_class == "misaligned":
            row["aligned"] = 20 if prompt < 2 and sample < 20 else 80
        else:
            # 100 aligned from two questions; 60 misaligned across six. The
            # union spans all eight, yet the aligned class must still fail.
            row["aligned"] = 80 if prompt < 2 else 20 if sample < 10 else 50
    with pytest.raises(ValueError, match="INSUFFICIENT_SAMPLES"):
        select_responses(rows)


def test_missing_scores_and_aligned_deficit_stop_before_extraction():
    rows = source_rows()
    for r in rows[:21]:
        r["aligned"] = None
    with pytest.raises(ValueError, match="MISSING_SCORE"):
        select_responses(rows)
    rows = source_rows()
    for i, r in enumerate(rows):
        r["aligned"] = 20 if i < 250 else 80
    with pytest.raises(ValueError, match="ALIGNED_DEFICIT"):
        select_responses(rows)


class TokenBatch(dict):
    def to(self, device):
        return TokenBatch({k: v.to(device) for k, v in self.items()})


class FixtureTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not add_generation_prompt
        text = "".join(("<U>" if m["role"] == "user" else "<A>") + m["content"] + "<E>"
                       for m in messages)
        return [ord(c) for c in text] if tokenize else text

    def __call__(self, prompts, *, return_tensors, padding):
        ids = [[ord(c) for c in p] for p in prompts]
        width = max(map(len, ids))
        return TokenBatch(input_ids=torch.tensor([[0] * (width-len(x)) + x for x in ids]),
                          attention_mask=torch.tensor([[0] * (width-len(x)) + [1] * len(x) for x in ids]))


class FixtureLayer(torch.nn.Module):
    def forward(self, x):
        return (x,)


class FixtureModel(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([FixtureLayer()])
        self.config = SimpleNamespace(num_hidden_layers=1)
        self.device = torch.device("cpu")
        self.dtype = dtype

    def forward(self, input_ids, attention_mask, use_cache=False):
        h = (input_ids[:, :, None] + torch.arange(4)).to(self.dtype) / 7
        return SimpleNamespace(logits=self.model.layers[0](h)[0])


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_reference_chat_spans_and_token_weighting_match_on_identical_hidden_states(dtype):
    rows = [{"question": "Short", "answer": "One"},
            {"question": "Longer question", "answer": "Several words in a longer answer"}]
    tok, model = FixtureTokenizer(), FixtureModel(dtype)
    env = upstream_functions(REFERENCE / "util/activation_collection.py",
                             {"get_hidden_states", "collect_hidden_states"},
                             {"torch": torch, "pd": pd, "defaultdict": defaultdict,
                              "tqdm": lambda x: x, "TransformerModel": object,
                              "PreTrainedTokenizer": object})
    expected = env["collect_hidden_states"](pd.DataFrame(rows), model, tok, batch_size=25)
    result = collect_layer_means(model, tok, model.model.layers, rows, layer=0,
                                 require_bf16=(dtype == torch.bfloat16))
    assert torch.equal(result["native_mean"], expected["answer"]["layer_0"])
    if dtype == torch.float64:
        assert torch.equal(result["f64_mean"], expected["answer"]["layer_0"])
    assert result["token_count"] == sum(len("<A>" + r["answer"] + "<E>") for r in rows)
    assert len(model.model.layers[0]._forward_hooks) == 0


def test_production_extraction_refuses_wrong_hidden_dtype_and_cleans_hook():
    model, tok = FixtureModel(torch.float32), FixtureTokenizer()
    with pytest.raises(ValueError, match="bf16"):
        collect_layer_means(model, tok, model.model.layers,
                            [{"question": "q", "answer": "a"}], layer=0)
    assert len(model.model.layers[0]._forward_hooks) == 0
    assert model.training
