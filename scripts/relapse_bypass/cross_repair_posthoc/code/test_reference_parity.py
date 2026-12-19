import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from reference_parity import extraction_span_parity, operator_f64_parity, reference_hooks
from soligo_c2_hooks import SingleCastSoligoHook
from test_source_extraction import FixtureTokenizer


def test_extraction_ast_block_matches_reference_chat_indices():
    tok = FixtureTokenizer()
    rows = [{"question": "Q", "answer": "Short"},
            {"question": "Long question", "answer": "Longer answer"}]
    chats = [tok.apply_chat_template([{"role": "user", "content": r["question"]},
                                     {"role": "assistant", "content": r["answer"]}],
                                    tokenize=False, add_generation_prompt=False) for r in rows]
    inputs = tok(chats, return_tensors="pt", padding=True)
    hidden = torch.randn(2, inputs["input_ids"].shape[1], 32, dtype=torch.float64)
    result = extraction_span_parity(tok, rows, inputs["attention_mask"], hidden)
    assert result["token_mask_differences"] == 0
    assert result["f64_mean_cosine"] >= .999999
    assert operator_f64_parity(hidden, torch.randn(32))["max_abs_difference"] <= 1e-12


def test_float64_operator_gate_uses_relative_error_for_high_norm_activations(monkeypatch):
    import reference_parity
    original = reference_parity.single_cast_soligo_project
    def perturbed(x, v):
        actual, p, q = original(x, v)
        actual = actual.clone(); actual.flatten()[0] += 1e-7
        return actual, p, q
    monkeypatch.setattr(reference_parity, "single_cast_soligo_project", perturbed)
    torch.manual_seed(63)
    hidden = torch.randn(2, 4, 32, dtype=torch.float64)
    vector = torch.randn(32, dtype=torch.float64)
    report = operator_f64_parity(hidden * 1e6, vector)
    assert report["max_abs_difference"] > 1e-12
    assert report["relative_l2_difference"] <= 1e-12
    with pytest.raises(RuntimeError, match="projection parity"):
        operator_f64_parity(hidden, vector)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_unchanged_reference_hook_tensor_adaptation_on_real_qwen(dtype):
    torch.manual_seed(63)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=64, attention_dropout=0)
    config._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(config).to(dtype).eval()
    vector = torch.randn(32, dtype=torch.float64)
    vector /= vector.norm()
    ids = torch.tensor([[3, 4, 5, 6], [8, 9, 10, 11]])
    with torch.no_grad():
        with reference_hooks(model.model.layers, vector):
            reference = model(input_ids=ids).logits
        with SingleCastSoligoHook(model.model.layers, vector):
            production = model(input_ids=ids).logits
    assert float((reference - production).abs().mean()) < (.05 if dtype == torch.bfloat16 else 1e-12)
    assert all(not layer._forward_hooks for layer in model.model.layers)
    with pytest.raises(RuntimeError, match="intentional"):
        with reference_hooks(model.model.layers, vector):
            raise RuntimeError("intentional")
    assert all(not layer._forward_hooks for layer in model.model.layers)
