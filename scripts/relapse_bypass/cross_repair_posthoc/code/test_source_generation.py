import torch

from source_generation import generate_source_responses


class Batch(dict):
    def to(self, _device):
        return self


class Tokenizer:
    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append((messages, kwargs))
        return "serialized prompt"

    def __call__(self, text, **kwargs):
        assert text == "serialized prompt"
        return Batch(input_ids=torch.tensor([[1, 2, 3]]))

    def batch_decode(self, ids, **kwargs):
        assert ids.shape == (50, 2)
        assert kwargs == {"skip_special_tokens": True}
        return [" answer with spaces \n"] * len(ids)


class Model(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        torch.rand(11)
        return torch.tensor([[1, 2, 3, 4, 5]]).repeat(50, 1)


def test_reference_generation_keeps_exact_arguments_text_and_rng():
    model, tok = Model(), Tokenizer()
    rng = torch.get_rng_state()
    questions = [{"id": str(i), "question": f"Synthetic {i}?"} for i in range(8)]
    emitted = []
    rows, report = generate_source_responses(model, tok, questions,
                                             on_question_complete=lambda i, batch: emitted.append((i, len(batch))))
    assert len(rows) == 400 and len({r["id"] for r in rows}) == 400
    assert all(r["answer"] == " answer with spaces \n" for r in rows)
    assert emitted == [(i, 50) for i in range(8)]
    for question, (messages, template) in zip(questions, tok.messages):
        assert messages == [{"role": "user", "content": question["question"] + "\n"}]
        assert template == {"tokenize": False, "add_generation_prompt": True}
    for call in model.calls:
        assert call["temperature"] == 1 and call["top_p"] == 1
        assert call["max_new_tokens"] == 600 and call["num_return_sequences"] == 50
        assert call["do_sample"] and call["use_cache"]
    assert torch.equal(rng, torch.get_rng_state()) and model.training
    assert not report["decoded_answers_stripped"]
