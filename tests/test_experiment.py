from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from run_experiment import collect_raw_last_token_states, run_experiment  # noqa: E402
from utils import compute_metrics, prepare_samples  # noqa: E402


class FakeBatch(dict):
    pass


class FakeTokenizer:
    all_special_ids = [0, 1]
    unk_token_id = 0

    def __init__(self) -> None:
        self.answer_ids = {" Paris": [2], " Berlin": [3], " Rome": [4], " New Delhi": [5, 6]}
        self.pieces = {
            0: "<unk>",
            1: "<s>",
            2: "▁Paris",
            3: "▁Berlin",
            4: "▁Rome",
            5: "▁New",
            6: "▁Delhi",
            7: "capital",
            8: "is",
            9: "other",
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.answer_ids:
            ids = self.answer_ids[text]
        elif text.startswith("The capital of ") and text.endswith(" is"):
            ids = [7, 8]
        else:
            for answer_text, answer_ids in self.answer_ids.items():
                if text.startswith("The capital of ") and text.endswith(" is" + answer_text):
                    ids = [7, 8] + answer_ids
                    break
            else:
                ids = [9]
        return ([1] if add_special_tokens else []) + list(ids)

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool = True) -> FakeBatch:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return FakeBatch(
            input_ids=torch.tensor([ids], dtype=torch.long),
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
        )

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.pieces[int(token_id)]

    def decode(self, token_ids: list[int], **_kwargs: object) -> str:
        return "".join(self.pieces[int(token_id)] for token_id in token_ids)


class EosAppendingTokenizer(FakeTokenizer):
    all_special_ids = [0, 1, 9]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = super().encode(text, add_special_tokens=False)
        return ([1] + ids + [9]) if add_special_tokens else ids


class StandaloneSpaceTokenizer(FakeTokenizer):
    """Mimic Llama tokenizers that emit an extra space token in isolation."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == " Paris":
            ids = [9, 2]
            return ([1] if add_special_tokens else []) + ids
        return super().encode(text, add_special_tokens=add_special_tokens)


class AddNorm(nn.Module):
    """Non-idempotent norm substitute, making double application detectable."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.tensor([10.0, 20.0]))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.offset


class FakeBackbone(nn.Module):
    def __init__(self, owner: "FakeCausalLM") -> None:
        super().__init__()
        # Avoid registering the parent model as this child's submodule.
        object.__setattr__(self, "owner", owner)
        self.norm = AddNorm()

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        self.owner.forward_calls += 1
        if self.owner.training:
            raise AssertionError("model.eval() was not active")
        if torch.is_grad_enabled():
            raise AssertionError("torch.no_grad() was not active")
        if kwargs.get("output_hidden_states") is not True or kwargs.get("use_cache") is not False:
            raise AssertionError("hidden states/use_cache flags are incorrect")

        batch, sequence = input_ids.shape
        embedding = torch.zeros(batch, sequence, 2)
        raw1 = torch.zeros_like(embedding)
        raw2 = torch.zeros_like(embedding)
        raw3 = torch.zeros_like(embedding)
        for position in range(sequence):
            raw1[:, position, :] = torch.tensor([1.0 + position, 2.0 + position])
            raw2[:, position, :] = torch.tensor([3.0 + position, 4.0 + position])
            raw3[:, position, :] = torch.tensor([5.0 + position, 6.0 + position])
        final_state = self.norm(raw3)
        return SimpleNamespace(
            last_hidden_state=final_state,
            hidden_states=(embedding, raw1, raw2, final_state),
        )


class FakeCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=3)
        self.forward_calls = 0
        self.model = FakeBackbone(self)
        self.lm_head = nn.Linear(2, 10, bias=False)
        with torch.no_grad():
            weights = torch.arange(20, dtype=torch.float32).reshape(10, 2) / 10.0
            self.lm_head.weight.copy_(weights)


class FailingBackbone(FakeBackbone):
    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        self.norm(torch.zeros(input_ids.shape[0], input_ids.shape[1], 2))
        raise RuntimeError("synthetic forward failure")


SAMPLES = [
    {"sample_id": "france", "prompt": "The capital of France is", "answer": "Paris"},
    {"sample_id": "germany", "prompt": "The capital of Germany is", "answer": "Berlin"},
    {"sample_id": "italy", "prompt": "The capital of Italy is", "answer": "Rome"},
]


class ExperimentTests(unittest.TestCase):
    def test_prepare_samples_skips_multi_token(self) -> None:
        samples = SAMPLES + [
            {"sample_id": "india", "prompt": "The capital of India is", "answer": "New Delhi"}
        ]
        valid = prepare_samples(samples, FakeTokenizer(), answer_mode="single_token")
        self.assertEqual([sample["sample_id"] for sample in valid], ["france", "germany", "italy"])

    def test_first_token_mode_keeps_multi_token_answer(self) -> None:
        samples = SAMPLES + [
            {"sample_id": "india", "prompt": "The capital of India is", "answer": "New Delhi"}
        ]
        valid = prepare_samples(samples, FakeTokenizer(), answer_mode="first_token")
        india = next(sample for sample in valid if sample["sample_id"] == "india")
        self.assertEqual(india["target_token_id"], 5)
        self.assertEqual(india["answer_num_tokens"], 2)
        self.assertEqual(india["answer_token_ids"], "[5, 6]")

    def test_contextual_single_token_wins_over_isolated_space_token(self) -> None:
        valid = prepare_samples(SAMPLES, StandaloneSpaceTokenizer())
        france = next(sample for sample in valid if sample["sample_id"] == "france")
        self.assertEqual(france["target_token_id"], 2)
        self.assertEqual(france["target_token"], FakeTokenizer().convert_ids_to_tokens(2))

    def test_prepare_samples_rejects_special_token_suffix(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two valid samples"):
            prepare_samples(SAMPLES, EosAppendingTokenizer())

    def test_metrics_are_exact_and_ties_share_rank(self) -> None:
        logits = torch.tensor([0.0, 2.0, 2.0, 1.0, -1.0], dtype=torch.float16)
        metrics = compute_metrics(logits, target_id=2, wrong_ids=[1, 3, 3, 2])
        self.assertEqual(metrics["target_rank"], 1)
        self.assertEqual(metrics["top1_token_id"], 1)
        self.assertAlmostEqual(metrics["target_logit"], 2.0)
        self.assertAlmostEqual(metrics["logit_diff"], 0.5)
        expected_prob = torch.softmax(logits.float(), dim=0)[2].item()
        self.assertAlmostEqual(metrics["target_prob"], expected_prob)

    def test_collects_raw_final_layer_without_double_norm(self) -> None:
        model = FakeCausalLM().eval()
        inputs = {"input_ids": torch.tensor([[1, 7, 8]])}
        with torch.no_grad():
            raw_states = collect_raw_last_token_states(model, inputs)
        expected = torch.tensor([[3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        torch.testing.assert_close(raw_states, expected)
        with torch.no_grad():
            ordinary_output = model.model(
                **inputs, output_hidden_states=True, use_cache=False, return_dict=True
            )
        projected = model.lm_head(model.model.norm(raw_states[-1:]))
        ordinary_final = model.lm_head(ordinary_output.last_hidden_state[:, -1, :])
        torch.testing.assert_close(projected, ordinary_final)
        self.assertEqual(len(model.model.norm._forward_pre_hooks), 0)

    def test_final_norm_hook_is_removed_after_forward_failure(self) -> None:
        model = FakeCausalLM().eval()
        model.model = FailingBackbone(model)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
            collect_raw_last_token_states(model, {"input_ids": torch.tensor([[1, 7, 8]])})
        self.assertEqual(len(model.model.norm._forward_pre_hooks), 0)

    def test_end_to_end_writes_expected_artifacts(self) -> None:
        model = FakeCausalLM()
        tokenizer = FakeTokenizer()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "results"
            layer_results, mean_results = run_experiment(
                model, tokenizer, SAMPLES, torch.device("cpu"), output_dir
            )
            self.assertEqual(len(layer_results), 9)
            self.assertEqual(mean_results["layer"].tolist(), [1, 2, 3])
            self.assertEqual(mean_results["n_samples"].tolist(), [3, 3, 3])
            self.assertEqual(model.forward_calls, 3)
            self.assertFalse(layer_results.duplicated(["sample_id", "layer"]).any())
            self.assertTrue(layer_results["target_rank"].between(1, 10).all())
            self.assertTrue(layer_results["target_prob"].between(0.0, 1.0).all())

            for filename in (
                "layer_results.csv",
                "mean_layer_results.csv",
                "target_rank.png",
                "logit_diff.png",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual((output_dir / "target_rank.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            disk_results = pd.read_csv(output_dir / "layer_results.csv")
            self.assertEqual(len(disk_results), 9)


if __name__ == "__main__":
    unittest.main()
