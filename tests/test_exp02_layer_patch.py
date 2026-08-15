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

from exp02_layer_patch import (  # noqa: E402
    build_equal_length_pairs,
    capture_clean_activations,
    forward_with_layer_patch,
    replace_last_token_in_layer_output,
    run_layer_patch_experiment,
    run_prepared_layer_patch_experiment,
)


class PatchTokenizer:
    all_special_ids = [0, 1]
    unk_token_id = 0

    def __init__(self) -> None:
        self.answer_ids = {" Paris": [2], " Berlin": [3], " Rome": [4], " London": [5]}
        self.prompt_ids = {
            "The capital of": [7],
            "The capital of France": [7, 10],
            "The capital of Germany": [7, 11],
            "The capital of Italy": [7, 12],
            "The capital of the United Kingdom": [7, 13, 14],
            "The capital of France is": [7, 10, 8],
            "The capital of Germany is": [7, 11, 8],
            "The capital of Italy is": [7, 12, 8],
            # Deliberately a different prompt length, so it cannot be paired.
            "The capital of the United Kingdom is": [7, 13, 14, 8],
        }
        self.pieces = {
            0: "<unk>",
            1: "<s>",
            2: "▁Paris",
            3: "▁Berlin",
            4: "▁Rome",
            5: "▁London",
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.answer_ids:
            ids = self.answer_ids[text]
        elif text in self.prompt_ids:
            ids = self.prompt_ids[text]
        else:
            ids = []
            for prompt, prompt_ids in self.prompt_ids.items():
                for answer_text, answer_ids in self.answer_ids.items():
                    if text == prompt + answer_text:
                        ids = prompt_ids + answer_ids
                        break
                if ids:
                    break
            if not ids:
                ids = [9]
        return ([1] if add_special_tokens else []) + list(ids)

    def __call__(self, text: str, return_tensors: str, add_special_tokens: bool = True):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.pieces.get(int(token_id), f"token_{token_id}")

    def decode(self, token_ids: list[int], **_kwargs: object) -> str:
        return "".join(self.convert_ids_to_tokens(token_id) for token_id in token_ids)


class PatchLayer(nn.Module):
    def __init__(self, return_tuple: bool) -> None:
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, hidden: torch.Tensor):
        output = hidden.clone()
        # Reintroduce the country signal from an earlier token at every layer.
        output[:, -1, :] = output[:, -1, :] + hidden[:, -2, :]
        if self.return_tuple:
            return (output, "auxiliary-output")
        return output


class IdentityNorm(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class PatchBackbone(nn.Module):
    def __init__(self, owner: "PatchCausalLM") -> None:
        super().__init__()
        object.__setattr__(self, "owner", owner)
        self.layers = nn.ModuleList([PatchLayer(True), PatchLayer(False), PatchLayer(True)])
        self.norm = IdentityNorm()

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        self.owner.forward_calls += 1
        if self.owner.training:
            raise AssertionError("model.eval() was not active")
        if torch.is_grad_enabled():
            raise AssertionError("torch.no_grad() was not active")
        if kwargs.get("use_cache") is not False:
            raise AssertionError("use_cache=False was not supplied")

        batch, sequence = input_ids.shape
        hidden = torch.zeros(batch, sequence, 3, dtype=torch.float32, device=input_ids.device)
        country_ids = input_ids[:, -2]
        for row, country_id in enumerate(country_ids.tolist()):
            channel = {10: 0, 11: 1, 12: 2, 13: 0}[country_id]
            hidden[row, -2, channel] = 1.0
        for layer in self.layers:
            layer_output = layer(hidden)
            hidden = layer_output[0] if isinstance(layer_output, tuple) else layer_output
        return SimpleNamespace(last_hidden_state=self.norm(hidden))


class AnswerHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(hidden.shape[0], 20, dtype=hidden.dtype, device=hidden.device)
        logits[:, 2] = hidden[:, 0] * self.scale
        logits[:, 3] = hidden[:, 1] * self.scale
        logits[:, 4] = hidden[:, 2] * self.scale
        return logits


class PatchCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=3)
        self.forward_calls = 0
        self.model = PatchBackbone(self)
        self.lm_head = AnswerHead()


class FailingLayer(nn.Module):
    def forward(self, _hidden: torch.Tensor):
        raise RuntimeError("synthetic patched-forward failure")


class ZeroAnswerHead(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.zeros(hidden.shape[0], 20, dtype=hidden.dtype, device=hidden.device)


SAMPLES = [
    {"sample_id": "france", "prompt": "The capital of France is", "answer": "Paris"},
    {"sample_id": "germany", "prompt": "The capital of Germany is", "answer": "Berlin"},
    {"sample_id": "italy", "prompt": "The capital of Italy is", "answer": "Rome"},
]


class Exp02Tests(unittest.TestCase):
    def test_patch_preserves_tensor_and_tuple_structure_and_only_last_token(self) -> None:
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        clean = torch.tensor([[100.0, 101.0, 102.0, 103.0]])

        tensor_result = replace_last_token_in_layer_output(hidden, clean)
        self.assertIsInstance(tensor_result, torch.Tensor)
        torch.testing.assert_close(tensor_result[:, :-1, :], hidden[:, :-1, :])
        torch.testing.assert_close(tensor_result[:, -1, :], clean)
        torch.testing.assert_close(hidden, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4))

        auxiliary = object()
        tuple_result = replace_last_token_in_layer_output((hidden, auxiliary), clean)
        self.assertIsInstance(tuple_result, tuple)
        self.assertIs(tuple_result[1], auxiliary)
        torch.testing.assert_close(tuple_result[0][:, :-1, :], hidden[:, :-1, :])
        torch.testing.assert_close(tuple_result[0][:, -1, :], clean)

    def test_patch_hook_is_removed_when_later_layer_raises(self) -> None:
        model = PatchCausalLM().eval()
        model.model.layers[1] = FailingLayer()
        inputs = PatchTokenizer()("The capital of Germany is", return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic patched-forward failure"):
            forward_with_layer_patch(model, inputs, 0, torch.tensor([[1.0, 0.0, 0.0]]))
        self.assertEqual(len(model.model.layers[0]._forward_hooks), 0)

    def test_clean_capture_hooks_are_removed_when_forward_raises(self) -> None:
        model = PatchCausalLM().eval()
        model.model.layers[1] = FailingLayer()
        inputs = PatchTokenizer()("The capital of France is", return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic patched-forward failure"):
            capture_clean_activations(model, inputs)
        self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))

    def test_pair_builder_requires_equal_lengths_and_distinct_answers(self) -> None:
        tokenizer = PatchTokenizer()
        from utils import prepare_samples

        samples = SAMPLES + [
            {
                "sample_id": "united_kingdom",
                "prompt": "The capital of the United Kingdom is",
                "answer": "London",
            }
        ]
        valid = prepare_samples(samples, tokenizer, answer_mode="single_token")
        pairs = build_equal_length_pairs(valid, tokenizer, max_pairs=3, min_pairs=3)
        self.assertEqual(len(pairs), 3)
        self.assertEqual({pair["prompt_num_tokens"] for pair in pairs}, {4})
        self.assertTrue(
            all(pair["clean_answer_token_id"] != pair["corrupt_answer_token_id"] for pair in pairs)
        )
        used_as_clean = {pair["sample_id"].split("__vs__")[0] for pair in pairs}
        self.assertEqual(used_as_clean, {"france", "germany", "italy"})

    def test_end_to_end_recovery_forward_count_weights_and_artifacts(self) -> None:
        model = PatchCausalLM()
        tokenizer = PatchTokenizer()
        weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp02"
            sample_results, mean_results = run_layer_patch_experiment(
                model,
                tokenizer,
                SAMPLES,
                torch.device("cpu"),
                output_dir,
                max_pairs=3,
                min_pairs=3,
            )

            self.assertEqual(len(sample_results), 9)
            self.assertEqual(mean_results["layer"].tolist(), [1, 2, 3])
            self.assertEqual(mean_results["n_samples"].tolist(), [3, 3, 3])
            # Per pair: one clean + one corrupt baseline + three patched forwards.
            self.assertEqual(model.forward_calls, 15)
            expected_recovery = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0])
            actual_recovery = torch.tensor(mean_results["mean_recovery"].tolist())
            torch.testing.assert_close(actual_recovery, expected_recovery)
            self.assertTrue((sample_results["clean_score"] == 3.0).all())
            self.assertTrue((sample_results["corrupt_score"] == -3.0).all())
            self.assertTrue(sample_results["baseline_valid"].all())
            self.assertEqual(mean_results["baseline_valid_rate"].tolist(), [1.0, 1.0, 1.0])
            self.assertFalse(sample_results.duplicated(["sample_id", "layer"]).any())

            for name, before in weights_before.items():
                torch.testing.assert_close(model.state_dict()[name], before)
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))
            for filename in (
                "sample_results.csv",
                "mean_layer_recovery.csv",
                "layer_recovery.png",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual((output_dir / "layer_recovery.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            disk_results = pd.read_csv(output_dir / "sample_results.csv")
            self.assertEqual(list(disk_results.columns), list(sample_results.columns))
            disk_means = pd.read_csv(output_dir / "mean_layer_recovery.csv")
            recalculated = disk_results.groupby("layer")["recovery"].mean().reset_index(drop=True)
            pd.testing.assert_series_equal(
                disk_means["mean_recovery"].reset_index(drop=True), recalculated, check_names=False
            )

    def test_near_zero_denominator_skips_before_patched_forwards(self) -> None:
        model = PatchCausalLM()
        model.lm_head = ZeroAnswerHead()
        tokenizer = PatchTokenizer()
        pair = {
            "sample_id": "france__vs__germany",
            "clean_prompt": "The capital of France is",
            "corrupt_prompt": "The capital of Germany is",
            "clean_answer": "Paris",
            "corrupt_answer": "Berlin",
            "clean_answer_token_id": 2,
            "corrupt_answer_token_id": 3,
            "prompt_num_tokens": 4,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp02"
            with self.assertRaisesRegex(ValueError, "usable recovery denominator"):
                run_prepared_layer_patch_experiment(
                    model,
                    tokenizer,
                    [pair],
                    torch.device("cpu"),
                    output_dir,
                    denominator_epsilon=1e-6,
                    min_usable_pairs=1,
                )
            # Only clean and corrupted baselines run; no per-layer patches.
            self.assertEqual(model.forward_calls, 2)
            self.assertFalse(output_dir.exists())

    def test_denominator_epsilon_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run_prepared_layer_patch_experiment(
                PatchCausalLM(),
                PatchTokenizer(),
                [],
                torch.device("cpu"),
                "unused",
                denominator_epsilon=0.0,
            )


if __name__ == "__main__":
    unittest.main()
