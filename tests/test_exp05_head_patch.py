from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(TEST_DIR))

from exp03_token_layer_patch import build_strict_aligned_pairs  # noqa: E402
from exp05_head_patch import (  # noqa: E402
    capture_clean_head_activations,
    forward_with_head_patch,
    replace_head_in_o_proj_input,
    resolve_target_position,
    run_head_patch_experiment,
    run_prepared_head_patch_experiment,
    select_attention_layers,
)
from test_exp02_layer_patch import PatchTokenizer, SAMPLES, ZeroAnswerHead  # noqa: E402
from utils import prepare_samples  # noqa: E402


class IdentityProjection(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values


class SyntheticAttention(nn.Module):
    def __init__(self, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.o_proj = IdentityProjection()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        projected = torch.zeros_like(hidden)
        country_signal = hidden[:, 2, :2]
        if self.layer_index == 0:
            projected[:, -1, :2] = country_signal
        else:
            projected[:, -1, 2:] = country_signal
        return self.o_proj(projected)


class SyntheticHeadLayer(nn.Module):
    def __init__(self, layer_index: int) -> None:
        super().__init__()
        self.self_attn = SyntheticAttention(layer_index)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.self_attn(hidden)


class FailingHeadLayer(SyntheticHeadLayer):
    def forward(self, _hidden: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("synthetic head-patch failure")


class IdentityNorm(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class SyntheticHeadBackbone(nn.Module):
    def __init__(self, owner: "SyntheticHeadLM") -> None:
        super().__init__()
        object.__setattr__(self, "owner", owner)
        self.layers = nn.ModuleList([SyntheticHeadLayer(0), SyntheticHeadLayer(1)])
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
        hidden = torch.zeros(batch, sequence, 4, dtype=torch.float32, device=input_ids.device)
        subject_ids = input_ids[:, 2]
        for row, subject_id in enumerate(subject_ids.tolist()):
            signal = {
                10: (1.0, 0.0),
                11: (-0.5, 3.0**0.5 / 2.0),
                12: (-0.5, -(3.0**0.5) / 2.0),
            }[subject_id]
            hidden[row, 2, :2] = torch.tensor(signal, device=input_ids.device)
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=self.norm(hidden))


class SyntheticAnswerHead(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(hidden.shape[0], 20, dtype=hidden.dtype, device=hidden.device)
        x = hidden[:, 0] + hidden[:, 2]
        y = hidden[:, 1] + hidden[:, 3]
        logits[:, 2] = x
        logits[:, 3] = -0.5 * x + (3.0**0.5 / 2.0) * y
        logits[:, 4] = -0.5 * x - (3.0**0.5 / 2.0) * y
        return logits


class SyntheticHeadLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=4,
            num_attention_heads=2,
            head_dim=2,
        )
        self.forward_calls = 0
        self.model = SyntheticHeadBackbone(self)
        self.lm_head = SyntheticAnswerHead()


class Exp05Tests(unittest.TestCase):
    def _pairs(self) -> tuple[PatchTokenizer, list[dict[str, object]]]:
        tokenizer = PatchTokenizer()
        valid = prepare_samples(SAMPLES, tokenizer, answer_mode="single_token")
        pairs = build_strict_aligned_pairs(valid, tokenizer, max_pairs=3, min_pairs=3)
        return tokenizer, pairs

    def test_replacement_changes_exactly_one_head_slice(self) -> None:
        values = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        auxiliary = object()
        replacement = torch.tensor([[100.0, 101.0]])
        patched_inputs = replace_head_in_o_proj_input(
            (values, auxiliary), replacement, token_position=1, head_index=1, num_heads=2
        )

        self.assertIs(patched_inputs[1], auxiliary)
        torch.testing.assert_close(patched_inputs[0][:, 0, :], values[:, 0, :])
        torch.testing.assert_close(patched_inputs[0][:, 2, :], values[:, 2, :])
        torch.testing.assert_close(patched_inputs[0][:, 1, :2], values[:, 1, :2])
        torch.testing.assert_close(patched_inputs[0][:, 1, 2:], replacement)
        torch.testing.assert_close(values, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4))

    def test_exp04_attention_recovery_selects_layers_not_mlp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "component_results.csv"
            pd.DataFrame(
                [
                    {"layer": 1, "component": "attention", "recovery": 0.2},
                    {"layer": 1, "component": "attention", "recovery": 0.4},
                    {"layer": 2, "component": "attention", "recovery": 0.9},
                    {"layer": 1, "component": "mlp", "recovery": 100.0},
                ]
            ).to_csv(path, index=False)
            self.assertEqual(select_attention_layers(path, 2, top_layers=1), [1])
            self.assertEqual(select_attention_layers("missing.csv", 2, all_layers=True), [0, 1])

    def test_position_modes_and_patch_hook_cleanup(self) -> None:
        tokenizer, pairs = self._pairs()
        pair = pairs[0]
        self.assertEqual(resolve_target_position(pair, "last"), 3)
        self.assertEqual(resolve_target_position(pair, "subject"), 2)

        model = SyntheticHeadLM().eval()
        model.model.layers[1] = FailingHeadLayer(1)
        inputs = tokenizer(pair["corrupt_prompt"], return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic head-patch failure"):
            forward_with_head_patch(
                model,
                inputs,
                layer_index=0,
                token_position=3,
                head_index=0,
                clean_head=torch.tensor([[1.0, 0.0]]),
            )
        self.assertEqual(len(model.model.layers[0].self_attn.o_proj._forward_pre_hooks), 0)

    def test_clean_capture_hook_cleanup_after_failure(self) -> None:
        tokenizer, pairs = self._pairs()
        model = SyntheticHeadLM().eval()
        model.model.layers[1] = FailingHeadLayer(1)
        inputs = tokenizer(pairs[0]["clean_prompt"], return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic head-patch failure"):
            capture_clean_head_activations(model, inputs, [0])
        self.assertEqual(len(model.model.layers[0].self_attn.o_proj._forward_pre_hooks), 0)

    def test_end_to_end_exact_head_effect_forward_count_and_files(self) -> None:
        model = SyntheticHeadLM()
        tokenizer = PatchTokenizer()
        weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp05"
            sample_results, mean_results, top_payload = run_head_patch_experiment(
                model,
                tokenizer,
                SAMPLES,
                torch.device("cpu"),
                output_dir,
                max_pairs=3,
                min_pairs=3,
                all_layers=True,
            )

            expected = {
                (1, 0): 0.5,
                (1, 1): 0.0,
                (2, 0): 0.0,
                (2, 1): 0.5,
            }
            actual = {
                (int(row.layer), int(row.head)): float(row.mean_recovery)
                for row in mean_results.itertuples(index=False)
            }
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                self.assertAlmostEqual(actual[key], value)

            self.assertEqual(len(sample_results), 12)
            self.assertEqual(len(mean_results), 4)
            self.assertEqual(model.forward_calls, 18)
            self.assertTrue(sample_results["baseline_valid"].all())
            self.assertFalse(sample_results.duplicated(["sample_id", "layer", "head"]).any())
            self.assertEqual(
                [(item["layer"], item["head"]) for item in top_payload["top_heads"][:2]],
                [(1, 0), (2, 1)],
            )
            for name, before in weights_before.items():
                torch.testing.assert_close(model.state_dict()[name], before)
            self.assertTrue(
                all(
                    len(layer.self_attn.o_proj._forward_pre_hooks) == 0
                    for layer in model.model.layers
                )
            )

            for filename in (
                "head_results.csv",
                "mean_head_recovery.csv",
                "head_recovery_heatmap.png",
                "top_heads.json",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(
                (output_dir / "head_recovery_heatmap.png").read_bytes()[:8],
                b"\x89PNG\r\n\x1a\n",
            )
            with (output_dir / "top_heads.json").open(encoding="utf-8") as stream:
                disk_top = json.load(stream)
            self.assertEqual(disk_top, top_payload)
            disk_results = pd.read_csv(output_dir / "head_results.csv")
            disk_means = pd.read_csv(output_dir / "mean_head_recovery.csv")
            recalculated = (
                disk_results.groupby(["layer", "head"])["recovery"]
                .mean()
                .reset_index(name="expected")
            )
            merged = disk_means.merge(recalculated, on=["layer", "head"])
            np.testing.assert_allclose(merged["mean_recovery"], merged["expected"])

    def test_near_zero_denominator_skips_before_head_forwards(self) -> None:
        tokenizer, pairs = self._pairs()
        model = SyntheticHeadLM()
        model.lm_head = ZeroAnswerHead()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp05"
            with self.assertRaisesRegex(ValueError, "usable recovery denominator"):
                run_prepared_head_patch_experiment(
                    model,
                    tokenizer,
                    pairs[:1],
                    torch.device("cpu"),
                    output_dir,
                    selected_layer_indices=[0, 1],
                    min_usable_pairs=1,
                )
            self.assertEqual(model.forward_calls, 2)
            self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()
