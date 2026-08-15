from __future__ import annotations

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

from exp04_component_patch import (  # noqa: E402
    capture_clean_component_activations,
    forward_with_component_patch,
    replace_component_token_output,
    run_component_patch_experiment,
)
from test_exp02_layer_patch import (  # noqa: E402
    AnswerHead,
    IdentityNorm,
    PatchTokenizer,
    SAMPLES,
)


class ComponentAttention(nn.Module):
    def __init__(self, return_tuple: bool) -> None:
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, hidden: torch.Tensor):
        output = torch.zeros_like(hidden)
        output[:, -1, :] = hidden[:, -2, :]
        if self.return_tuple:
            return (output, "attention-aux")
        return output


class ComponentMLP(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(hidden)
        output[:, -1, :] = 2.0 * hidden[:, -2, :]
        return output


class ComponentLayer(nn.Module):
    def __init__(self, return_attention_tuple: bool, return_layer_tuple: bool) -> None:
        super().__init__()
        self.self_attn = ComponentAttention(return_attention_tuple)
        self.mlp = ComponentMLP()
        self.return_layer_tuple = return_layer_tuple

    def forward(self, hidden: torch.Tensor):
        attention_output = self.self_attn(hidden)
        attention_hidden = (
            attention_output[0] if isinstance(attention_output, tuple) else attention_output
        )
        hidden = hidden + attention_hidden
        hidden = hidden + self.mlp(hidden)
        if self.return_layer_tuple:
            return (hidden, "layer-aux")
        return hidden


class ComponentBackbone(nn.Module):
    def __init__(self, owner: "ComponentCausalLM") -> None:
        super().__init__()
        object.__setattr__(self, "owner", owner)
        self.layers = nn.ModuleList(
            [
                ComponentLayer(True, True),
                ComponentLayer(False, False),
                ComponentLayer(True, True),
            ]
        )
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
            channel = {10: 0, 11: 1, 12: 2}[country_id]
            hidden[row, -2, channel] = 1.0
        for layer in self.layers:
            output = layer(hidden)
            hidden = output[0] if isinstance(output, tuple) else output
        return SimpleNamespace(last_hidden_state=self.norm(hidden))


class ComponentCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=3)
        self.forward_calls = 0
        self.model = ComponentBackbone(self)
        self.lm_head = AnswerHead()


class FailingComponent(nn.Module):
    def forward(self, _hidden: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("synthetic component failure")


class Exp04Tests(unittest.TestCase):
    def test_replace_preserves_tensor_tuple_and_only_requested_token(self) -> None:
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        clean = torch.tensor([[100.0, 101.0, 102.0, 103.0]])

        tensor_result = replace_component_token_output(hidden, clean, token_position=1)
        self.assertIsInstance(tensor_result, torch.Tensor)
        torch.testing.assert_close(tensor_result[:, 0, :], hidden[:, 0, :])
        torch.testing.assert_close(tensor_result[:, 1, :], clean)
        torch.testing.assert_close(tensor_result[:, 2, :], hidden[:, 2, :])

        auxiliary = object()
        tuple_result = replace_component_token_output((hidden, auxiliary), clean, token_position=1)
        self.assertIsInstance(tuple_result, tuple)
        self.assertIs(tuple_result[1], auxiliary)
        torch.testing.assert_close(tuple_result[0][:, 0, :], hidden[:, 0, :])
        torch.testing.assert_close(tuple_result[0][:, 1, :], clean)
        torch.testing.assert_close(tuple_result[0][:, 2, :], hidden[:, 2, :])
        torch.testing.assert_close(hidden, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4))

    def test_capture_and_patch_hooks_are_removed_after_failures(self) -> None:
        tokenizer = PatchTokenizer()

        capture_model = ComponentCausalLM().eval()
        capture_model.model.layers[1].mlp = FailingComponent()
        inputs = tokenizer("The capital of France is", return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic component failure"):
            capture_clean_component_activations(capture_model, inputs, token_position=3)
        for layer in capture_model.model.layers:
            self.assertEqual(len(layer.self_attn._forward_hooks), 0)
            self.assertEqual(len(layer.mlp._forward_hooks), 0)

        patch_model = ComponentCausalLM().eval()
        patch_model.model.layers[1].mlp = FailingComponent()
        inputs = tokenizer("The capital of Germany is", return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic component failure"):
            forward_with_component_patch(
                patch_model,
                inputs,
                layer_index=0,
                component="attention",
                token_position=3,
                clean_activation=torch.tensor([[1.0, 0.0, 0.0]]),
            )
        self.assertEqual(len(patch_model.model.layers[0].self_attn._forward_hooks), 0)

    def test_end_to_end_manual_recovery_forward_count_weights_and_artifacts(self) -> None:
        model = ComponentCausalLM()
        tokenizer = PatchTokenizer()
        weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp04"
            sample_results, mean_results = run_component_patch_experiment(
                model,
                tokenizer,
                SAMPLES,
                torch.device("cpu"),
                output_dir,
                max_pairs=3,
                min_pairs=3,
            )

            # Per pair: clean + corrupt baseline + 3 layers x 2 component patches.
            self.assertEqual(model.forward_calls, 24)
            self.assertEqual(len(sample_results), 18)
            self.assertFalse(
                sample_results.duplicated(["sample_id", "layer", "component"]).any()
            )
            self.assertEqual(set(sample_results["component"]), {"attention", "mlp"})
            self.assertEqual(set(sample_results["patch_position"]), {"last"})
            self.assertEqual(set(sample_results["token_position"]), {3})
            self.assertTrue((sample_results["clean_score"] == 9.0).all())
            self.assertTrue((sample_results["corrupt_score"] == -9.0).all())
            self.assertTrue((sample_results["score_denominator"] == 18.0).all())
            self.assertTrue(sample_results["baseline_valid"].all())

            attention = mean_results.loc[
                mean_results["component"] == "attention", "mean_recovery"
            ].to_numpy()
            mlp = mean_results.loc[
                mean_results["component"] == "mlp", "mean_recovery"
            ].to_numpy()
            np.testing.assert_allclose(attention, np.full(3, 1.0 / 9.0), atol=1e-7)
            np.testing.assert_allclose(mlp, np.full(3, 2.0 / 9.0), atol=1e-7)
            self.assertTrue((mean_results["n_samples"] == 3).all())
            self.assertTrue((mean_results["baseline_valid_rate"] == 1.0).all())

            for name, before in weights_before.items():
                torch.testing.assert_close(model.state_dict()[name], before)
            for layer in model.model.layers:
                self.assertEqual(len(layer.self_attn._forward_hooks), 0)
                self.assertEqual(len(layer.mlp._forward_hooks), 0)

            for filename in (
                "component_results.csv",
                "attention_recovery.png",
                "mlp_recovery.png",
                "component_comparison.png",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            for filename in (
                "attention_recovery.png",
                "mlp_recovery.png",
                "component_comparison.png",
            ):
                self.assertEqual(
                    (output_dir / filename).read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
                )
            disk_results = pd.read_csv(output_dir / "component_results.csv")
            recalculated = (
                disk_results.groupby(["layer", "component"])["recovery"]
                .mean()
                .reset_index(name="expected")
            )
            merged = mean_results.merge(recalculated, on=["layer", "component"])
            np.testing.assert_allclose(merged["mean_recovery"], merged["expected"])

    def test_subject_position_mode_uses_validated_subject_index(self) -> None:
        model = ComponentCausalLM()
        with tempfile.TemporaryDirectory() as temporary_directory:
            sample_results, _ = run_component_patch_experiment(
                model,
                PatchTokenizer(),
                SAMPLES,
                torch.device("cpu"),
                Path(temporary_directory) / "subject",
                max_pairs=3,
                min_pairs=3,
                patch_position="subject",
            )
        self.assertEqual(set(sample_results["patch_position"]), {"subject"})
        self.assertEqual(set(sample_results["token_position"]), {2})
        self.assertEqual(set(sample_results["subject_position"]), {2})


if __name__ == "__main__":
    unittest.main()
