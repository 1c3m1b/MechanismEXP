from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(TEST_DIR))

from exp03_token_layer_patch import (  # noqa: E402
    build_strict_aligned_pairs,
    capture_clean_token_activations,
    replace_token_in_layer_output,
    run_token_layer_experiment,
)
from test_exp02_layer_patch import (  # noqa: E402
    FailingLayer,
    PatchCausalLM,
    PatchTokenizer,
    SAMPLES,
)
from utils import prepare_samples  # noqa: E402


class Exp03Tests(unittest.TestCase):
    def test_patch_changes_only_requested_position_and_preserves_structure(self) -> None:
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        clean = torch.tensor([[100.0, 101.0, 102.0, 103.0]])

        tensor_result = replace_token_in_layer_output(hidden, clean, token_position=1)
        self.assertIsInstance(tensor_result, torch.Tensor)
        torch.testing.assert_close(tensor_result[:, 0, :], hidden[:, 0, :])
        torch.testing.assert_close(tensor_result[:, 1, :], clean)
        torch.testing.assert_close(tensor_result[:, 2, :], hidden[:, 2, :])
        torch.testing.assert_close(hidden, torch.arange(12, dtype=torch.float32).reshape(1, 3, 4))

        auxiliary = object()
        tuple_result = replace_token_in_layer_output((hidden, auxiliary), clean, token_position=1)
        self.assertIsInstance(tuple_result, tuple)
        self.assertIs(tuple_result[1], auxiliary)
        torch.testing.assert_close(tuple_result[0][:, 0, :], hidden[:, 0, :])
        torch.testing.assert_close(tuple_result[0][:, 1, :], clean)
        torch.testing.assert_close(tuple_result[0][:, 2, :], hidden[:, 2, :])

    def test_alignment_cluster_differs_at_exactly_one_subject_token(self) -> None:
        tokenizer = PatchTokenizer()
        samples = SAMPLES + [
            {
                "sample_id": "united_kingdom",
                "prompt": "The capital of the United Kingdom is",
                "answer": "London",
            }
        ]
        valid = prepare_samples(samples, tokenizer, answer_mode="single_token")
        pairs = build_strict_aligned_pairs(valid, tokenizer, max_pairs=3, min_pairs=3)

        self.assertEqual(len(pairs), 3)
        self.assertEqual({pair["prompt_num_tokens"] for pair in pairs}, {4})
        self.assertEqual({pair["subject_position"] for pair in pairs}, {2})
        for pair in pairs:
            differences = [
                position
                for position, values in enumerate(zip(pair["clean_input_ids"], pair["corrupt_input_ids"]))
                if values[0] != values[1]
            ]
            self.assertEqual(differences, [2])
            self.assertNotEqual(pair["clean_subject_token"], pair["corrupt_subject_token"])
            self.assertNotEqual(pair["clean_answer_token_id"], pair["corrupt_answer_token_id"])

    def test_clean_capture_hooks_are_removed_after_failure(self) -> None:
        model = PatchCausalLM().eval()
        model.model.layers[1] = FailingLayer()
        model_inputs = PatchTokenizer()("The capital of France is", return_tensors="pt")
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic patched-forward failure"):
            capture_clean_token_activations(model, model_inputs)
        self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))

    def test_end_to_end_matrix_forward_count_topk_and_artifacts(self) -> None:
        model = PatchCausalLM()
        tokenizer = PatchTokenizer()
        weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp03"
            sample_results, mean_results, patch_matrix, topk_results = run_token_layer_experiment(
                model,
                tokenizer,
                SAMPLES,
                torch.device("cpu"),
                output_dir,
                max_pairs=3,
                min_pairs=3,
                top_k=2,
            )

            expected = np.array(
                [
                    [0.0, 0.0, 2.0 / 3.0, 1.0 / 3.0],
                    [0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(patch_matrix, expected, rtol=1e-6, atol=1e-6)
            self.assertEqual(patch_matrix.shape, (3, 4))
            self.assertEqual(len(sample_results), 36)
            self.assertEqual(len(mean_results), 12)
            self.assertEqual(len(topk_results), 6)
            self.assertEqual(model.forward_calls, 42)
            self.assertEqual(sorted(sample_results["layer"].unique()), [1, 2, 3])
            self.assertEqual(sorted(sample_results["token_position"].unique()), [0, 1, 2, 3])
            self.assertFalse(
                sample_results.duplicated(["sample_id", "layer", "token_position"]).any()
            )
            self.assertTrue((sample_results.groupby("sample_id")["is_topk"].sum() == 2).all())
            self.assertEqual(
                mean_results.loc[mean_results["token_position"] == 2, "token_label"].unique().tolist(),
                ["<subject>"],
            )
            self.assertTrue(sample_results["baseline_valid"].all())
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))
            for name, before in weights_before.items():
                torch.testing.assert_close(model.state_dict()[name], before)

            for filename in (
                "patch_matrix.npy",
                "sample_results.csv",
                "mean_patch_matrix.csv",
                "topk_results.csv",
                "causal_trace_heatmap.png",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            disk_matrix = np.load(output_dir / "patch_matrix.npy", allow_pickle=False)
            np.testing.assert_allclose(disk_matrix, expected, rtol=1e-6, atol=1e-6)
            self.assertEqual(
                (output_dir / "causal_trace_heatmap.png").read_bytes()[:8],
                b"\x89PNG\r\n\x1a\n",
            )
            disk_results = pd.read_csv(output_dir / "sample_results.csv")
            disk_means = pd.read_csv(output_dir / "mean_patch_matrix.csv")
            recalculated = (
                disk_results.groupby(["layer", "token_position"])["recovery"]
                .mean()
                .reset_index(name="expected")
            )
            merged = disk_means.merge(recalculated, on=["layer", "token_position"])
            np.testing.assert_allclose(merged["mean_recovery"], merged["expected"])


if __name__ == "__main__":
    unittest.main()
