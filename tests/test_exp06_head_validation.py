from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

PROJECT_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(TEST_DIR))

from exp06_head_validation import (  # noqa: E402
    HeadSpec,
    build_random_head_sets,
    forward_with_multi_head_replacement,
    load_top_heads,
    replace_heads_in_o_proj_input,
    run_head_validation_experiment,
)
from test_exp02_layer_patch import PatchTokenizer, SAMPLES  # noqa: E402


class FakeOProj(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.scale


class FakeAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = FakeOProj()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(hidden)
        # The single subject token is immediately before the final template
        # token in PatchTokenizer. Each layer copies its three-channel country
        # signal to the last position through the pre-o_proj head representation.
        output[:, -1, :] = hidden[:, -2, :]
        return self.o_proj(output)


class FakeDecoderLayer(nn.Module):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.self_attn = FakeAttention()
        self.fail = fail

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.fail:
            raise RuntimeError("synthetic decoder failure")
        return hidden + self.self_attn(hidden)


class IdentityNorm(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class FakeBackbone(nn.Module):
    def __init__(self, owner: "FakeHeadCausalLM") -> None:
        super().__init__()
        object.__setattr__(self, "owner", owner)
        self.layers = nn.ModuleList([FakeDecoderLayer(), FakeDecoderLayer()])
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
            hidden[row, -2, {10: 0, 11: 1, 12: 2}[country_id]] = 1.0
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=self.norm(hidden))


class FakeAnswerHead(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(hidden.shape[0], 20, dtype=hidden.dtype, device=hidden.device)
        logits[:, 2:5] = hidden[:, :3]
        return logits


class FakeHeadCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=3,
            hidden_size=3,
        )
        self.forward_calls = 0
        self.model = FakeBackbone(self)
        self.lm_head = FakeAnswerHead()


TOP_HEADS = [
    HeadSpec(0, 0, 0.90, 0.01, 3),
    HeadSpec(0, 1, 0.80, 0.02, 3),
    HeadSpec(1, 0, 0.70, 0.03, 3),
    HeadSpec(1, 1, 0.60, 0.04, 3),
    HeadSpec(0, 2, 0.50, 0.05, 3),
    HeadSpec(1, 2, 0.40, 0.06, 3),
]


class Exp06Tests(unittest.TestCase):
    def test_replace_multiple_heads_is_exact_and_non_mutating(self) -> None:
        hidden = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
        original = hidden.clone()
        auxiliary = object()
        result = replace_heads_in_o_proj_input(
            (hidden, auxiliary),
            {
                0: torch.tensor([[100.0, 101.0]]),
                3: torch.tensor([[300.0, 301.0]]),
            },
            token_position=1,
            num_heads=4,
        )
        self.assertIs(result[1], auxiliary)
        torch.testing.assert_close(hidden, original)
        torch.testing.assert_close(result[0][:, 0, :], original[:, 0, :])
        torch.testing.assert_close(result[0][:, 2, :], original[:, 2, :])
        torch.testing.assert_close(result[0][:, 1, 0:2], torch.tensor([[100.0, 101.0]]))
        torch.testing.assert_close(result[0][:, 1, 2:6], original[:, 1, 2:6])
        torch.testing.assert_close(result[0][:, 1, 6:8], torch.tensor([[300.0, 301.0]]))

    def test_top_head_loader_accepts_both_envelopes_and_sorts(self) -> None:
        rows = [
            {"layer": 2, "head": 1, "mean_recovery": 0.2, "std": 0.1, "n_samples": 4},
            {"layer": 1, "head": 0, "mean_recovery": 0.9, "std": 0.2, "n_samples": 4},
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            direct = root / "direct.json"
            wrapped = root / "wrapped.json"
            direct.write_text(json.dumps(rows), encoding="utf-8")
            wrapped.write_text(json.dumps({"top_heads": rows}), encoding="utf-8")
            for path in (direct, wrapped):
                heads = load_top_heads(path)
                self.assertEqual([head.key for head in heads], ["L1H0", "L2H1"])

    def test_random_draws_are_reproducible_unique_and_shared(self) -> None:
        first = build_random_head_sets(2, 3, (1, 3, 5), repeats=20, seed=17)
        second = build_random_head_sets(2, 3, (1, 3, 5), repeats=20, seed=17)
        self.assertEqual(first, second)
        self.assertNotEqual(first, build_random_head_sets(2, 3, (1, 3, 5), 20, 18))
        for (requested_k, _repeat), heads in first.items():
            self.assertEqual(len(heads), requested_k)
            self.assertEqual(len(set(heads)), requested_k)

    def test_multi_hook_cleanup_on_later_failure(self) -> None:
        model = FakeHeadCausalLM().eval()
        model.model.layers[1].fail = True
        inputs = PatchTokenizer()("The capital of Germany is", return_tensors="pt")
        replacements = {
            0: {0: torch.tensor([[1.0]])},
            1: {0: torch.tensor([[1.0]])},
        }
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "synthetic decoder failure"):
            forward_with_multi_head_replacement(model, inputs, replacements, token_position=3)
        self.assertTrue(
            all(len(layer.self_attn.o_proj._forward_pre_hooks) == 0 for layer in model.model.layers)
        )

    def test_end_to_end_exact_effects_weights_counts_and_artifacts(self) -> None:
        model = FakeHeadCausalLM()
        tokenizer = PatchTokenizer()
        weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "exp06"
            necessity, sufficiency, random_results = run_head_validation_experiment(
                model,
                tokenizer,
                SAMPLES,
                TOP_HEADS,
                torch.device("cpu"),
                output_dir,
                max_pairs=3,
                min_pairs=3,
                position_mode="last",
                top_ks=(1, 3, 5),
                random_repeats=20,
                random_seed=7,
            )

            self.assertEqual(len(necessity), 3 * 6 * 2)
            self.assertEqual(len(sufficiency), 3 * 3)
            self.assertEqual(len(random_results), 3 * 3 * 20)
            # Per pair: 2 baselines + 12 necessity + 3 sufficiency + 60 random.
            self.assertEqual(model.forward_calls, 3 * 77)
            france_zero = necessity[
                (necessity["sample_id"] == "france__vs__germany")
                & (necessity["layer"] == 1)
                & (necessity["head"] == 0)
                & (necessity["ablation"] == "zero")
            ].iloc[0]
            self.assertAlmostEqual(float(france_zero["clean_score"]), 2.0)
            self.assertAlmostEqual(float(france_zero["corrupt_score"]), -2.0)
            self.assertAlmostEqual(float(france_zero["ablated_score"]), 1.0)
            self.assertAlmostEqual(float(france_zero["normalized_drop"]), 0.25)

            france_mean_competitor = necessity[
                (necessity["sample_id"] == "france__vs__germany")
                & (necessity["layer"] == 1)
                & (necessity["head"] == 1)
                & (necessity["ablation"] == "mean")
            ].iloc[0]
            self.assertAlmostEqual(float(france_mean_competitor["normalized_drop"]), 0.125)
            self.assertEqual(france_mean_competitor["mean_ablation_source"], "leave_one_out_n=2")

            france_sufficiency = sufficiency[
                sufficiency["sample_id"] == "france__vs__germany"
            ].set_index("requested_k")
            self.assertAlmostEqual(float(france_sufficiency.loc[1, "recovery"]), 0.25)
            self.assertAlmostEqual(float(france_sufficiency.loc[3, "recovery"]), 0.75)
            self.assertAlmostEqual(float(france_sufficiency.loc[5, "recovery"]), 1.0)

            self.assertTrue((random_results.groupby("requested_k")["repeat"].nunique() == 20).all())
            self.assertTrue((random_results["repeat_n_samples"] == 3).all())
            self.assertTrue((random_results["random_k_n_repeats"] == 20).all())
            self.assertFalse(
                random_results.duplicated(["sample_id", "requested_k", "repeat"]).any()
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
                "necessity.csv",
                "sufficiency.csv",
                "random_baseline.csv",
                "necessity.png",
                "sufficiency_topk.png",
            ):
                path = output_dir / filename
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual((output_dir / "necessity.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(
                (output_dir / "sufficiency_topk.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
            )
            disk_random = pd.read_csv(output_dir / "random_baseline.csv")
            self.assertEqual(list(disk_random.columns), list(random_results.columns))
            repeat_means = disk_random.groupby(["requested_k", "repeat"])["recovery"].mean()
            stored_repeat_means = disk_random.groupby(["requested_k", "repeat"])[
                "repeat_mean_recovery"
            ].first()
            pd.testing.assert_series_equal(repeat_means, stored_repeat_means, check_names=False)

    def test_random_repeats_below_twenty_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory, self.assertRaisesRegex(
            ValueError, "at least 20"
        ):
            run_head_validation_experiment(
                FakeHeadCausalLM(),
                PatchTokenizer(),
                SAMPLES,
                TOP_HEADS,
                torch.device("cpu"),
                temporary_directory,
                max_pairs=3,
                min_pairs=3,
                top_ks=(1,),
                random_repeats=19,
            )


if __name__ == "__main__":
    unittest.main()
