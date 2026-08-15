"""Exp06: necessity and sufficiency validation for causally selected attention heads."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from dataset import load_samples
from exp02_layer_patch import _forward_last_logits, _validate_pair_limits, contrast_score
from exp03_token_layer_patch import (
    _tokenize_and_verify_pair_prompt,
    build_strict_aligned_pairs,
)
from exp05_head_patch import (
    capture_clean_head_activations,
    get_attention_modules,
    resolve_target_position,
)
from run_experiment import DTYPES, load_model, load_tokenizer, validate_runtime
from utils import prepare_samples


DEFAULT_TOP_KS = (1, 3, 5, 10)

NECESSITY_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "clean_answer_token_id",
    "corrupt_answer_token_id",
    "target_position_mode",
    "token_position",
    "head_rank",
    "layer",
    "head",
    "head_mean_recovery_exp05",
    "ablation",
    "mean_ablation_source",
    "clean_score",
    "corrupt_score",
    "ablated_score",
    "score_drop",
    "score_denominator",
    "normalized_drop",
    "clean_prefers_clean",
    "corrupt_prefers_corrupt",
    "baseline_valid",
]

SUFFICIENCY_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "clean_answer_token_id",
    "corrupt_answer_token_id",
    "target_position_mode",
    "token_position",
    "requested_k",
    "actual_k",
    "selected_heads",
    "clean_score",
    "corrupt_score",
    "patched_score",
    "score_denominator",
    "recovery",
    "clean_prefers_clean",
    "corrupt_prefers_corrupt",
    "baseline_valid",
]

RANDOM_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "clean_answer_token_id",
    "corrupt_answer_token_id",
    "target_position_mode",
    "token_position",
    "requested_k",
    "actual_k",
    "repeat",
    "random_seed",
    "random_heads",
    "selected_head_overlap",
    "clean_score",
    "corrupt_score",
    "patched_score",
    "score_denominator",
    "recovery",
    "clean_prefers_clean",
    "corrupt_prefers_corrupt",
    "baseline_valid",
    "repeat_mean_recovery",
    "repeat_std_recovery",
    "repeat_n_samples",
    "random_k_mean_recovery",
    "random_k_std_recovery",
    "random_k_n_repeats",
]


@dataclass(frozen=True)
class HeadSpec:
    """One Exp05-ranked head, using a zero-based layer/head internally."""

    layer_index: int
    head_index: int
    mean_recovery: float
    std: float
    n_samples: int

    @property
    def layer(self) -> int:
        return self.layer_index + 1

    @property
    def key(self) -> str:
        return f"L{self.layer}H{self.head_index}"


@dataclass
class _PreparedPair:
    pair: dict[str, Any]
    clean_inputs: dict[str, torch.Tensor]
    corrupt_inputs: dict[str, torch.Tensor]
    clean_heads: dict[int, torch.Tensor]
    token_position: int
    clean_answer_id: int
    corrupt_answer_id: int
    clean_score: float
    corrupt_score: float
    denominator: float
    clean_prefers_clean: bool
    corrupt_prefers_corrupt: bool
    baseline_valid: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Exp05 top attention heads with clean-run ablation, corrupted-run "
            "Top-K patching, and matched random-head baselines."
        )
    )
    parser.add_argument("--model_path", required=True, help="Local Hugging Face Llama directory.")
    parser.add_argument(
        "--top_heads_json",
        default="results/exp05_head_patch/top_heads.json",
        help="Exp05 top_heads.json (a list or an object containing a top_heads list).",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device, for example cuda:0.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument("--dataset_json", default=None, help="Optional Exp01-style JSON dataset.")
    parser.add_argument(
        "--output_dir",
        default="results/exp06_head_validation",
        help="Directory for Exp06 CSV and PNG outputs.",
    )
    parser.add_argument("--max_pairs", type=int, default=20, help="Maximum strict pairs (1-30).")
    parser.add_argument("--min_pairs", type=int, default=10, help="Minimum usable strict pairs.")
    parser.add_argument(
        "--token_position",
        "--position",
        dest="position",
        choices=("last", "subject"),
        default="last",
        help="Position at which o_proj head activations are ablated/patched.",
    )
    parser.add_argument(
        "--top_ks",
        nargs="+",
        type=int,
        default=list(DEFAULT_TOP_KS),
        help="Cumulative selected/random head counts (default: 1 3 5 10).",
    )
    parser.add_argument(
        "--random_repeats",
        type=int,
        default=20,
        help="Number of matched random-head draws for each K (must be at least 20).",
    )
    parser.add_argument("--random_seed", type=int, default=42, help="Deterministic random baseline seed.")
    parser.add_argument(
        "--denominator_epsilon",
        type=float,
        default=1e-6,
        help="Skip pairs whose clean_score-corrupt_score magnitude is at most this value.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from the local model directory.",
    )
    return parser.parse_args()


def _require_integer(value: Any, field: str, row_number: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"top_heads row {row_number}: {field} must be an integer, not bool.")
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"top_heads row {row_number}: {field} must be an integer.") from error
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"top_heads row {row_number}: {field} must be an integer.")
    return integer


def load_top_heads(path: str | Path) -> list[HeadSpec]:
    """Load and rank Exp05 heads from either supported JSON envelope."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Exp05 top-head file does not exist: {source}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in Exp05 top-head file {source}: {error}") from error

    if isinstance(payload, dict):
        rows = payload.get("top_heads")
    else:
        rows = payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("top_heads.json must be a non-empty list or contain a non-empty 'top_heads' list.")

    heads: list[HeadSpec] = []
    seen: set[tuple[int, int]] = set()
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"top_heads row {row_number} must be an object.")
        layer = _require_integer(row.get("layer"), "layer", row_number)
        head = _require_integer(row.get("head"), "head", row_number)
        if layer < 1 or head < 0:
            raise ValueError(
                f"top_heads row {row_number}: layer must be >=1 and head must be >=0."
            )
        try:
            mean_recovery = float(row["mean_recovery"])
            std = float(row.get("std", 0.0))
            n_samples = _require_integer(row.get("n_samples", 0), "n_samples", row_number)
        except KeyError as error:
            raise ValueError(f"top_heads row {row_number} is missing mean_recovery.") from error
        if not math.isfinite(mean_recovery) or not math.isfinite(std):
            raise ValueError(f"top_heads row {row_number} contains a non-finite statistic.")
        key = (layer - 1, head)
        if key in seen:
            raise ValueError(f"Duplicate top head in JSON: layer={layer}, head={head}.")
        seen.add(key)
        heads.append(HeadSpec(layer - 1, head, mean_recovery, std, n_samples))

    # Do not trust JSON insertion order for Top-K semantics.
    heads.sort(key=lambda item: (-item.mean_recovery, item.layer_index, item.head_index))
    return heads


def _validate_args(
    max_pairs: int,
    min_pairs: int,
    top_ks: Sequence[int],
    random_repeats: int,
    denominator_epsilon: float,
) -> tuple[int, ...]:
    _validate_pair_limits(max_pairs, min_pairs)
    if not top_ks:
        raise ValueError("top_ks must contain at least one positive integer.")
    if any(isinstance(value, bool) or int(value) != value or int(value) < 1 for value in top_ks):
        raise ValueError("Every top_ks value must be a positive integer.")
    normalized_top_ks = tuple(sorted(set(int(value) for value in top_ks)))
    if random_repeats < 20:
        raise ValueError("random_repeats must be at least 20 for a stable random-head baseline.")
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")
    return normalized_top_ks


def validate_head_selection(
    heads: Sequence[HeadSpec],
    num_layers: int,
    num_heads: int,
    required_count: int,
) -> None:
    keys = [(head.layer_index, head.head_index) for head in heads]
    if len(keys) != len(set(keys)):
        raise ValueError("Selected top-head coordinates must be unique.")
    if len(heads) < required_count:
        raise ValueError(
            f"top_heads.json contains {len(heads)} unique heads, but Top-{required_count} was requested."
        )
    for head in heads:
        if not 0 <= head.layer_index < num_layers:
            raise ValueError(
                f"Selected head {head.key} is outside this model's {num_layers} layers."
            )
        if not 0 <= head.head_index < num_heads:
            raise ValueError(
                f"Selected head {head.key} is outside this model's {num_heads} attention heads."
            )


def _head_geometry(model: Any) -> tuple[int, int, int]:
    num_layers = int(model.config.num_hidden_layers)
    num_heads = int(model.config.num_attention_heads)
    hidden_size = int(model.config.hidden_size)
    if num_layers < 1 or num_heads < 1 or hidden_size % num_heads != 0:
        raise ValueError(
            f"Invalid head geometry: layers={num_layers}, heads={num_heads}, hidden={hidden_size}."
        )
    return num_layers, num_heads, hidden_size // num_heads


def _head_vector(
    clean_heads: Mapping[int, torch.Tensor],
    layer_index: int,
    token_position: int,
    head_index: int,
) -> torch.Tensor:
    if layer_index not in clean_heads:
        raise KeyError(f"Clean capture is missing layer {layer_index + 1}.")
    activation = clean_heads[layer_index]
    if activation.ndim != 4 or activation.shape[0] != 1:
        raise ValueError(
            "Expected captured o_proj inputs [1, sequence, heads, head_dim], "
            f"got {tuple(activation.shape)} at layer {layer_index + 1}."
        )
    if not 0 <= token_position < activation.shape[1]:
        raise IndexError(f"token_position {token_position} is outside the clean capture.")
    if not 0 <= head_index < activation.shape[2]:
        raise IndexError(f"head_index {head_index} is outside the clean capture.")
    return activation[:, token_position, head_index, :]


def replace_heads_in_o_proj_input(
    inputs: tuple[Any, ...],
    replacements: Mapping[int, torch.Tensor],
    token_position: int,
    num_heads: int,
) -> tuple[Any, ...]:
    """Replace one or more flattened head slices while preserving o_proj arguments."""
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        raise TypeError("Expected o_proj positional inputs whose first item is a Tensor.")
    hidden = inputs[0]
    if hidden.ndim != 3:
        raise ValueError(f"Expected o_proj input [batch, sequence, hidden], got {tuple(hidden.shape)}.")
    if not 0 <= token_position < hidden.shape[1]:
        raise IndexError(f"token_position {token_position} is outside [0, {hidden.shape[1] - 1}].")
    if hidden.shape[2] % num_heads != 0:
        raise ValueError(f"o_proj hidden size {hidden.shape[2]} is not divisible by {num_heads} heads.")
    head_dim = hidden.shape[2] // num_heads
    patched = hidden.clone()
    for head_index, replacement in replacements.items():
        if not 0 <= int(head_index) < num_heads:
            raise IndexError(f"head_index {head_index} is outside [0, {num_heads - 1}].")
        if replacement.ndim == 1:
            replacement = replacement.unsqueeze(0)
        expected = (hidden.shape[0], head_dim)
        if tuple(replacement.shape) != expected:
            raise ValueError(
                f"Replacement for head {head_index} has shape {tuple(replacement.shape)}, "
                f"expected {expected}."
            )
        start = int(head_index) * head_dim
        patched[:, token_position, start : start + head_dim] = replacement.to(
            device=hidden.device, dtype=hidden.dtype
        )
    return (patched, *inputs[1:])


def forward_with_multi_head_replacement(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    replacements: Mapping[int, Mapping[int, torch.Tensor]],
    token_position: int,
) -> torch.Tensor:
    """Run once with arbitrary pre-o_proj head replacements across layers."""
    attention_modules = get_attention_modules(model)
    _num_layers, num_heads, _head_dim = _head_geometry(model)
    unknown_layers = sorted(set(replacements) - set(range(len(attention_modules))))
    if unknown_layers:
        raise IndexError(f"Replacement layer indices are outside the model: {unknown_layers}.")
    if not replacements:
        return _forward_last_logits(model, model_inputs)

    call_counts = {int(layer_index): 0 for layer_index in replacements}
    handles = []

    def make_hook(layer_index: int, layer_replacements: Mapping[int, torch.Tensor]):
        def patch(_module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            call_counts[layer_index] += 1
            return replace_heads_in_o_proj_input(
                inputs, layer_replacements, token_position=token_position, num_heads=num_heads
            )

        return patch

    try:
        for layer_index, layer_replacements in replacements.items():
            handles.append(
                attention_modules[layer_index].register_forward_pre_hook(
                    make_hook(int(layer_index), layer_replacements)
                )
            )
        logits = _forward_last_logits(model, model_inputs)
    finally:
        for handle in handles:
            handle.remove()

    bad_counts = {layer + 1: count for layer, count in call_counts.items() if count != 1}
    if bad_counts:
        raise RuntimeError(f"Expected each patched o_proj to run once; observed calls={bad_counts}.")
    return logits


def _replacement_map(
    run: _PreparedPair,
    heads: Sequence[HeadSpec],
) -> dict[int, dict[int, torch.Tensor]]:
    replacements: dict[int, dict[int, torch.Tensor]] = {}
    for head in heads:
        replacements.setdefault(head.layer_index, {})[head.head_index] = _head_vector(
            run.clean_heads, head.layer_index, run.token_position, head.head_index
        )
    return replacements


def _serialize_heads(heads: Sequence[HeadSpec | tuple[int, int]]) -> str:
    values = []
    for head in heads:
        if isinstance(head, HeadSpec):
            layer_index, head_index = head.layer_index, head.head_index
        else:
            layer_index, head_index = head
        values.append({"layer": int(layer_index) + 1, "head": int(head_index)})
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def _capture_baselines(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    position_mode: str,
    denominator_epsilon: float,
) -> list[_PreparedPair]:
    num_layers, num_heads, head_dim = _head_geometry(model)
    prepared: list[_PreparedPair] = []
    all_layers = list(range(num_layers))

    for pair_index, pair in enumerate(pairs, start=1):
        clean_inputs = _tokenize_and_verify_pair_prompt(
            tokenizer, pair["clean_prompt"], pair["clean_input_ids"], device
        )
        corrupt_inputs = _tokenize_and_verify_pair_prompt(
            tokenizer, pair["corrupt_prompt"], pair["corrupt_input_ids"], device
        )
        token_position = int(resolve_target_position(pair, position_mode))
        clean_logits, clean_heads = capture_clean_head_activations(
            model, clean_inputs, all_layers
        )
        corrupt_logits = _forward_last_logits(model, corrupt_inputs)
        if set(clean_heads) != set(all_layers):
            raise RuntimeError(
                f"Clean head capture for {pair['sample_id']} did not contain every layer."
            )
        cpu_heads: dict[int, torch.Tensor] = {}
        for layer_index, activation in clean_heads.items():
            expected_prefix = (1, int(pair["prompt_num_tokens"]), num_heads, head_dim)
            if tuple(activation.shape) != expected_prefix:
                raise RuntimeError(
                    f"Clean head capture for {pair['sample_id']} layer {layer_index + 1} has "
                    f"shape {tuple(activation.shape)}, expected {expected_prefix}."
                )
            cpu_heads[int(layer_index)] = activation.detach().to("cpu").clone()

        clean_answer_id = int(pair["clean_answer_token_id"])
        corrupt_answer_id = int(pair["corrupt_answer_token_id"])
        clean_score = contrast_score(clean_logits, clean_answer_id, corrupt_answer_id)
        corrupt_score = contrast_score(corrupt_logits, clean_answer_id, corrupt_answer_id)
        denominator = clean_score - corrupt_score
        if not math.isfinite(denominator) or abs(denominator) <= denominator_epsilon:
            print(
                f"[skip pair] {pair['sample_id']}: clean_score-corrupt_score={denominator:.6g} "
                f"is at or below epsilon={denominator_epsilon:.6g}."
            )
            continue
        clean_prefers_clean = clean_score > 0.0
        corrupt_prefers_corrupt = corrupt_score < 0.0
        baseline_valid = clean_prefers_clean and corrupt_prefers_corrupt
        if not baseline_valid:
            print(
                f"[warn pair] {pair['sample_id']}: atypical baseline signs "
                f"(clean_score={clean_score:.4f}, corrupt_score={corrupt_score:.4f})."
            )
        prepared.append(
            _PreparedPair(
                pair=dict(pair),
                clean_inputs=clean_inputs,
                corrupt_inputs=corrupt_inputs,
                clean_heads=cpu_heads,
                token_position=token_position,
                clean_answer_id=clean_answer_id,
                corrupt_answer_id=corrupt_answer_id,
                clean_score=clean_score,
                corrupt_score=corrupt_score,
                denominator=denominator,
                clean_prefers_clean=clean_prefers_clean,
                corrupt_prefers_corrupt=corrupt_prefers_corrupt,
                baseline_valid=baseline_valid,
            )
        )
        print(
            f"[baseline {pair_index:>2}/{len(pairs)}] {pair['sample_id']}: "
            f"captured {num_layers} layers x {num_heads} heads, denominator={denominator:.4f}"
        )
        del clean_logits, corrupt_logits, clean_heads
    return prepared


def _common_result_fields(run: _PreparedPair, position_mode: str) -> dict[str, Any]:
    pair = run.pair
    return {
        "sample_id": pair["sample_id"],
        "clean_prompt": pair["clean_prompt"],
        "corrupt_prompt": pair["corrupt_prompt"],
        "clean_answer": pair["clean_answer"],
        "corrupt_answer": pair["corrupt_answer"],
        "clean_answer_token_id": run.clean_answer_id,
        "corrupt_answer_token_id": run.corrupt_answer_id,
        "target_position_mode": position_mode,
        "token_position": run.token_position,
        "clean_score": run.clean_score,
        "corrupt_score": run.corrupt_score,
        "score_denominator": run.denominator,
        "clean_prefers_clean": run.clean_prefers_clean,
        "corrupt_prefers_corrupt": run.corrupt_prefers_corrupt,
        "baseline_valid": run.baseline_valid,
    }


def _run_necessity(
    model: Any,
    prepared: Sequence[_PreparedPair],
    top_heads: Sequence[HeadSpec],
    position_mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_index, run in enumerate(prepared):
        for rank, head in enumerate(top_heads, start=1):
            clean_vector = _head_vector(
                run.clean_heads, head.layer_index, run.token_position, head.head_index
            )
            zero_vector = torch.zeros_like(clean_vector)
            other_vectors = [
                _head_vector(
                    other.clean_heads,
                    head.layer_index,
                    other.token_position,
                    head.head_index,
                )
                for other_index, other in enumerate(prepared)
                if other_index != run_index
            ]
            if not other_vectors:
                raise ValueError("Leave-one-out mean ablation requires at least two usable pairs.")
            # Compute cross-sample means in float32 even when model activations
            # were captured in float16 on GPU and moved to CPU.
            mean_vector = torch.stack(other_vectors, dim=0).float().mean(dim=0)

            for ablation, replacement, source in (
                ("zero", zero_vector, "zeros"),
                ("mean", mean_vector, f"leave_one_out_n={len(other_vectors)}"),
            ):
                ablated_logits = forward_with_multi_head_replacement(
                    model,
                    run.clean_inputs,
                    {head.layer_index: {head.head_index: replacement}},
                    run.token_position,
                )
                ablated_score = contrast_score(
                    ablated_logits, run.clean_answer_id, run.corrupt_answer_id
                )
                score_drop = run.clean_score - ablated_score
                normalized_drop = score_drop / run.denominator
                if not all(math.isfinite(value) for value in (ablated_score, score_drop, normalized_drop)):
                    raise FloatingPointError(
                        f"Non-finite necessity metric for {run.pair['sample_id']} {head.key} {ablation}."
                    )
                rows.append(
                    {
                        **_common_result_fields(run, position_mode),
                        "head_rank": rank,
                        "layer": head.layer,
                        "head": head.head_index,
                        "head_mean_recovery_exp05": head.mean_recovery,
                        "ablation": ablation,
                        "mean_ablation_source": source,
                        "ablated_score": ablated_score,
                        "score_drop": score_drop,
                        "normalized_drop": normalized_drop,
                    }
                )
                del ablated_logits
        print(
            f"[necessity {run_index + 1:>2}/{len(prepared)}] {run.pair['sample_id']}: "
            f"tested {len(top_heads)} heads x 2 ablations"
        )
    return rows


def _run_sufficiency(
    model: Any,
    prepared: Sequence[_PreparedPair],
    top_heads: Sequence[HeadSpec],
    top_ks: Sequence[int],
    position_mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_index, run in enumerate(prepared, start=1):
        for requested_k in top_ks:
            selected = list(top_heads[:requested_k])
            patched_logits = forward_with_multi_head_replacement(
                model,
                run.corrupt_inputs,
                _replacement_map(run, selected),
                run.token_position,
            )
            patched_score = contrast_score(
                patched_logits, run.clean_answer_id, run.corrupt_answer_id
            )
            recovery = (patched_score - run.corrupt_score) / run.denominator
            if not math.isfinite(recovery):
                raise FloatingPointError(
                    f"Non-finite sufficiency recovery for {run.pair['sample_id']} Top-{requested_k}."
                )
            rows.append(
                {
                    **_common_result_fields(run, position_mode),
                    "requested_k": requested_k,
                    "actual_k": len(selected),
                    "selected_heads": _serialize_heads(selected),
                    "patched_score": patched_score,
                    "recovery": recovery,
                }
            )
            del patched_logits
        print(
            f"[sufficiency {run_index:>2}/{len(prepared)}] {run.pair['sample_id']}: "
            f"patched Top-K={list(top_ks)}"
        )
    return rows


def build_random_head_sets(
    num_layers: int,
    num_heads: int,
    top_ks: Sequence[int],
    repeats: int,
    seed: int,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Draw reproducible, globally shared head sets for fair cross-sample aggregation."""
    universe = [(layer, head) for layer in range(num_layers) for head in range(num_heads)]
    rng = random.Random(seed)
    draws: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for requested_k in top_ks:
        if requested_k > len(universe):
            raise ValueError(
                f"Cannot draw {requested_k} unique heads from a {len(universe)}-head model."
            )
        for repeat in range(1, repeats + 1):
            draws[(requested_k, repeat)] = rng.sample(universe, requested_k)
    return draws


def _run_random_baseline(
    model: Any,
    prepared: Sequence[_PreparedPair],
    top_heads: Sequence[HeadSpec],
    top_ks: Sequence[int],
    repeats: int,
    seed: int,
    position_mode: str,
) -> list[dict[str, Any]]:
    num_layers, num_heads, _head_dim = _head_geometry(model)
    draws = build_random_head_sets(num_layers, num_heads, top_ks, repeats, seed)
    selected_keys = {(head.layer_index, head.head_index) for head in top_heads}
    rows: list[dict[str, Any]] = []
    for requested_k in top_ks:
        for repeat in range(1, repeats + 1):
            random_heads = draws[(requested_k, repeat)]
            for run in prepared:
                replacements: dict[int, dict[int, torch.Tensor]] = {}
                for layer_index, head_index in random_heads:
                    replacements.setdefault(layer_index, {})[head_index] = _head_vector(
                        run.clean_heads, layer_index, run.token_position, head_index
                    )
                patched_logits = forward_with_multi_head_replacement(
                    model, run.corrupt_inputs, replacements, run.token_position
                )
                patched_score = contrast_score(
                    patched_logits, run.clean_answer_id, run.corrupt_answer_id
                )
                recovery = (patched_score - run.corrupt_score) / run.denominator
                if not math.isfinite(recovery):
                    raise FloatingPointError(
                        f"Non-finite random recovery for {run.pair['sample_id']} "
                        f"K={requested_k}, repeat={repeat}."
                    )
                rows.append(
                    {
                        **_common_result_fields(run, position_mode),
                        "requested_k": requested_k,
                        "actual_k": len(random_heads),
                        "repeat": repeat,
                        "random_seed": seed,
                        "random_heads": _serialize_heads(random_heads),
                        "selected_head_overlap": len(set(random_heads) & selected_keys),
                        "patched_score": patched_score,
                        "recovery": recovery,
                    }
                )
                del patched_logits
            print(
                f"[random K={requested_k:>2}] repeat {repeat:>2}/{repeats}: "
                f"tested {len(prepared)} pairs"
            )
    return rows


def _add_random_summary_columns(random_results: pd.DataFrame) -> pd.DataFrame:
    repeat_stats = (
        random_results.groupby(["requested_k", "repeat"], sort=True)["recovery"]
        .agg(
            repeat_mean_recovery="mean",
            repeat_std_recovery="std",
            repeat_n_samples="size",
        )
        .reset_index()
    )
    random_results = random_results.merge(
        repeat_stats, on=["requested_k", "repeat"], how="left", validate="many_to_one"
    )
    k_stats = (
        repeat_stats.groupby("requested_k", sort=True)["repeat_mean_recovery"]
        .agg(
            random_k_mean_recovery="mean",
            random_k_std_recovery="std",
            random_k_n_repeats="size",
        )
        .reset_index()
    )
    return random_results.merge(
        k_stats, on="requested_k", how="left", validate="many_to_one"
    )


def save_head_validation_results(
    necessity_rows: Sequence[dict[str, Any]],
    sufficiency_rows: Sequence[dict[str, Any]],
    random_rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    necessity = pd.DataFrame(necessity_rows)
    sufficiency = pd.DataFrame(sufficiency_rows)
    random_results = pd.DataFrame(random_rows)
    if necessity.empty or sufficiency.empty or random_results.empty:
        raise ValueError("Exp06 did not produce all three required result tables.")
    if necessity.duplicated(["sample_id", "layer", "head", "ablation"]).any():
        raise ValueError("Necessity result keys must be unique.")
    if sufficiency.duplicated(["sample_id", "requested_k"]).any():
        raise ValueError("Sufficiency result keys must be unique.")
    if random_results.duplicated(["sample_id", "requested_k", "repeat"]).any():
        raise ValueError("Random-baseline result keys must be unique.")

    necessity = necessity[NECESSITY_COLUMNS].sort_values(
        ["head_rank", "sample_id", "ablation"], kind="stable"
    ).reset_index(drop=True)
    sufficiency = sufficiency[SUFFICIENCY_COLUMNS].sort_values(
        ["requested_k", "sample_id"], kind="stable"
    ).reset_index(drop=True)
    random_results = _add_random_summary_columns(random_results)
    random_results = random_results[RANDOM_COLUMNS].sort_values(
        ["requested_k", "repeat", "sample_id"], kind="stable"
    ).reset_index(drop=True)

    necessity.to_csv(output_path / "necessity.csv", index=False, encoding="utf-8")
    sufficiency.to_csv(output_path / "sufficiency.csv", index=False, encoding="utf-8")
    random_results.to_csv(output_path / "random_baseline.csv", index=False, encoding="utf-8")

    necessity_summary = (
        necessity.groupby(["head_rank", "layer", "head", "ablation"], sort=True)[
            "normalized_drop"
        ]
        .agg(["mean", "sem"])
        .reset_index()
    )
    ranks = sorted(necessity_summary["head_rank"].unique())
    width = 0.38
    fig, axis = plt.subplots(figsize=(max(8.5, len(ranks) * 0.55), 5.4))
    for offset, (ablation, color) in zip((-width / 2, width / 2), (("zero", "tab:blue"), ("mean", "tab:orange"))):
        values = necessity_summary[necessity_summary["ablation"] == ablation].set_index("head_rank")
        means = [float(values.loc[rank, "mean"]) for rank in ranks]
        sems = [float(values.loc[rank, "sem"]) if pd.notna(values.loc[rank, "sem"]) else 0.0 for rank in ranks]
        axis.bar(
            [rank + offset for rank in ranks],
            means,
            width=width,
            yerr=sems,
            capsize=2.5,
            label=f"{ablation} ablation",
            color=color,
            alpha=0.82,
        )
    head_by_rank = (
        necessity[["head_rank", "layer", "head"]].drop_duplicates().set_index("head_rank")
    )
    axis.set_xticks(ranks)
    axis.set_xticklabels(
        [f"L{int(head_by_rank.loc[rank, 'layer'])}H{int(head_by_rank.loc[rank, 'head'])}" for rank in ranks],
        rotation=45,
        ha="right",
    )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.55)
    axis.set_xlabel("Exp05-ranked attention head")
    axis.set_ylabel("Mean normalized clean-score drop")
    axis.set_title("Top-head Necessity: Zero vs Leave-one-out Mean Ablation")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "necessity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    selected_summary = sufficiency.groupby("requested_k", sort=True)["recovery"].agg(
        selected_mean="mean", selected_sem="sem"
    )
    random_repeat_summary = random_results[
        ["requested_k", "repeat", "repeat_mean_recovery"]
    ].drop_duplicates()
    random_summary = random_repeat_summary.groupby("requested_k", sort=True)[
        "repeat_mean_recovery"
    ].agg(random_mean="mean", random_std="std")
    ks = selected_summary.index.to_list()
    fig, axis = plt.subplots(figsize=(8.2, 5.3))
    axis.errorbar(
        ks,
        selected_summary["selected_mean"],
        yerr=selected_summary["selected_sem"].fillna(0.0),
        marker="o",
        linewidth=2.0,
        capsize=3,
        label="Exp05 selected Top-K (mean +/- SEM across pairs)",
    )
    axis.errorbar(
        ks,
        random_summary.loc[ks, "random_mean"],
        yerr=random_summary.loc[ks, "random_std"].fillna(0.0),
        marker="s",
        linewidth=1.7,
        capsize=3,
        label="Random-K (mean +/- SD across draws)",
    )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.55)
    axis.axhline(1.0, color="tab:green", linewidth=1.0, linestyle="--", alpha=0.65)
    axis.set_xticks(ks)
    axis.set_xlabel("Number of simultaneously patched heads")
    axis.set_ylabel("Normalized recovery")
    axis.set_title("Top-head Sufficiency vs Matched Random-head Baseline")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "sufficiency_topk.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return necessity, sufficiency, random_results


def run_prepared_head_validation(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    top_heads: Sequence[HeadSpec],
    device: torch.device,
    output_dir: str | Path,
    position_mode: str = "last",
    top_ks: Sequence[int] = DEFAULT_TOP_KS,
    random_repeats: int = 20,
    random_seed: int = 42,
    denominator_epsilon: float = 1e-6,
    min_usable_pairs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all Exp06 validations after strict pairs and Exp05 heads are available."""
    if position_mode not in {"last", "subject"}:
        raise ValueError("position_mode must be 'last' or 'subject'.")
    normalized_top_ks = _validate_args(
        max_pairs=max(len(pairs), min_usable_pairs),
        min_pairs=min_usable_pairs,
        top_ks=top_ks,
        random_repeats=random_repeats,
        denominator_epsilon=denominator_epsilon,
    )
    num_layers, num_heads, _head_dim = _head_geometry(model)
    ranked_top_heads = sorted(
        top_heads,
        key=lambda item: (-item.mean_recovery, item.layer_index, item.head_index),
    )
    validate_head_selection(ranked_top_heads, num_layers, num_heads, max(normalized_top_ks))
    if len(pairs) < min_usable_pairs:
        raise ValueError(f"Received {len(pairs)} pairs, fewer than min_usable_pairs={min_usable_pairs}.")

    model.eval()
    with torch.no_grad():
        prepared = _capture_baselines(
            model,
            tokenizer,
            pairs,
            device,
            position_mode,
            denominator_epsilon,
        )
        if len(prepared) < max(2, min_usable_pairs):
            raise ValueError(
                f"Only {len(prepared)} pairs had a usable recovery denominator; "
                f"Exp06 needs at least {max(2, min_usable_pairs)} for leave-one-out mean ablation."
            )
        necessity_rows = _run_necessity(model, prepared, ranked_top_heads, position_mode)
        sufficiency_rows = _run_sufficiency(
            model, prepared, ranked_top_heads, normalized_top_ks, position_mode
        )
        random_rows = _run_random_baseline(
            model,
            prepared,
            ranked_top_heads,
            normalized_top_ks,
            random_repeats,
            random_seed,
            position_mode,
        )
    return save_head_validation_results(
        necessity_rows, sufficiency_rows, random_rows, output_dir
    )


def run_head_validation_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    top_heads: Sequence[HeadSpec],
    device: torch.device,
    output_dir: str | Path,
    max_pairs: int = 20,
    min_pairs: int = 10,
    position_mode: str = "last",
    top_ks: Sequence[int] = DEFAULT_TOP_KS,
    random_repeats: int = 20,
    random_seed: int = 42,
    denominator_epsilon: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _validate_args(max_pairs, min_pairs, top_ks, random_repeats, denominator_epsilon)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples, tokenizer, max_pairs=max_pairs, min_pairs=min_pairs
    )
    return run_prepared_head_validation(
        model,
        tokenizer,
        pairs,
        top_heads,
        device,
        output_dir,
        position_mode=position_mode,
        top_ks=top_ks,
        random_repeats=random_repeats,
        random_seed=random_seed,
        denominator_epsilon=denominator_epsilon,
        min_usable_pairs=min_pairs,
    )


def main() -> None:
    args = parse_args()
    top_ks = _validate_args(
        args.max_pairs,
        args.min_pairs,
        args.top_ks,
        args.random_repeats,
        args.denominator_epsilon,
    )
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)
    top_heads = load_top_heads(args.top_heads_json)

    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and building strict aligned pairs...")
    tokenizer = load_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples, tokenizer, max_pairs=args.max_pairs, min_pairs=args.min_pairs
    )

    print(f"Loading local model on {device} ({args.dtype})...")
    model = load_model(args.model_path, device, dtype, trust_remote_code=args.trust_remote_code)
    num_layers, num_heads, _head_dim = _head_geometry(model)
    validate_head_selection(top_heads, num_layers, num_heads, max(top_ks))
    forwards_per_pair = 2 + 2 * len(top_heads) + len(top_ks) + args.random_repeats * len(top_ks)
    print(
        f"Exp06: {len(pairs)} pairs, {len(top_heads)} selected heads, Top-K={list(top_ks)}, "
        f"{args.random_repeats} random repeats; approximately {forwards_per_pair} forwards/pair."
    )
    necessity, sufficiency, random_results = run_prepared_head_validation(
        model,
        tokenizer,
        pairs,
        top_heads,
        device,
        args.output_dir,
        position_mode=args.position,
        top_ks=top_ks,
        random_repeats=args.random_repeats,
        random_seed=args.random_seed,
        denominator_epsilon=args.denominator_epsilon,
        min_usable_pairs=args.min_pairs,
    )
    output_path = Path(args.output_dir).resolve()
    print(
        f"Done: necessity={len(necessity)} rows, sufficiency={len(sufficiency)} rows, "
        f"random={len(random_results)} rows. Results: {output_path}"
    )


if __name__ == "__main__":
    main()
