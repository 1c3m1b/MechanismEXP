"""Exp05: attention head-level activation patching for factual capital prompts.

The causal intervention is applied to the input of each LlamaAttention.o_proj.
That tensor has shape [batch, sequence, num_attention_heads * head_dim], so one
query-head contribution is one contiguous slice of its final dimension.  This
experiment never uses attention weights to select or rank heads.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dataset import load_samples
from exp02_layer_patch import (
    _forward_last_logits,
    _get_decoder_layers,
    _validate_pair_limits,
    contrast_score,
)
from exp03_token_layer_patch import (
    _tokenize_and_verify_pair_prompt,
    build_strict_aligned_pairs,
)
from run_experiment import DTYPES, load_model, load_tokenizer, validate_runtime
from utils import prepare_samples


SAMPLE_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "clean_answer_token_id",
    "corrupt_answer_token_id",
    "prompt_num_tokens",
    "subject_position",
    "layer",
    "head",
    "token_position",
    "token_position_mode",
    "clean_token_text",
    "corrupt_token_text",
    "clean_score",
    "corrupt_score",
    "patched_score",
    "score_denominator",
    "clean_prefers_clean",
    "corrupt_prefers_corrupt",
    "baseline_valid",
    "recovery",
]

MEAN_COLUMNS = [
    "layer",
    "head",
    "n_samples",
    "mean_recovery",
    "median_recovery",
    "std_recovery",
    "sem_recovery",
    "mean_patched_score",
    "baseline_valid_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Patch one clean attention head contribution into a corrupted Llama run "
            "at a time, using the pre-o_proj activation rather than attention weights."
        )
    )
    parser.add_argument("--model_path", required=True, help="Local Hugging Face Llama directory.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--dataset_json",
        default=None,
        help="Optional Exp01-style JSON dataset; strict Exp03 pairs are formed automatically.",
    )
    parser.add_argument(
        "--output_dir",
        default="results/exp05_head_patch",
        help="Directory for Exp05 CSV, JSON, and PNG outputs.",
    )
    parser.add_argument(
        "--component_results",
        default="results/exp04_component_patch/component_results.csv",
        help="Exp04 component_results.csv used to rank layers by mean attention recovery.",
    )
    parser.add_argument(
        "--top_layers",
        type=int,
        default=8,
        help="Number of highest mean-attention-recovery Exp04 layers to test (default: 8).",
    )
    parser.add_argument(
        "--all_layers",
        action="store_true",
        help="Test every layer and do not read Exp04 component results.",
    )
    parser.add_argument(
        "--token_position",
        choices=("last", "subject"),
        default="last",
        help="Patch the final prompt token (default) or the aligned subject token.",
    )
    parser.add_argument("--max_pairs", type=int, default=20, help="Maximum strict pairs (1-30).")
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=10,
        help="Fail before model loading unless at least this many strict pairs exist.",
    )
    parser.add_argument(
        "--denominator_epsilon",
        type=float,
        default=1e-6,
        help="Skip a pair when abs(clean_score-corrupt_score) is at or below this value.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from the local model directory.",
    )
    return parser.parse_args()


def _validate_exp05_args(
    max_pairs: int,
    min_pairs: int,
    top_layers: int,
    denominator_epsilon: float,
) -> None:
    _validate_pair_limits(max_pairs, min_pairs)
    if top_layers < 1:
        raise ValueError("top_layers must be at least 1.")
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")


def get_attention_modules(model: Any) -> list[Any]:
    """Return decoder-layer o_proj modules in zero-based layer order."""
    modules: list[Any] = []
    for layer_index, layer in enumerate(_get_decoder_layers(model)):
        self_attn = getattr(layer, "self_attn", None)
        o_proj = getattr(self_attn, "o_proj", None)
        if o_proj is None or not hasattr(o_proj, "register_forward_pre_hook"):
            raise TypeError(
                f"Decoder layer {layer_index + 1} does not expose self_attn.o_proj; "
                "Exp05 requires a Llama-style attention implementation that calls this module."
            )
        modules.append(o_proj)
    return modules


def get_attention_geometry(model: Any) -> tuple[int, int, int]:
    """Return (hidden_size, num_attention_heads, head_dim), validating contiguity."""
    hidden_size = int(model.config.hidden_size)
    num_heads = int(model.config.num_attention_heads)
    if hidden_size <= 0 or num_heads <= 0 or hidden_size % num_heads != 0:
        raise ValueError(
            f"Invalid attention geometry: hidden_size={hidden_size}, "
            f"num_attention_heads={num_heads}."
        )
    head_dim = hidden_size // num_heads
    configured_head_dim = getattr(model.config, "head_dim", None)
    if configured_head_dim is not None and int(configured_head_dim) != head_dim:
        raise ValueError(
            f"config.head_dim={configured_head_dim} disagrees with "
            f"hidden_size/num_attention_heads={head_dim}."
        )
    return hidden_size, num_heads, head_dim


def select_attention_layers(
    component_results_path: str | Path,
    num_layers: int,
    top_layers: int = 8,
    all_layers: bool = False,
) -> list[int]:
    """Select zero-based layers, causally ranked by Exp04 attention recovery."""
    if num_layers < 1:
        raise ValueError("num_layers must be positive.")
    if top_layers < 1:
        raise ValueError("top_layers must be at least 1.")
    if all_layers:
        return list(range(num_layers))

    path = Path(component_results_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Exp04 component results were not found at {path}. Run Exp04 first, pass "
            "--component_results, or use --all_layers."
        )
    frame = pd.read_csv(path)
    required = {"layer", "component", "recovery"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Exp04 component CSV is missing columns: {sorted(missing)}.")

    attention = frame.loc[
        frame["component"].astype(str).str.casefold() == "attention", ["layer", "recovery"]
    ].copy()
    attention["layer"] = pd.to_numeric(attention["layer"], errors="coerce")
    attention["recovery"] = pd.to_numeric(attention["recovery"], errors="coerce")
    attention = attention.replace([np.inf, -np.inf], np.nan).dropna()
    if attention.empty:
        raise ValueError("Exp04 component CSV contains no finite attention recovery rows.")
    if not np.all(attention["layer"] == np.floor(attention["layer"])):
        raise ValueError("Exp04 layer values must be integers.")
    attention["layer"] = attention["layer"].astype(int)
    invalid = attention.loc[~attention["layer"].between(1, num_layers), "layer"].unique()
    if len(invalid):
        raise ValueError(
            f"Exp04 contains layer(s) outside 1..{num_layers}: {sorted(int(x) for x in invalid)}."
        )

    means = (
        attention.groupby("layer", sort=True)["recovery"]
        .mean()
        .reset_index(name="mean_recovery")
        .sort_values(["mean_recovery", "layer"], ascending=[False, True], kind="stable")
    )
    selected_one_based = means.head(min(top_layers, len(means)))["layer"].astype(int).tolist()
    if not selected_one_based:
        raise ValueError("No Exp04 attention layers were available for selection.")
    return sorted(layer - 1 for layer in selected_one_based)


def resolve_target_position(pair: dict[str, Any], mode: str) -> int:
    """Resolve the selected token index from one strict Exp03 pair."""
    if mode == "last":
        position = int(pair["prompt_num_tokens"]) - 1
    elif mode == "subject":
        position = int(pair["subject_position"])
    else:
        raise ValueError("token_position mode must be 'last' or 'subject'.")
    if not 0 <= position < int(pair["prompt_num_tokens"]):
        raise IndexError(
            f"Resolved token position {position} is outside pair length "
            f"{pair['prompt_num_tokens']}."
        )
    return position


def _o_proj_tensor(inputs: tuple[Any, ...]) -> torch.Tensor:
    if not isinstance(inputs, tuple) or not inputs or not isinstance(inputs[0], torch.Tensor):
        raise TypeError("Expected o_proj positional inputs whose first item is a Tensor.")
    tensor = inputs[0]
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected o_proj input [batch, sequence, hidden], got {tuple(tensor.shape)}."
        )
    return tensor


def replace_head_in_o_proj_input(
    inputs: tuple[Any, ...],
    clean_head: torch.Tensor,
    token_position: int,
    head_index: int,
    num_heads: int,
) -> tuple[Any, ...]:
    """Replace one [head_dim] slice at one token without mutating hook inputs."""
    projected = _o_proj_tensor(inputs)
    if num_heads < 1 or projected.shape[-1] % num_heads != 0:
        raise ValueError(
            f"o_proj input width {projected.shape[-1]} is not divisible by num_heads={num_heads}."
        )
    if not 0 <= token_position < projected.shape[1]:
        raise IndexError(
            f"token_position {token_position} is outside [0, {projected.shape[1] - 1}]."
        )
    if not 0 <= head_index < num_heads:
        raise IndexError(f"head_index {head_index} is outside [0, {num_heads - 1}].")
    head_dim = projected.shape[-1] // num_heads
    expected = projected[:, token_position, head_index * head_dim : (head_index + 1) * head_dim]
    if clean_head.ndim != 2 or clean_head.shape != expected.shape:
        raise ValueError(
            f"Clean head shape {tuple(clean_head.shape)} does not match target "
            f"shape {tuple(expected.shape)}."
        )
    replacement = clean_head.to(device=projected.device, dtype=projected.dtype)
    patched = projected.clone()
    patched[:, token_position, head_index * head_dim : (head_index + 1) * head_dim] = replacement
    return (patched, *inputs[1:])


def capture_clean_head_activations(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    selected_layer_indices: Sequence[int],
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Return clean logits and pre-o_proj activations [batch, seq, heads, head_dim]."""
    modules = get_attention_modules(model)
    hidden_size, num_heads, head_dim = get_attention_geometry(model)
    selected = sorted(set(int(index) for index in selected_layer_indices))
    if not selected:
        raise ValueError("At least one attention layer must be selected.")
    invalid = [index for index in selected if not 0 <= index < len(modules)]
    if invalid:
        raise IndexError(f"Selected zero-based layer indices are out of range: {invalid}.")
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_index: int):
        def capture(_module: Any, inputs: tuple[Any, ...]) -> None:
            if layer_index in captured:
                raise RuntimeError(f"Clean o_proj for layer {layer_index + 1} ran more than once.")
            projected = _o_proj_tensor(inputs)
            if projected.shape[0] != 1 or projected.shape[-1] != hidden_size:
                raise ValueError(
                    f"Layer {layer_index + 1} o_proj input shape {tuple(projected.shape)} is "
                    f"incompatible with batch=1, hidden_size={hidden_size}."
                )
            captured[layer_index] = projected.detach().clone().reshape(
                projected.shape[0], projected.shape[1], num_heads, head_dim
            )

        return capture

    try:
        for layer_index in selected:
            handles.append(modules[layer_index].register_forward_pre_hook(make_hook(layer_index)))
        logits = _forward_last_logits(model, model_inputs)
    finally:
        for handle in handles:
            handle.remove()

    missing = [index + 1 for index in selected if index not in captured]
    if missing:
        raise RuntimeError(
            f"Clean forward did not call self_attn.o_proj in decoder layer(s): {missing}. "
            "A tensor-parallel/custom attention implementation may be bypassing o_proj."
        )
    return logits, captured


def forward_with_head_patch(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    layer_index: int,
    token_position: int,
    head_index: int,
    clean_head: torch.Tensor,
) -> torch.Tensor:
    """Patch one head at one position during a corrupted forward."""
    modules = get_attention_modules(model)
    _hidden_size, num_heads, _head_dim = get_attention_geometry(model)
    if not 0 <= layer_index < len(modules):
        raise IndexError(f"layer_index {layer_index} is outside [0, {len(modules) - 1}].")
    hook_calls = 0

    def patch(_module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        nonlocal hook_calls
        hook_calls += 1
        return replace_head_in_o_proj_input(
            inputs,
            clean_head,
            token_position=token_position,
            head_index=head_index,
            num_heads=num_heads,
        )

    handle = modules[layer_index].register_forward_pre_hook(patch)
    try:
        logits = _forward_last_logits(model, model_inputs)
    finally:
        handle.remove()
    if hook_calls != 1:
        raise RuntimeError(
            f"Expected layer {layer_index + 1}, head {head_index} o_proj hook to run once; "
            f"it ran {hook_calls} time(s)."
        )
    return logits


def build_mean_head_results(sample_results: pd.DataFrame) -> pd.DataFrame:
    grouped = sample_results.groupby(["layer", "head"], sort=True)
    mean_results = grouped.agg(
        n_samples=("sample_id", "size"),
        mean_recovery=("recovery", "mean"),
        median_recovery=("recovery", "median"),
        std_recovery=("recovery", "std"),
        sem_recovery=("recovery", "sem"),
        mean_patched_score=("patched_score", "mean"),
        baseline_valid_rate=("baseline_valid", "mean"),
    ).reset_index()
    return mean_results[MEAN_COLUMNS]


def _top_heads_payload(mean_results: pd.DataFrame, top_k: int = 20) -> dict[str, Any]:
    ranked = mean_results.sort_values(
        ["mean_recovery", "layer", "head"], ascending=[False, True, True], kind="stable"
    ).head(top_k)
    records = []
    for row in ranked.itertuples(index=False):
        std = float(row.std_recovery)
        records.append(
            {
                "layer": int(row.layer),
                "head": int(row.head),
                "mean_recovery": float(row.mean_recovery),
                "std": std if math.isfinite(std) else 0.0,
                "n_samples": int(row.n_samples),
            }
        )
    return {"top_heads": records}


def save_head_results(
    rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
    num_layers: int,
    num_heads: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    sample_results = pd.DataFrame(rows, columns=SAMPLE_COLUMNS)
    if sample_results.empty:
        raise ValueError("No Exp05 result rows were produced.")
    if sample_results.duplicated(["sample_id", "layer", "head"]).any():
        raise ValueError("Exp05 keys (sample_id, layer, head) must be unique.")
    sample_results = sample_results.sort_values(
        ["sample_id", "layer", "head"], kind="stable"
    ).reset_index(drop=True)
    mean_results = build_mean_head_results(sample_results)
    top_payload = _top_heads_payload(mean_results, top_k=20)

    sample_results.to_csv(output_path / "head_results.csv", index=False, encoding="utf-8")
    mean_results.to_csv(output_path / "mean_head_recovery.csv", index=False, encoding="utf-8")
    with (output_path / "top_heads.json").open("w", encoding="utf-8") as stream:
        json.dump(top_payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    matrix = np.full((num_layers, num_heads), np.nan, dtype=np.float32)
    for row in mean_results.itertuples(index=False):
        layer_index = int(row.layer) - 1
        head_index = int(row.head)
        if not 0 <= layer_index < num_layers or not 0 <= head_index < num_heads:
            raise ValueError(
                f"Mean result cell layer={row.layer}, head={row.head} is outside heatmap shape."
            )
        matrix[layer_index, head_index] = float(row.mean_recovery)

    masked = np.ma.masked_invalid(matrix)
    finite = matrix[np.isfinite(matrix)]
    limit = max(float(np.max(np.abs(finite))), 1e-6)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="#dddddd")
    fig_width = max(8.5, min(16.0, 5.0 + 0.25 * num_heads))
    fig_height = max(6.0, min(16.0, 4.0 + 0.25 * num_layers))
    fig, axis = plt.subplots(figsize=(fig_width, fig_height))
    image = axis.imshow(
        masked,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
    )
    axis.set_xlabel("Attention head index (0-based)")
    axis.set_ylabel("Transformer layer (1-based)")
    axis.set_title("Head-level Causal Patching Recovery (untested layers shown gray)")
    axis.set_xticks(np.arange(num_heads))
    x_step = 1 if num_heads <= 16 else 2
    for index, label in enumerate(axis.get_xticklabels()):
        label.set_visible(index % x_step == 0 or index == num_heads - 1)
    y_positions = np.arange(num_layers)
    axis.set_yticks(y_positions)
    axis.set_yticklabels([str(index + 1) for index in y_positions])
    y_step = 1 if num_layers <= 16 else 2
    for index, label in enumerate(axis.get_yticklabels()):
        label.set_visible(index % y_step == 0 or index == num_layers - 1)
    colorbar = fig.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Mean normalized recovery")
    fig.tight_layout()
    fig.savefig(output_path / "head_recovery_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return sample_results, mean_results, top_payload


def run_prepared_head_patch_experiment(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    output_dir: str | Path,
    selected_layer_indices: Sequence[int],
    token_position_mode: str = "last",
    denominator_epsilon: float = 1e-6,
    min_usable_pairs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run baselines plus one corrupted forward per selected layer/head cell."""
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")
    if min_usable_pairs < 1:
        raise ValueError("min_usable_pairs must be at least 1.")
    model.eval()
    modules = get_attention_modules(model)
    _hidden_size, num_heads, head_dim = get_attention_geometry(model)
    selected = sorted(set(int(index) for index in selected_layer_indices))
    if not selected:
        raise ValueError("At least one layer must be selected for Exp05.")
    invalid = [index for index in selected if not 0 <= index < len(modules)]
    if invalid:
        raise IndexError(f"Selected zero-based layer indices are out of range: {invalid}.")

    rows: list[dict[str, Any]] = []
    usable_pairs = 0
    with torch.no_grad():
        for pair_index, pair in enumerate(pairs, start=1):
            clean_inputs = _tokenize_and_verify_pair_prompt(
                tokenizer, pair["clean_prompt"], pair["clean_input_ids"], device
            )
            corrupt_inputs = _tokenize_and_verify_pair_prompt(
                tokenizer, pair["corrupt_prompt"], pair["corrupt_input_ids"], device
            )
            token_position = resolve_target_position(pair, token_position_mode)
            clean_logits, clean_activations = capture_clean_head_activations(
                model, clean_inputs, selected
            )
            corrupt_logits = _forward_last_logits(model, corrupt_inputs)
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
                del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations
                continue

            clean_prefers_clean = clean_score > 0.0
            corrupt_prefers_corrupt = corrupt_score < 0.0
            baseline_valid = clean_prefers_clean and corrupt_prefers_corrupt
            if not baseline_valid:
                print(
                    f"[warn pair] {pair['sample_id']}: atypical baseline signs "
                    f"(clean_score={clean_score:.4f}, corrupt_score={corrupt_score:.4f})."
                )
            usable_pairs += 1

            clean_token_text = str(pair["clean_token_texts"][token_position])
            corrupt_token_text = str(pair["corrupt_token_texts"][token_position])
            for layer_index in selected:
                activation = clean_activations[layer_index]
                expected_shape = (
                    1,
                    int(pair["prompt_num_tokens"]),
                    num_heads,
                    head_dim,
                )
                if tuple(activation.shape) != expected_shape:
                    raise RuntimeError(
                        f"Clean head grid for {pair['sample_id']} layer {layer_index + 1} has "
                        f"shape {tuple(activation.shape)}, expected {expected_shape}."
                    )
                for head_index in range(num_heads):
                    clean_head = activation[:, token_position, head_index, :]
                    patched_logits = forward_with_head_patch(
                        model,
                        corrupt_inputs,
                        layer_index=layer_index,
                        token_position=token_position,
                        head_index=head_index,
                        clean_head=clean_head,
                    )
                    patched_score = contrast_score(
                        patched_logits, clean_answer_id, corrupt_answer_id
                    )
                    recovery = (patched_score - corrupt_score) / denominator
                    values = (clean_score, corrupt_score, patched_score, denominator, recovery)
                    if not all(math.isfinite(value) for value in values):
                        raise FloatingPointError(
                            f"Non-finite Exp05 metric for {pair['sample_id']} layer "
                            f"{layer_index + 1}, head {head_index}."
                        )
                    rows.append(
                        {
                            "sample_id": pair["sample_id"],
                            "clean_prompt": pair["clean_prompt"],
                            "corrupt_prompt": pair["corrupt_prompt"],
                            "clean_answer": pair["clean_answer"],
                            "corrupt_answer": pair["corrupt_answer"],
                            "clean_answer_token_id": clean_answer_id,
                            "corrupt_answer_token_id": corrupt_answer_id,
                            "prompt_num_tokens": int(pair["prompt_num_tokens"]),
                            "subject_position": int(pair["subject_position"]),
                            "layer": layer_index + 1,
                            "head": head_index,
                            "token_position": token_position,
                            "token_position_mode": token_position_mode,
                            "clean_token_text": clean_token_text,
                            "corrupt_token_text": corrupt_token_text,
                            "clean_score": clean_score,
                            "corrupt_score": corrupt_score,
                            "patched_score": patched_score,
                            "score_denominator": denominator,
                            "clean_prefers_clean": clean_prefers_clean,
                            "corrupt_prefers_corrupt": corrupt_prefers_corrupt,
                            "baseline_valid": baseline_valid,
                            "recovery": recovery,
                        }
                    )
                    del patched_logits
                print(
                    f"[{pair_index:>2}/{len(pairs)}] {pair['sample_id']}: "
                    f"layer {layer_index + 1:>2}, patched {num_heads} heads at token "
                    f"{token_position} ({token_position_mode})"
                )

            del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations

    if usable_pairs < min_usable_pairs:
        raise ValueError(
            f"Only {usable_pairs} pairs had a usable recovery denominator; "
            f"min_usable_pairs={min_usable_pairs}."
        )
    return save_head_results(
        rows,
        output_dir,
        num_layers=len(modules),
        num_heads=num_heads,
    )


def run_head_patch_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: torch.device,
    output_dir: str | Path,
    max_pairs: int = 20,
    min_pairs: int = 10,
    top_layers: int = 8,
    all_layers: bool = False,
    component_results_path: str | Path = "results/exp04_component_patch/component_results.csv",
    token_position_mode: str = "last",
    denominator_epsilon: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Convenience API: strict Exp03 pairing, causal layer selection, execution."""
    _validate_exp05_args(max_pairs, min_pairs, top_layers, denominator_epsilon)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples, tokenizer, max_pairs=max_pairs, min_pairs=min_pairs
    )
    selected = select_attention_layers(
        component_results_path,
        num_layers=len(_get_decoder_layers(model)),
        top_layers=top_layers,
        all_layers=all_layers,
    )
    return run_prepared_head_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        output_dir,
        selected_layer_indices=selected,
        token_position_mode=token_position_mode,
        denominator_epsilon=denominator_epsilon,
        min_usable_pairs=min_pairs,
    )


def main() -> None:
    args = parse_args()
    _validate_exp05_args(
        args.max_pairs, args.min_pairs, args.top_layers, args.denominator_epsilon
    )
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)

    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and building strict Exp03 pairs...")
    tokenizer = load_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples,
        tokenizer,
        max_pairs=args.max_pairs,
        min_pairs=args.min_pairs,
    )

    print(f"Loading local model on {device} ({args.dtype})...")
    model = load_model(args.model_path, device, dtype, trust_remote_code=args.trust_remote_code)
    modules = get_attention_modules(model)
    _hidden_size, num_heads, _head_dim = get_attention_geometry(model)
    selected = select_attention_layers(
        args.component_results,
        num_layers=len(modules),
        top_layers=args.top_layers,
        all_layers=args.all_layers,
    )
    print(
        "Selected layer(s) from causal attention recovery: "
        + ", ".join(str(index + 1) for index in selected)
    )
    print(
        f"Exp05 will run {len(pairs)} x (2 baselines + {len(selected)} layers x "
        f"{num_heads} heads) forwards. Head ranking is based only on causal patching effects."
    )
    sample_results, mean_results, top_payload = run_prepared_head_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        args.output_dir,
        selected_layer_indices=selected,
        token_position_mode=args.token_position,
        denominator_epsilon=args.denominator_epsilon,
        min_usable_pairs=args.min_pairs,
    )
    output_dir = Path(args.output_dir).resolve()
    print(
        f"Done: {len(sample_results)} rows, {len(mean_results)} tested layer/head cells, "
        f"{len(top_payload['top_heads'])} ranked heads. Results: {output_dir}"
    )


if __name__ == "__main__":
    main()
