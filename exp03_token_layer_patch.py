"""Exp03: two-dimensional layer-by-token activation patching."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import torch

from dataset import load_samples
from exp02_layer_patch import (
    CAPITAL_PROMPT_PATTERN,
    _forward_last_logits,
    _get_decoder_layers,
    _hidden_from_layer_output,
    _validate_pair_limits,
    contrast_score,
)
from run_experiment import DTYPES, load_model, load_tokenizer, validate_runtime
from utils import prepare_samples, token_piece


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
    "clean_subject_token",
    "corrupt_subject_token",
    "layer",
    "token_position",
    "clean_token_id",
    "corrupt_token_id",
    "clean_token_text",
    "corrupt_token_text",
    "token_text",
    "token_role",
    "clean_score",
    "corrupt_score",
    "patched_score",
    "score_denominator",
    "clean_prefers_clean",
    "corrupt_prefers_corrupt",
    "baseline_valid",
    "recovery",
    "recovery_rank",
    "is_topk",
]
MEAN_COLUMNS = [
    "layer",
    "token_position",
    "token_label",
    "n_samples",
    "mean_recovery",
    "median_recovery",
    "std_recovery",
    "sem_recovery",
    "mean_patched_score",
    "baseline_valid_rate",
]
TOPK_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "recovery_rank",
    "layer",
    "token_position",
    "token_text",
    "token_role",
    "recovery",
    "patched_score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Patch every Transformer-layer x token-position residual activation "
            "from a clean prompt into a token-aligned corrupted prompt."
        )
    )
    parser.add_argument("--model_path", required=True, help="Local Hugging Face Llama model directory.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, for example cuda:0 or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--dataset_json",
        default=None,
        help="Optional Exp01-style JSON dataset; aligned pairs are formed automatically.",
    )
    parser.add_argument(
        "--output_dir",
        default="results/exp03_token_layer_patch",
        help="Directory for Exp03 NPY, CSV, and PNG outputs.",
    )
    parser.add_argument("--max_pairs", type=int, default=30, help="Maximum aligned pairs (1-30).")
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=10,
        help="Fail before model loading unless at least this many strictly aligned pairs exist.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of highest-recovery layer-token cells to report for each pair.",
    )
    parser.add_argument(
        "--denominator_epsilon",
        type=float,
        default=1e-6,
        help="Skip a pair if abs(clean_score-corrupt_score) is at or below this positive value.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from the local model directory.",
    )
    return parser.parse_args()


def _validate_exp03_args(max_pairs: int, min_pairs: int, top_k: int) -> None:
    _validate_pair_limits(max_pairs, min_pairs)
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")


def _model_prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    if not ids:
        raise ValueError(f"Prompt tokenized to an empty sequence: {prompt!r}.")
    return [int(token_id) for token_id in ids]


def _single_subject_token_info(
    tokenizer: Any,
    prompt: str,
) -> tuple[list[int], int, int] | None:
    """Return full IDs, subject position, and ID iff the whole subject is one token."""
    prefix = "The capital of"
    suffix = " is"
    if not prompt.startswith(prefix + " ") or not prompt.endswith(suffix):
        return None
    subject = prompt[len(prefix) + 1 : -len(suffix)]
    if not subject:
        return None

    prefix_ids = _model_prompt_ids(tokenizer, prefix)
    through_subject_ids = _model_prompt_ids(tokenizer, f"{prefix} {subject}")
    full_ids = _model_prompt_ids(tokenizer, prompt)
    if through_subject_ids[: len(prefix_ids)] != prefix_ids:
        return None
    subject_ids = through_subject_ids[len(prefix_ids) :]
    if len(subject_ids) != 1:
        return None
    if full_ids[: len(through_subject_ids)] != through_subject_ids:
        return None
    return full_ids, len(prefix_ids), int(subject_ids[0])


def build_strict_aligned_pairs(
    valid_samples: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_pairs: int = 30,
    min_pairs: int = 10,
) -> list[dict[str, Any]]:
    """Select one-token-substitution prompt pairs in a common alignment cluster.

    A cluster shares the exact token sequence after deleting one position. The
    deleted position must contain at least two token IDs, making it the unique
    subject position. The largest cluster is selected so every pair has one
    common sequence length and subject index for matrix aggregation.
    """
    _validate_pair_limits(max_pairs, min_pairs)
    encoded_samples: list[dict[str, Any]] = []
    for sample in valid_samples:
        if CAPITAL_PROMPT_PATTERN.fullmatch(sample["prompt"]) is None:
            print(
                f"[skip alignment source] {sample['sample_id']}: prompt does not match "
                "'The capital of <entity> is'."
            )
            continue
        subject_info = _single_subject_token_info(tokenizer, sample["prompt"])
        if subject_info is None:
            print(
                f"[skip alignment source] {sample['sample_id']}: the complete subject is not one "
                "contextually stable token."
            )
            continue
        full_ids, subject_position, subject_token_id = subject_info
        item = dict(sample)
        item["model_prompt_ids"] = full_ids
        item["validated_subject_position"] = subject_position
        item["validated_subject_token_id"] = subject_token_id
        encoded_samples.append(item)

    # Candidate clusters are keyed by length, the possible subject position,
    # and every token outside that position. Shared template positions cannot
    # form a valid cluster because their token ID does not vary.
    candidates: list[tuple[int, int, tuple[int, ...], list[dict[str, Any]]]] = []
    by_length: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sample in encoded_samples:
        by_length[len(sample["model_prompt_ids"])].append(sample)

    for sequence_length, same_length_samples in by_length.items():
        for position in range(sequence_length):
            signature_groups: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
            for sample in same_length_samples:
                ids = sample["model_prompt_ids"]
                signature = tuple(ids[:position] + ids[position + 1 :])
                signature_groups[signature].append(sample)
            for signature, group in signature_groups.items():
                subject_ids = {sample["model_prompt_ids"][position] for sample in group}
                answer_ids = {int(sample["target_token_id"]) for sample in group}
                prompts = {sample["prompt"] for sample in group}
                subject_is_validated = all(
                    sample["validated_subject_position"] == position
                    and sample["validated_subject_token_id"] == sample["model_prompt_ids"][position]
                    for sample in group
                )
                if (
                    len(group) >= 2
                    and len(subject_ids) >= 2
                    and len(answer_ids) >= 2
                    and len(prompts) >= 2
                    and subject_is_validated
                ):
                    candidates.append((sequence_length, position, signature, group))

    if not candidates:
        raise ValueError(
            "No strictly token-aligned cluster was found: clean/corrupt prompts must have equal "
            "length and differ at exactly one single-token subject position."
        )

    # Deterministic choice: most usable clean samples, then shorter sequence,
    # then earlier subject position/signature.
    candidates.sort(key=lambda item: (-len(item[3]), item[0], item[1], item[2]))
    sequence_length, subject_position, _signature, cluster = candidates[0]
    pairs: list[dict[str, Any]] = []

    for index, clean in enumerate(cluster):
        corrupt = next(
            (
                cluster[(index + offset) % len(cluster)]
                for offset in range(1, len(cluster))
                if cluster[(index + offset) % len(cluster)]["prompt"] != clean["prompt"]
                and cluster[(index + offset) % len(cluster)]["model_prompt_ids"][subject_position]
                != clean["model_prompt_ids"][subject_position]
                and int(cluster[(index + offset) % len(cluster)]["target_token_id"])
                != int(clean["target_token_id"])
            ),
            None,
        )
        if corrupt is None:
            print(
                f"[skip aligned pair source] {clean['sample_id']}: no valid one-token subject corruption."
            )
            continue

        clean_ids = clean["model_prompt_ids"]
        corrupt_ids = corrupt["model_prompt_ids"]
        differing_positions = [
            position
            for position, (clean_id, corrupt_id) in enumerate(zip(clean_ids, corrupt_ids))
            if clean_id != corrupt_id
        ]
        if differing_positions != [subject_position]:
            raise RuntimeError(
                f"Internal alignment error for {clean['sample_id']} vs {corrupt['sample_id']}: "
                f"differing positions are {differing_positions}, expected [{subject_position}]."
            )

        clean_texts = [token_piece(tokenizer, token_id) for token_id in clean_ids]
        corrupt_texts = [token_piece(tokenizer, token_id) for token_id in corrupt_ids]
        pairs.append(
            {
                "sample_id": f"{clean['sample_id']}__vs__{corrupt['sample_id']}",
                "clean_prompt": clean["prompt"],
                "corrupt_prompt": corrupt["prompt"],
                "clean_answer": clean["answer"],
                "corrupt_answer": corrupt["answer"],
                "clean_answer_token_id": int(clean["target_token_id"]),
                "corrupt_answer_token_id": int(corrupt["target_token_id"]),
                "prompt_num_tokens": sequence_length,
                "subject_position": subject_position,
                "clean_subject_token": clean_texts[subject_position],
                "corrupt_subject_token": corrupt_texts[subject_position],
                "clean_input_ids": clean_ids,
                "corrupt_input_ids": corrupt_ids,
                "clean_token_texts": clean_texts,
                "corrupt_token_texts": corrupt_texts,
            }
        )
        if len(pairs) == max_pairs:
            break

    pair_ids = [pair["sample_id"] for pair in pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Generated Exp03 pair IDs are not unique; choose unambiguous source IDs.")
    if len(pairs) < min_pairs:
        summary = sorted(
            ((length, len(samples)) for length, samples in by_length.items()),
            key=lambda item: item[0],
        )
        raise ValueError(
            f"Only {len(pairs)} strict one-subject-token pairs could be formed, but "
            f"min_pairs={min_pairs}. Prompt-length source groups: {summary}."
        )

    print(
        f"Built {len(pairs)} strictly aligned pairs: sequence_length={sequence_length}, "
        f"subject_position={subject_position}."
    )
    return pairs


def _tokenize_and_verify_pair_prompt(
    tokenizer: Any,
    prompt: str,
    expected_ids: Sequence[int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask"}
    }
    if "input_ids" not in model_inputs or model_inputs["input_ids"].shape[0] != 1:
        raise RuntimeError("Exp03 expects tokenizer input_ids for exactly one prompt.")
    actual_ids = [int(token_id) for token_id in model_inputs["input_ids"][0].tolist()]
    if actual_ids != list(expected_ids):
        raise RuntimeError(
            f"Tokenizer encode/__call__ mismatch for {prompt!r}: expected {list(expected_ids)}, "
            f"got {actual_ids}."
        )
    return model_inputs


def capture_clean_token_activations(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return clean logits and activations [layers, sequence, hidden]."""
    layers = _get_decoder_layers(model)
    captured: list[torch.Tensor | None] = [None] * len(layers)
    handles = []

    def make_hook(layer_index: int):
        def capture(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if captured[layer_index] is not None:
                raise RuntimeError(f"Clean layer {layer_index + 1} ran more than once.")
            hidden = _hidden_from_layer_output(output)
            if hidden.shape[0] != 1:
                raise ValueError("Exp03 clean capture expects batch size 1.")
            captured[layer_index] = hidden[0].detach().clone()

        return capture

    try:
        for layer_index, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_hook(layer_index)))
        logits = _forward_last_logits(model, model_inputs)
    finally:
        for handle in handles:
            handle.remove()

    missing = [index + 1 for index, activation in enumerate(captured) if activation is None]
    if missing:
        raise RuntimeError(f"Clean forward did not capture decoder layer(s): {missing}.")
    activations = torch.stack([activation for activation in captured if activation is not None], dim=0)
    return logits, activations


def replace_token_in_layer_output(
    output: Any,
    clean_activation: torch.Tensor,
    token_position: int,
) -> Any:
    """Patch one sequence position and preserve Tensor/tuple output structure."""
    hidden = _hidden_from_layer_output(output)
    if not 0 <= token_position < hidden.shape[1]:
        raise IndexError(
            f"token_position {token_position} is outside [0, {hidden.shape[1] - 1}]."
        )
    if clean_activation.ndim != 2 or clean_activation.shape != hidden[:, token_position, :].shape:
        raise ValueError(
            f"Clean activation shape {tuple(clean_activation.shape)} does not match layer token "
            f"shape {tuple(hidden[:, token_position, :].shape)}."
        )
    clean_activation = clean_activation.to(device=hidden.device, dtype=hidden.dtype)
    patched_hidden = torch.cat(
        (
            hidden[:, :token_position, :],
            clean_activation.unsqueeze(1),
            hidden[:, token_position + 1 :, :],
        ),
        dim=1,
    )
    if isinstance(output, torch.Tensor):
        return patched_hidden
    return (patched_hidden, *output[1:])


def forward_with_token_layer_patch(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    layer_index: int,
    token_position: int,
    clean_activation: torch.Tensor,
) -> torch.Tensor:
    layers = _get_decoder_layers(model)
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer_index {layer_index} is outside [0, {len(layers) - 1}].")
    hook_calls = 0

    def patch(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        nonlocal hook_calls
        hook_calls += 1
        return replace_token_in_layer_output(output, clean_activation, token_position)

    handle = layers[layer_index].register_forward_hook(patch)
    try:
        logits = _forward_last_logits(model, model_inputs)
    finally:
        handle.remove()
    if hook_calls != 1:
        raise RuntimeError(
            f"Expected layer {layer_index + 1}, token {token_position} hook to run once; "
            f"it ran {hook_calls} time(s)."
        )
    return logits


def _aggregate_token_label(group: pd.DataFrame) -> str:
    if (group["token_position"] == group["subject_position"]).all():
        return "<subject>"
    texts = set(group["clean_token_text"].astype(str)) | set(group["corrupt_token_text"].astype(str))
    return next(iter(texts)) if len(texts) == 1 else "<variable>"


def build_mean_patch_matrix(sample_results: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    records: list[dict[str, Any]] = []
    for (layer, token_position), group in sample_results.groupby(
        ["layer", "token_position"], sort=True
    ):
        records.append(
            {
                "layer": int(layer),
                "token_position": int(token_position),
                "token_label": _aggregate_token_label(group),
                "n_samples": int(len(group)),
                "mean_recovery": float(group["recovery"].mean()),
                "median_recovery": float(group["recovery"].median()),
                "std_recovery": float(group["recovery"].std()),
                "sem_recovery": float(group["recovery"].sem()),
                "mean_patched_score": float(group["patched_score"].mean()),
                "baseline_valid_rate": float(group["baseline_valid"].mean()),
            }
        )
    mean_results = pd.DataFrame(records, columns=MEAN_COLUMNS)
    layers = sorted(mean_results["layer"].unique())
    positions = sorted(mean_results["token_position"].unique())
    matrix_frame = mean_results.pivot(index="layer", columns="token_position", values="mean_recovery")
    matrix_frame = matrix_frame.reindex(index=layers, columns=positions)
    if matrix_frame.isna().any().any():
        raise ValueError("Mean layer-token grid is incomplete; all aligned pairs must share one shape.")
    return mean_results, matrix_frame.to_numpy(dtype=np.float32)


def save_token_layer_results(
    rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    base_columns = [column for column in SAMPLE_COLUMNS if column not in {"recovery_rank", "is_topk"}]
    sample_results = pd.DataFrame(rows, columns=base_columns)
    if sample_results.empty:
        raise ValueError("No Exp03 result rows were produced.")
    if sample_results.duplicated(["sample_id", "layer", "token_position"]).any():
        raise ValueError("Exp03 result keys (sample_id, layer, token_position) must be unique.")
    sample_results = sample_results.sort_values(
        ["sample_id", "layer", "token_position"], kind="stable"
    ).reset_index(drop=True)
    sample_results["recovery_rank"] = (
        sample_results.groupby("sample_id")["recovery"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    effective_top_k = min(top_k, int(sample_results.groupby("sample_id").size().min()))
    sample_results["is_topk"] = sample_results["recovery_rank"] <= effective_top_k
    sample_results = sample_results[SAMPLE_COLUMNS]

    mean_results, patch_matrix = build_mean_patch_matrix(sample_results)
    topk_results = sample_results.loc[sample_results["is_topk"], TOPK_COLUMNS].copy()
    topk_results = topk_results.sort_values(["sample_id", "recovery_rank"], kind="stable")

    sample_results.to_csv(output_path / "sample_results.csv", index=False, encoding="utf-8")
    mean_results.to_csv(output_path / "mean_patch_matrix.csv", index=False, encoding="utf-8")
    topk_results.to_csv(output_path / "topk_results.csv", index=False, encoding="utf-8")
    np.save(output_path / "patch_matrix.npy", patch_matrix, allow_pickle=False)

    token_meta = (
        mean_results[["token_position", "token_label"]]
        .drop_duplicates()
        .sort_values("token_position")
    )
    x_labels = [
        f"{int(row.token_position)}:{row.token_label}"
        for row in token_meta.itertuples(index=False)
    ]
    num_layers, sequence_length = patch_matrix.shape
    fig_width = max(8.5, 1.25 * sequence_length)
    fig, axis = plt.subplots(figsize=(fig_width, 9.0))
    finite_min = float(np.min(patch_matrix))
    finite_max = float(np.max(patch_matrix))
    norm = TwoSlopeNorm(vmin=min(finite_min, -1e-6), vcenter=0.0, vmax=max(finite_max, 1.0))
    image = axis.imshow(patch_matrix, aspect="auto", origin="lower", cmap="coolwarm", norm=norm)
    axis.set_xticks(np.arange(sequence_length))
    axis.set_xticklabels(x_labels, rotation=35, ha="right")
    axis.set_yticks(np.arange(num_layers))
    axis.set_yticklabels(np.arange(1, num_layers + 1))
    axis.set_xlabel("Token position : token text (0-based)")
    axis.set_ylabel("Patched Transformer layer")
    axis.set_title("Layer × Token Causal Trace (Mean Normalized Recovery)")
    colorbar = fig.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Mean normalized recovery")
    fig.tight_layout()
    fig.savefig(output_path / "causal_trace_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return sample_results, mean_results, patch_matrix, topk_results


def run_prepared_token_layer_experiment(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    output_dir: str | Path,
    top_k: int = 10,
    denominator_epsilon: float = 1e-6,
    min_usable_pairs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")
    if min_usable_pairs < 1:
        raise ValueError("min_usable_pairs must be at least 1.")
    model.eval()
    layers = _get_decoder_layers(model)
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
            sequence_length = int(pair["prompt_num_tokens"])
            if clean_inputs["input_ids"].shape[1] != sequence_length:
                raise RuntimeError(f"Pair {pair['sample_id']} sequence length changed after validation.")

            clean_logits, clean_activations = capture_clean_token_activations(model, clean_inputs)
            expected_shape = (len(layers), sequence_length)
            if clean_activations.shape[:2] != expected_shape:
                raise RuntimeError(
                    f"Clean activation grid for {pair['sample_id']} has shape "
                    f"{tuple(clean_activations.shape[:2])}, expected {expected_shape}."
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
            last_position = sequence_length - 1
            for layer_index in range(len(layers)):
                for token_position in range(sequence_length):
                    clean_activation = clean_activations[layer_index, token_position].unsqueeze(0)
                    patched_logits = forward_with_token_layer_patch(
                        model,
                        corrupt_inputs,
                        layer_index,
                        token_position,
                        clean_activation,
                    )
                    patched_score = contrast_score(patched_logits, clean_answer_id, corrupt_answer_id)
                    recovery = (patched_score - corrupt_score) / denominator

                    # At the final block, token-wise RMSNorm + LM head cannot
                    # propagate a non-last-position patch into last logits.
                    if layer_index == len(layers) - 1:
                        expected_score = clean_score if token_position == last_position else corrupt_score
                        if not math.isclose(
                            patched_score, expected_score, rel_tol=1e-4, abs_tol=1e-3
                        ):
                            raise RuntimeError(
                                f"Final-layer positional invariant failed for {pair['sample_id']} "
                                f"token {token_position}: patched_score={patched_score:.6g}, "
                                f"expected={expected_score:.6g}."
                            )

                    values = (clean_score, corrupt_score, patched_score, denominator, recovery)
                    if not all(math.isfinite(value) for value in values):
                        raise FloatingPointError(
                            f"Non-finite Exp03 metric for {pair['sample_id']} layer "
                            f"{layer_index + 1}, token {token_position}."
                        )
                    clean_token_text = pair["clean_token_texts"][token_position]
                    corrupt_token_text = pair["corrupt_token_texts"][token_position]
                    clean_token_id = int(pair["clean_input_ids"][token_position])
                    corrupt_token_id = int(pair["corrupt_input_ids"][token_position])
                    token_text = (
                        clean_token_text
                        if clean_token_text == corrupt_token_text
                        else f"{clean_token_text}→{corrupt_token_text}"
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
                            "prompt_num_tokens": sequence_length,
                            "subject_position": pair["subject_position"],
                            "clean_subject_token": pair["clean_subject_token"],
                            "corrupt_subject_token": pair["corrupt_subject_token"],
                            "layer": layer_index + 1,
                            "token_position": token_position,
                            "clean_token_id": clean_token_id,
                            "corrupt_token_id": corrupt_token_id,
                            "clean_token_text": clean_token_text,
                            "corrupt_token_text": corrupt_token_text,
                            "token_text": token_text,
                            "token_role": (
                                "subject"
                                if token_position == int(pair["subject_position"])
                                else "template"
                            ),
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
                    f"layer {layer_index + 1:>2}/{len(layers)}, "
                    f"patched {sequence_length} token positions"
                )

            del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations

    if usable_pairs < min_usable_pairs:
        raise ValueError(
            f"Only {usable_pairs} pairs had a usable recovery denominator; "
            f"min_usable_pairs={min_usable_pairs}."
        )
    return save_token_layer_results(rows, output_dir, top_k=top_k)


def run_token_layer_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: torch.device,
    output_dir: str | Path,
    max_pairs: int = 30,
    min_pairs: int = 10,
    top_k: int = 10,
    denominator_epsilon: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame]:
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples, tokenizer, max_pairs=max_pairs, min_pairs=min_pairs
    )
    return run_prepared_token_layer_experiment(
        model,
        tokenizer,
        pairs,
        device,
        output_dir,
        top_k=top_k,
        denominator_epsilon=denominator_epsilon,
        min_usable_pairs=min_pairs,
    )


def main() -> None:
    args = parse_args()
    _validate_exp03_args(args.max_pairs, args.min_pairs, args.top_k)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)

    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and validating strict token alignment...")
    tokenizer = load_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples,
        tokenizer,
        max_pairs=args.max_pairs,
        min_pairs=args.min_pairs,
    )

    sequence_length = int(pairs[0]["prompt_num_tokens"])
    print(f"Loading local model on {device} ({args.dtype})...")
    model = load_model(args.model_path, device, dtype, trust_remote_code=args.trust_remote_code)
    print(
        f"Exp03 will run {len(pairs)} x "
        f"(2 baselines + {model.config.num_hidden_layers} layers x {sequence_length} tokens) forwards."
    )
    sample_results, mean_results, patch_matrix, topk_results = run_prepared_token_layer_experiment(
        model,
        tokenizer,
        pairs,
        device,
        args.output_dir,
        top_k=args.top_k,
        denominator_epsilon=args.denominator_epsilon,
        min_usable_pairs=args.min_pairs,
    )
    output_dir = Path(args.output_dir).resolve()
    print(
        f"Done: {len(sample_results)} cells, mean matrix shape={tuple(patch_matrix.shape)}, "
        f"Top-K rows={len(topk_results)}. Results: {output_dir}"
    )


if __name__ == "__main__":
    main()
