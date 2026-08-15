"""Exp02: layer-wise activation patching for factual capital prompts."""

from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from dataset import load_samples
from run_experiment import DTYPES, load_model, load_tokenizer, validate_runtime
from utils import prepare_samples


CAPITAL_PROMPT_PATTERN = re.compile(r"^The capital of .+ is$")
SAMPLE_COLUMNS = [
    "sample_id",
    "clean_prompt",
    "corrupt_prompt",
    "clean_answer",
    "corrupt_answer",
    "clean_answer_token_id",
    "corrupt_answer_token_id",
    "prompt_num_tokens",
    "layer",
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
            "Causally patch the clean last-token residual stream into a corrupted "
            "Llama run, one Transformer layer at a time."
        )
    )
    parser.add_argument("--model_path", required=True, help="Local Hugging Face Llama model directory.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, for example cuda:0 or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--dataset_json",
        default=None,
        help="Optional Exp01-style JSON dataset; valid samples are paired automatically.",
    )
    parser.add_argument(
        "--output_dir",
        default="results/exp02_layer_patch",
        help="Directory for Exp02 CSV and PNG outputs.",
    )
    parser.add_argument(
        "--max_pairs",
        type=int,
        default=30,
        help="Maximum number of equal-length clean/corrupt pairs (1-30).",
    )
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=10,
        help="Fail before model loading unless at least this many pairs can be formed.",
    )
    parser.add_argument(
        "--denominator_epsilon",
        type=float,
        default=1e-6,
        help="Skip a pair if abs(clean_score - corrupt_score) is at or below this positive value.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from the local model directory.",
    )
    return parser.parse_args()


def _validate_pair_limits(max_pairs: int, min_pairs: int) -> None:
    if not 1 <= max_pairs <= 30:
        raise ValueError("max_pairs must be between 1 and 30.")
    if not 1 <= min_pairs <= max_pairs:
        raise ValueError("min_pairs must be between 1 and max_pairs.")


def build_equal_length_pairs(
    valid_samples: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_pairs: int = 30,
    min_pairs: int = 10,
) -> list[dict[str, Any]]:
    """Create balanced cyclic pairs within exact tokenized-prompt-length groups."""
    _validate_pair_limits(max_pairs, min_pairs)
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for sample in valid_samples:
        prompt = sample["prompt"]
        if CAPITAL_PROMPT_PATTERN.fullmatch(prompt) is None:
            print(
                f"[skip pair source] {sample['sample_id']}: prompt does not match "
                "'The capital of <entity> is'."
            )
            continue
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            print(f"[skip pair source] {sample['sample_id']}: tokenized prompt is empty.")
            continue
        item = dict(sample)
        item["prompt_num_tokens"] = len(prompt_ids)
        groups[len(prompt_ids)].append(item)

    pairs: list[dict[str, Any]] = []
    for prompt_length, group in groups.items():
        if len(group) < 2:
            only = group[0]
            print(
                f"[skip pair source] {only['sample_id']}: no other valid sample has "
                f"prompt_num_tokens={prompt_length}."
            )
            continue

        # Cyclic pairing uses every retained item once as clean and once as
        # corrupt, avoiding an arbitrary single corruption dominating results.
        for index, clean in enumerate(group):
            corrupt = next(
                (
                    group[(index + offset) % len(group)]
                    for offset in range(1, len(group))
                    if group[(index + offset) % len(group)]["prompt"] != clean["prompt"]
                    and group[(index + offset) % len(group)]["target_token_id"]
                    != clean["target_token_id"]
                ),
                None,
            )
            if corrupt is None:
                print(
                    f"[skip pair source] {clean['sample_id']}: no same-length sample has both "
                    "a different prompt and a different answer token."
                )
                continue
            pairs.append(
                {
                    "sample_id": f"{clean['sample_id']}__vs__{corrupt['sample_id']}",
                    "clean_prompt": clean["prompt"],
                    "corrupt_prompt": corrupt["prompt"],
                    "clean_answer": clean["answer"],
                    "corrupt_answer": corrupt["answer"],
                    "clean_answer_token_id": int(clean["target_token_id"]),
                    "corrupt_answer_token_id": int(corrupt["target_token_id"]),
                    "prompt_num_tokens": prompt_length,
                }
            )
            if len(pairs) == max_pairs:
                break
        if len(pairs) == max_pairs:
            break

    pair_ids = [pair["sample_id"] for pair in pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Generated Exp02 pair IDs are not unique; choose unambiguous source IDs.")

    if len(pairs) < min_pairs:
        group_sizes = {length: len(group) for length, group in sorted(groups.items())}
        raise ValueError(
            f"Only {len(pairs)} equal-length pairs could be formed, but min_pairs={min_pairs}. "
            f"Prompt-length group sizes: {group_sizes}."
        )
    print(
        f"Built {len(pairs)} clean/corrupt pairs from token-length groups "
        f"{sorted({pair['prompt_num_tokens'] for pair in pairs})}."
    )
    return pairs


def _get_decoder_layers(model: Any) -> Sequence[Any]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise TypeError("Expected a Llama-style model exposing model.model.layers.")
    num_layers = int(model.config.num_hidden_layers)
    if len(layers) != num_layers:
        raise RuntimeError(f"config declares {num_layers} layers, but model.model.layers has {len(layers)}.")
    return layers


def _hidden_from_layer_output(output: Any) -> torch.Tensor:
    """Return the residual tensor from a LlamaDecoderLayer output."""
    if isinstance(output, torch.Tensor):
        hidden = output
    elif isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        hidden = output[0]
    else:
        raise TypeError(
            "Expected LlamaDecoderLayer output to be a Tensor or a non-empty tuple "
            "whose first element is a Tensor."
        )
    if hidden.ndim != 3:
        raise ValueError(f"Expected layer hidden state [batch, sequence, hidden], got {tuple(hidden.shape)}.")
    return hidden


def replace_last_token_in_layer_output(output: Any, clean_activation: torch.Tensor) -> Any:
    """Patch only the final sequence position while preserving output structure."""
    hidden = _hidden_from_layer_output(output)
    if clean_activation.ndim != 2 or clean_activation.shape != hidden[:, -1, :].shape:
        raise ValueError(
            f"Clean activation shape {tuple(clean_activation.shape)} does not match "
            f"layer last-token shape {tuple(hidden[:, -1, :].shape)}."
        )
    clean_activation = clean_activation.to(device=hidden.device, dtype=hidden.dtype)
    patched_hidden = torch.cat((hidden[:, :-1, :], clean_activation.unsqueeze(1)), dim=1)

    if isinstance(output, torch.Tensor):
        return patched_hidden
    # LlamaDecoderLayer uses a plain tuple. Retain every auxiliary element
    # (attention weights/cache when enabled) without modification.
    return (patched_hidden, *output[1:])


def _tokenize_prompt(tokenizer: Any, prompt: str, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask"}
    }
    if "input_ids" not in model_inputs or model_inputs["input_ids"].shape[0] != 1:
        raise RuntimeError("Exp02 expects tokenizer input_ids for exactly one prompt.")
    return model_inputs


def _forward_last_logits(model: Any, model_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run the backbone and project only the final-position hidden state."""
    outputs = model.model(
        **model_inputs,
        output_hidden_states=False,
        output_attentions=False,
        use_cache=False,
        return_dict=True,
    )
    logits = model.lm_head(outputs.last_hidden_state[:, -1, :]).float()
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise RuntimeError(f"Expected final logits [1, vocab], got {tuple(logits.shape)}.")
    return logits


def capture_clean_activations(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run clean once and capture every layer's last-token residual output."""
    layers = _get_decoder_layers(model)
    captured: list[torch.Tensor | None] = [None] * len(layers)
    handles = []

    def make_hook(layer_index: int):
        def capture(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if captured[layer_index] is not None:
                raise RuntimeError(f"Clean layer {layer_index + 1} ran more than once.")
            hidden = _hidden_from_layer_output(output)
            captured[layer_index] = hidden[:, -1, :].detach().clone()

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
    return logits, [activation for activation in captured if activation is not None]


def forward_with_layer_patch(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    layer_index: int,
    clean_activation: torch.Tensor,
) -> torch.Tensor:
    """Patch one decoder layer (zero-based index) during a corrupted forward."""
    layers = _get_decoder_layers(model)
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer_index {layer_index} is outside [0, {len(layers) - 1}].")
    hook_calls = 0

    def patch(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        nonlocal hook_calls
        hook_calls += 1
        return replace_last_token_in_layer_output(output, clean_activation)

    handle = layers[layer_index].register_forward_hook(patch)
    try:
        logits = _forward_last_logits(model, model_inputs)
    finally:
        handle.remove()
    if hook_calls != 1:
        raise RuntimeError(
            f"Expected patched layer {layer_index + 1} to run once, but hook ran {hook_calls} time(s)."
        )
    return logits


def contrast_score(logits: torch.Tensor, clean_answer_id: int, corrupt_answer_id: int) -> float:
    """Return logit(clean answer) - logit(corrupt answer)."""
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError(f"Expected logits [1, vocab], got {tuple(logits.shape)}.")
    score = logits[0, int(clean_answer_id)] - logits[0, int(corrupt_answer_id)]
    return float(score.item())


def build_mean_patch_results(sample_results: pd.DataFrame) -> pd.DataFrame:
    grouped = sample_results.groupby("layer", sort=True)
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


def save_patch_results(
    rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    sample_results = pd.DataFrame(rows, columns=SAMPLE_COLUMNS)
    if sample_results.empty:
        raise ValueError("No Exp02 result rows were produced.")
    if sample_results.duplicated(["sample_id", "layer"]).any():
        raise ValueError("Exp02 result keys (sample_id, layer) must be unique.")
    sample_results = sample_results.sort_values(["sample_id", "layer"], kind="stable").reset_index(
        drop=True
    )
    mean_results = build_mean_patch_results(sample_results)

    sample_results.to_csv(output_path / "sample_results.csv", index=False, encoding="utf-8")
    mean_results.to_csv(output_path / "mean_layer_recovery.csv", index=False, encoding="utf-8")

    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    layers = mean_results["layer"].to_numpy()
    recovery = mean_results["mean_recovery"].to_numpy()
    sem = mean_results["sem_recovery"].fillna(0.0).to_numpy()
    axis.plot(layers, recovery, marker="o", markersize=3.5, linewidth=1.8, label="Mean recovery")
    axis.fill_between(layers, recovery - sem, recovery + sem, alpha=0.18, label="±1 SEM")
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.55)
    axis.axhline(1.0, color="tab:green", linewidth=1.0, linestyle="--", alpha=0.7)
    axis.set_xlabel("Patched Transformer layer")
    axis.set_ylabel("Normalized clean-answer recovery")
    axis.set_title("Layer-wise Last-token Activation Patching")
    axis.grid(True, alpha=0.3)
    axis.set_xticks(layers.tolist())
    if len(layers) > 16:
        for index, label in enumerate(axis.get_xticklabels()):
            label.set_visible(index % 2 == 0 or index == len(layers) - 1)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "layer_recovery.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return sample_results, mean_results


def run_prepared_layer_patch_experiment(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    output_dir: str | Path,
    denominator_epsilon: float = 1e-6,
    min_usable_pairs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run clean/corrupt baselines and one corrupted patch per layer and pair."""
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
            clean_inputs = _tokenize_prompt(tokenizer, pair["clean_prompt"], device)
            corrupt_inputs = _tokenize_prompt(tokenizer, pair["corrupt_prompt"], device)
            clean_length = int(clean_inputs["input_ids"].shape[1])
            corrupt_length = int(corrupt_inputs["input_ids"].shape[1])
            if clean_length != corrupt_length or clean_length != int(pair["prompt_num_tokens"]):
                raise RuntimeError(
                    f"Pair {pair['sample_id']} token length changed after validation: "
                    f"clean={clean_length}, corrupt={corrupt_length}, expected={pair['prompt_num_tokens']}."
                )

            clean_logits, clean_activations = capture_clean_activations(model, clean_inputs)
            corrupt_logits = _forward_last_logits(model, corrupt_inputs)
            clean_answer_id = int(pair["clean_answer_token_id"])
            corrupt_answer_id = int(pair["corrupt_answer_token_id"])
            clean_score = contrast_score(clean_logits, clean_answer_id, corrupt_answer_id)
            corrupt_score = contrast_score(corrupt_logits, clean_answer_id, corrupt_answer_id)
            denominator = clean_score - corrupt_score

            if not math.isfinite(denominator) or abs(denominator) <= denominator_epsilon:
                print(
                    f"[skip pair] {pair['sample_id']}: clean_score-corrupt_score={denominator:.6g} "
                    f"is below epsilon={denominator_epsilon:.6g}."
                )
                del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations
                continue

            clean_prefers_clean = clean_score > 0.0
            corrupt_prefers_corrupt = corrupt_score < 0.0
            baseline_valid = clean_prefers_clean and corrupt_prefers_corrupt
            if not baseline_valid:
                print(
                    f"[warn pair] {pair['sample_id']}: baseline signs are atypical "
                    f"(clean_score={clean_score:.4f}, corrupt_score={corrupt_score:.4f}); "
                    "recovery is retained but should be interpreted cautiously."
                )

            usable_pairs += 1
            for layer_index, clean_activation in enumerate(clean_activations):
                patched_logits = forward_with_layer_patch(
                    model,
                    corrupt_inputs,
                    layer_index,
                    clean_activation,
                )
                patched_score = contrast_score(patched_logits, clean_answer_id, corrupt_answer_id)
                recovery = (patched_score - corrupt_score) / denominator
                if layer_index == len(layers) - 1 and not math.isclose(
                    patched_score, clean_score, rel_tol=1e-4, abs_tol=1e-3
                ):
                    raise RuntimeError(
                        f"Final-layer patch invariant failed for {pair['sample_id']}: "
                        f"patched_score={patched_score:.6g}, clean_score={clean_score:.6g}. "
                        "Patching the final block output should reproduce the clean final-position logits."
                    )
                values = (clean_score, corrupt_score, patched_score, denominator, recovery)
                if not all(math.isfinite(value) for value in values):
                    raise FloatingPointError(
                        f"Non-finite Exp02 metric for {pair['sample_id']} layer {layer_index + 1}."
                    )
                rows.append(
                    {
                        **pair,
                        "layer": layer_index + 1,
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
                f"{len(layers)} patched layers, denominator={denominator:.4f}"
            )
            del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations

    if usable_pairs < min_usable_pairs:
        raise ValueError(
            f"Only {usable_pairs} pairs had a usable recovery denominator; "
            f"min_usable_pairs={min_usable_pairs}."
        )
    return save_patch_results(rows, output_dir)


def run_layer_patch_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: torch.device,
    output_dir: str | Path,
    max_pairs: int = 30,
    min_pairs: int = 10,
    denominator_epsilon: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience API for validation, pairing, execution, and saving."""
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_equal_length_pairs(valid_samples, tokenizer, max_pairs=max_pairs, min_pairs=min_pairs)
    return run_prepared_layer_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        output_dir,
        denominator_epsilon=denominator_epsilon,
        min_usable_pairs=min_pairs,
    )


def main() -> None:
    args = parse_args()
    _validate_pair_limits(args.max_pairs, args.min_pairs)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)

    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and validating strict single-token answers...")
    tokenizer = load_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_equal_length_pairs(
        valid_samples,
        tokenizer,
        max_pairs=args.max_pairs,
        min_pairs=args.min_pairs,
    )

    print(f"Loading local model on {device} ({args.dtype})...")
    model = load_model(args.model_path, device, dtype, trust_remote_code=args.trust_remote_code)
    sample_results, mean_results = run_prepared_layer_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        args.output_dir,
        denominator_epsilon=args.denominator_epsilon,
        min_usable_pairs=args.min_pairs,
    )
    output_dir = Path(args.output_dir).resolve()
    print(
        f"Done: {len(sample_results)} rows from "
        f"{int(mean_results['n_samples'].iloc[0])} pairs and {len(mean_results)} layers. "
        f"Results: {output_dir}"
    )


if __name__ == "__main__":
    main()
