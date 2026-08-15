"""Exp04: layer-wise self-attention versus MLP activation patching."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from dataset import load_samples
from exp02_layer_patch import (
    _forward_last_logits,
    _get_decoder_layers,
    _hidden_from_layer_output,
    _validate_pair_limits,
    contrast_score,
)
from exp03_token_layer_patch import (
    _tokenize_and_verify_pair_prompt,
    build_strict_aligned_pairs,
)
from run_experiment import DTYPES, load_model, load_tokenizer, validate_runtime
from utils import prepare_samples


Component = Literal["attention", "mlp"]
PatchPosition = Literal["last", "subject"]
COMPONENTS: tuple[Component, ...] = ("attention", "mlp")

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
    "patch_position",
    "token_position",
    "clean_token_text",
    "corrupt_token_text",
    "layer",
    "component",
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
    "component",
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
            "Patch clean self-attention or MLP outputs into a corrupted Llama run, "
            "one component and Transformer layer at a time."
        )
    )
    parser.add_argument("--model_path", required=True, help="Local Hugging Face Llama directory.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--dataset_json",
        default=None,
        help="Optional Exp01-style JSON dataset; Exp03-aligned pairs are formed automatically.",
    )
    parser.add_argument(
        "--output_dir",
        default="results/exp04_component_patch",
        help="Directory for Exp04 CSV and PNG outputs.",
    )
    parser.add_argument("--max_pairs", type=int, default=30, help="Maximum aligned pairs (1-30).")
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=10,
        help="Fail before model loading unless this many strictly aligned pairs exist.",
    )
    parser.add_argument(
        "--patch_position",
        choices=("last", "subject"),
        default="last",
        help="Patch the final prompt token (default) or the aligned one-token subject.",
    )
    parser.add_argument(
        "--denominator_epsilon",
        type=float,
        default=1e-6,
        help="Skip a pair if abs(clean_score-corrupt_score) is at or below this value.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from the local model directory.",
    )
    return parser.parse_args()


def _validate_patch_position(patch_position: str) -> PatchPosition:
    if patch_position not in {"last", "subject"}:
        raise ValueError("patch_position must be 'last' or 'subject'.")
    return patch_position  # type: ignore[return-value]


def _component_module(layer: Any, component: Component) -> Any:
    attribute = "self_attn" if component == "attention" else "mlp"
    module = getattr(layer, attribute, None)
    if module is None or not hasattr(module, "register_forward_hook"):
        raise TypeError(f"Expected every LlamaDecoderLayer to expose a hookable {attribute} module.")
    return module


def replace_component_token_output(
    output: Any,
    clean_activation: torch.Tensor,
    token_position: int,
) -> Any:
    """Replace one component-output token and retain Tensor/tuple structure."""
    hidden = _hidden_from_layer_output(output)
    if not 0 <= token_position < hidden.shape[1]:
        raise IndexError(
            f"token_position {token_position} is outside [0, {hidden.shape[1] - 1}]."
        )
    expected = hidden[:, token_position, :]
    if clean_activation.ndim != 2 or clean_activation.shape != expected.shape:
        raise ValueError(
            f"Clean activation shape {tuple(clean_activation.shape)} does not match component "
            f"token shape {tuple(expected.shape)}."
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


def capture_clean_component_activations(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    token_position: int,
) -> tuple[torch.Tensor, dict[Component, list[torch.Tensor]]]:
    """Run clean once and capture each layer's attention/MLP output at one token."""
    layers = _get_decoder_layers(model)
    captured: dict[Component, list[torch.Tensor | None]] = {
        component: [None] * len(layers) for component in COMPONENTS
    }
    handles = []

    def make_hook(component: Component, layer_index: int):
        def capture(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if captured[component][layer_index] is not None:
                raise RuntimeError(
                    f"Clean {component} module in layer {layer_index + 1} ran more than once."
                )
            hidden = _hidden_from_layer_output(output)
            if hidden.shape[0] != 1:
                raise ValueError("Exp04 clean capture expects batch size 1.")
            if not 0 <= token_position < hidden.shape[1]:
                raise IndexError(
                    f"token_position {token_position} is outside [0, {hidden.shape[1] - 1}]."
                )
            captured[component][layer_index] = hidden[:, token_position, :].detach().clone()

        return capture

    try:
        for layer_index, layer in enumerate(layers):
            for component in COMPONENTS:
                handles.append(
                    _component_module(layer, component).register_forward_hook(
                        make_hook(component, layer_index)
                    )
                )
        logits = _forward_last_logits(model, model_inputs)
    finally:
        for handle in handles:
            handle.remove()

    missing = [
        f"layer {layer_index + 1} {component}"
        for component in COMPONENTS
        for layer_index, activation in enumerate(captured[component])
        if activation is None
    ]
    if missing:
        raise RuntimeError(f"Clean forward did not capture component(s): {missing}.")
    result: dict[Component, list[torch.Tensor]] = {
        component: [
            activation for activation in captured[component] if activation is not None
        ]
        for component in COMPONENTS
    }
    return logits, result


def forward_with_component_patch(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
    layer_index: int,
    component: Component,
    token_position: int,
    clean_activation: torch.Tensor,
) -> torch.Tensor:
    """Patch one component output during one corrupted forward."""
    layers = _get_decoder_layers(model)
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}.")
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer_index {layer_index} is outside [0, {len(layers) - 1}].")
    hook_calls = 0

    def patch(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        nonlocal hook_calls
        hook_calls += 1
        return replace_component_token_output(output, clean_activation, token_position)

    module = _component_module(layers[layer_index], component)
    handle = module.register_forward_hook(patch)
    try:
        logits = _forward_last_logits(model, model_inputs)
    finally:
        handle.remove()
    if hook_calls != 1:
        raise RuntimeError(
            f"Expected layer {layer_index + 1} {component} hook to run once, "
            f"but it ran {hook_calls} time(s)."
        )
    return logits


def build_mean_component_results(sample_results: pd.DataFrame) -> pd.DataFrame:
    grouped = sample_results.groupby(["layer", "component"], sort=True)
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


def _draw_component_curve(
    mean_results: pd.DataFrame,
    component: Component,
    output_path: Path,
) -> None:
    component_results = mean_results.loc[mean_results["component"] == component].sort_values(
        "layer"
    )
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    layers = component_results["layer"].to_numpy()
    recovery = component_results["mean_recovery"].to_numpy()
    sem = component_results["sem_recovery"].fillna(0.0).to_numpy()
    color = "tab:blue" if component == "attention" else "tab:orange"
    label = "Self-attention" if component == "attention" else "MLP"
    axis.plot(layers, recovery, marker="o", markersize=3.5, linewidth=1.8, color=color)
    axis.fill_between(layers, recovery - sem, recovery + sem, color=color, alpha=0.18)
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.55)
    axis.axhline(1.0, color="tab:green", linewidth=1.0, linestyle="--", alpha=0.7)
    axis.set_xlabel("Patched Transformer layer")
    axis.set_ylabel("Normalized clean-answer recovery")
    axis.set_title(f"{label} Output Activation Patching")
    axis.set_xticks(layers.tolist())
    if len(layers) > 16:
        for index, tick_label in enumerate(axis.get_xticklabels()):
            tick_label.set_visible(index % 2 == 0 or index == len(layers) - 1)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_component_results(
    rows: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    sample_results = pd.DataFrame(rows, columns=SAMPLE_COLUMNS)
    if sample_results.empty:
        raise ValueError("No Exp04 result rows were produced.")
    keys = ["sample_id", "layer", "component"]
    if sample_results.duplicated(keys).any():
        raise ValueError(f"Exp04 result keys {tuple(keys)} must be unique.")
    sample_results = sample_results.sort_values(keys, kind="stable").reset_index(drop=True)
    mean_results = build_mean_component_results(sample_results)
    sample_results.to_csv(output_path / "component_results.csv", index=False, encoding="utf-8")

    _draw_component_curve(
        mean_results, "attention", output_path / "attention_recovery.png"
    )
    _draw_component_curve(mean_results, "mlp", output_path / "mlp_recovery.png")

    fig, axis = plt.subplots(figsize=(9.0, 5.4))
    for component, color, label in (
        ("attention", "tab:blue", "Self-attention"),
        ("mlp", "tab:orange", "MLP"),
    ):
        group = mean_results.loc[mean_results["component"] == component].sort_values("layer")
        axis.plot(
            group["layer"],
            group["mean_recovery"],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=color,
            label=label,
        )
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.55)
    axis.axhline(1.0, color="tab:green", linewidth=1.0, linestyle="--", alpha=0.7)
    layers = sorted(mean_results["layer"].unique())
    axis.set_xticks(layers)
    if len(layers) > 16:
        for index, tick_label in enumerate(axis.get_xticklabels()):
            tick_label.set_visible(index % 2 == 0 or index == len(layers) - 1)
    axis.set_xlabel("Patched Transformer layer")
    axis.set_ylabel("Mean normalized recovery")
    axis.set_title("Attention vs MLP Component Patching")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path / "component_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return sample_results, mean_results


def run_prepared_component_patch_experiment(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    device: torch.device,
    output_dir: str | Path,
    patch_position: PatchPosition = "last",
    denominator_epsilon: float = 1e-6,
    min_usable_pairs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run two component patches per Transformer layer for every aligned pair."""
    patch_position = _validate_patch_position(patch_position)
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")
    if min_usable_pairs < 1:
        raise ValueError("min_usable_pairs must be at least 1.")
    model.eval()
    layers = _get_decoder_layers(model)
    # Validate the Llama component structure before the expensive first forward.
    for layer in layers:
        for component in COMPONENTS:
            _component_module(layer, component)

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
            token_position = (
                sequence_length - 1
                if patch_position == "last"
                else int(pair["subject_position"])
            )
            if not 0 <= token_position < sequence_length:
                raise RuntimeError(
                    f"Pair {pair['sample_id']} has invalid patch token position {token_position}."
                )

            clean_logits, clean_activations = capture_clean_component_activations(
                model, clean_inputs, token_position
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
            for layer_index in range(len(layers)):
                for component in COMPONENTS:
                    patched_logits = forward_with_component_patch(
                        model,
                        corrupt_inputs,
                        layer_index,
                        component,
                        token_position,
                        clean_activations[component][layer_index],
                    )
                    patched_score = contrast_score(
                        patched_logits, clean_answer_id, corrupt_answer_id
                    )
                    recovery = (patched_score - corrupt_score) / denominator
                    values = (clean_score, corrupt_score, patched_score, denominator, recovery)
                    if not all(math.isfinite(value) for value in values):
                        raise FloatingPointError(
                            f"Non-finite Exp04 metric for {pair['sample_id']} layer "
                            f"{layer_index + 1} {component}."
                        )
                    clean_token_text = pair["clean_token_texts"][token_position]
                    corrupt_token_text = pair["corrupt_token_texts"][token_position]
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
                            "subject_position": int(pair["subject_position"]),
                            "patch_position": patch_position,
                            "token_position": token_position,
                            "clean_token_text": clean_token_text,
                            "corrupt_token_text": corrupt_token_text,
                            "layer": layer_index + 1,
                            "component": component,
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
                f"patched {len(layers)} layers x 2 components at token {token_position}, "
                f"denominator={denominator:.4f}"
            )
            del clean_inputs, corrupt_inputs, clean_logits, corrupt_logits, clean_activations

    if usable_pairs < min_usable_pairs:
        raise ValueError(
            f"Only {usable_pairs} pairs had a usable recovery denominator; "
            f"min_usable_pairs={min_usable_pairs}."
        )
    return save_component_results(rows, output_dir)


def run_component_patch_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: torch.device,
    output_dir: str | Path,
    max_pairs: int = 30,
    min_pairs: int = 10,
    patch_position: PatchPosition = "last",
    denominator_epsilon: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate samples, build Exp03-aligned pairs, run Exp04, and save results."""
    _validate_pair_limits(max_pairs, min_pairs)
    patch_position = _validate_patch_position(patch_position)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode="single_token")
    pairs = build_strict_aligned_pairs(
        valid_samples, tokenizer, max_pairs=max_pairs, min_pairs=min_pairs
    )
    return run_prepared_component_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        output_dir,
        patch_position=patch_position,
        denominator_epsilon=denominator_epsilon,
        min_usable_pairs=min_pairs,
    )


def main() -> None:
    args = parse_args()
    _validate_pair_limits(args.max_pairs, args.min_pairs)
    patch_position = _validate_patch_position(args.patch_position)
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)

    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and validating Exp03 alignment...")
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
    print(
        f"Exp04 will run {len(pairs)} x (2 baselines + "
        f"{model.config.num_hidden_layers} layers x 2 components) forwards; "
        f"patch_position={patch_position}."
    )
    sample_results, mean_results = run_prepared_component_patch_experiment(
        model,
        tokenizer,
        pairs,
        device,
        args.output_dir,
        patch_position=patch_position,
        denominator_epsilon=args.denominator_epsilon,
        min_usable_pairs=args.min_pairs,
    )
    output_dir = Path(args.output_dir).resolve()
    print(
        f"Done: {len(sample_results)} component rows from "
        f"{int(mean_results['n_samples'].iloc[0])} pairs. Results: {output_dir}"
    )


if __name__ == "__main__":
    main()
