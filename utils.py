"""Token validation, metric calculation, result aggregation, and plotting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch


RESULT_COLUMNS = [
    "sample_id",
    "prompt",
    "answer",
    "answer_num_tokens",
    "answer_token_ids",
    "answer_tokens",
    "target_token_id",
    "target_token",
    "layer",
    "target_logit",
    "target_prob",
    "target_rank",
    "top1_token_id",
    "top1_token",
    "top1_logit",
    "logit_diff",
]

MEAN_COLUMNS = [
    "layer",
    "n_samples",
    "mean_target_logit",
    "mean_target_prob",
    "mean_target_rank",
    "mean_top1_logit",
    "mean_logit_diff",
]


def token_piece(tokenizer: Any, token_id: int) -> str:
    """Return a boundary-preserving vocabulary token string."""
    try:
        piece = tokenizer.convert_ids_to_tokens(int(token_id))
        if piece is not None:
            return str(piece)
    except (AttributeError, TypeError, ValueError):
        pass
    return tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)


def prepare_samples(
    samples: Sequence[dict[str, str]],
    tokenizer: Any,
    answer_mode: str = "first_token",
) -> list[dict[str, Any]]:
    """Validate answer continuations and select the token used by the lens.

    Some Llama tokenizer versions encode a leading space in isolation as an
    extra standalone ``▁`` token, even though the same space is absorbed by
    the answer token when it follows a real prompt. Therefore the authoritative
    answer is the suffix added by ``encode(prompt + answer)``.

    ``first_token`` accepts multi-token answers but evaluates only their first
    continuation token, because one last-prompt-position logit vector predicts
    exactly one next token. ``single_token`` retains the original strict mode.
    """
    if answer_mode not in {"first_token", "single_token"}:
        raise ValueError("answer_mode must be 'first_token' or 'single_token'.")

    valid: list[dict[str, Any]] = []
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    unk_id = getattr(tokenizer, "unk_token_id", None)

    for sample in samples:
        prompt = sample["prompt"]
        answer_text = " " + sample["answer"]
        standalone_ids = tokenizer.encode(answer_text, add_special_tokens=False)
        standalone_pieces = [token_piece(tokenizer, token_id) for token_id in standalone_ids]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        joined_ids = tokenizer.encode(prompt + answer_text, add_special_tokens=False)

        boundary_matches = joined_ids[: len(prompt_ids)] == prompt_ids
        target_ids = joined_ids[len(prompt_ids) :] if boundary_matches else []
        target_pieces = [token_piece(tokenizer, token_id) for token_id in target_ids]

        reason: str | None = None
        if not boundary_matches:
            reason = "token boundary changes when answer is appended to prompt"
        elif answer_mode == "single_token" and len(target_ids) != 1:
            reason = f"answer continuation adds {len(target_ids)} tokens, expected 1"
        elif any(
            token_id in special_ids or (unk_id is not None and token_id == unk_id)
            for token_id in target_ids
        ):
            reason = "answer contains an unknown/special token"
        else:
            # The actual forward enables the tokenizer's model special tokens
            # (normally a BOS-only prefix for Llama-2). Reject a tokenizer that
            # appends a suffix such as EOS: otherwise [:, -1, :] would measure
            # that suffix instead of the final prompt token.
            prompt_model_ids = tokenizer.encode(prompt, add_special_tokens=True)
            joined_model_ids = tokenizer.encode(prompt + answer_text, add_special_tokens=True)
            if joined_model_ids != prompt_model_ids + target_ids:
                reason = "special-token template changes the next-token boundary"

        if reason is not None:
            print(
                f"[skip] {sample['sample_id']}: {answer_text!r} -> "
                f"continuation_ids={target_ids}, pieces={target_pieces!r}; "
                f"standalone_ids={standalone_ids}, standalone_pieces={standalone_pieces!r} "
                f"({reason})"
            )
            continue

        item = dict(sample)
        item["answer_num_tokens"] = len(target_ids)
        item["answer_token_ids"] = json.dumps(target_ids, ensure_ascii=False)
        item["answer_tokens"] = json.dumps(target_pieces, ensure_ascii=False)
        item["target_token_id"] = int(target_ids[0])
        item["target_token"] = target_pieces[0]
        valid.append(item)

    distinct_ids = {sample["target_token_id"] for sample in valid}
    if len(distinct_ids) < 2:
        raise ValueError(
            "Need at least two valid samples with distinct evaluated answer tokens to compute logit_diff."
        )
    multi_token_count = sum(sample["answer_num_tokens"] > 1 for sample in valid)
    print(
        f"Validated {len(valid)}/{len(samples)} samples with {len(distinct_ids)} distinct evaluated "
        f"answer tokens (mode={answer_mode}, multi-token answers={multi_token_count})."
    )
    if answer_mode == "first_token" and multi_token_count:
        print(
            "[note] Multi-token answers are evaluated by their first continuation token only; "
            "this does not score the complete city name."
        )
    return valid


def compute_metrics(
    logits: torch.Tensor,
    target_id: int,
    wrong_ids: Sequence[int],
) -> dict[str, float | int]:
    """Compute metrics from a single vocabulary-logit vector in float32."""
    if logits.ndim != 1:
        raise ValueError(f"Expected a 1-D logits tensor, got shape {tuple(logits.shape)}.")
    logits = logits.float()
    target_logit_tensor = logits[int(target_id)]
    unique_wrong_ids = sorted({int(token_id) for token_id in wrong_ids if int(token_id) != int(target_id)})
    if not unique_wrong_ids:
        raise ValueError("wrong_ids is empty after excluding the target token.")

    top1_logit_tensor, top1_id_tensor = torch.max(logits, dim=0)
    # Competition rank: tied tokens receive the same best possible 1-based rank.
    target_rank = 1 + int(torch.count_nonzero(logits > target_logit_tensor).item())
    target_prob = torch.exp(target_logit_tensor - torch.logsumexp(logits, dim=0))
    wrong_mean = logits[unique_wrong_ids].mean()

    return {
        "target_logit": float(target_logit_tensor.item()),
        "target_prob": float(target_prob.item()),
        "target_rank": target_rank,
        "top1_token_id": int(top1_id_tensor.item()),
        "top1_logit": float(top1_logit_tensor.item()),
        "logit_diff": float((target_logit_tensor - wrong_mean).item()),
    }


def build_mean_results(layer_results: pd.DataFrame) -> pd.DataFrame:
    grouped = layer_results.groupby("layer", sort=True)
    mean_results = grouped.agg(
        n_samples=("sample_id", "size"),
        mean_target_logit=("target_logit", "mean"),
        mean_target_prob=("target_prob", "mean"),
        mean_target_rank=("target_rank", "mean"),
        mean_top1_logit=("top1_logit", "mean"),
        mean_logit_diff=("logit_diff", "mean"),
    ).reset_index()
    return mean_results[MEAN_COLUMNS]


def _plot_metric(
    mean_results: pd.DataFrame,
    y_column: str,
    y_label: str,
    title: str,
    output_path: Path,
    invert_y: bool = False,
) -> None:
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    axis.plot(mean_results["layer"], mean_results[y_column], marker="o", markersize=3, linewidth=1.8)
    axis.set_xlabel("Transformer layer")
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.set_xticks(mean_results["layer"].astype(int).tolist())
    if len(mean_results) > 16:
        for index, label in enumerate(axis.get_xticklabels()):
            label.set_visible(index % 2 == 0 or index == len(mean_results) - 1)
    if invert_y:
        axis.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_results(rows: Sequence[dict[str, Any]], output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    layer_results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if layer_results.empty:
        raise ValueError("No result rows were produced.")
    duplicate_keys = layer_results.duplicated(["sample_id", "layer"])
    if duplicate_keys.any():
        raise ValueError("Result keys (sample_id, layer) must be unique.")
    layer_results = layer_results.sort_values(["sample_id", "layer"], kind="stable").reset_index(drop=True)
    mean_results = build_mean_results(layer_results)

    layer_results.to_csv(output_path / "layer_results.csv", index=False, encoding="utf-8")
    mean_results.to_csv(output_path / "mean_layer_results.csv", index=False, encoding="utf-8")
    _plot_metric(
        mean_results,
        "mean_target_rank",
        "Mean correct-answer rank (lower is better)",
        "Layer -> Mean Correct Answer Rank",
        output_path / "target_rank.png",
        invert_y=True,
    )
    _plot_metric(
        mean_results,
        "mean_logit_diff",
        "Mean correct-vs-wrong logit difference",
        "Layer -> Mean Correct-vs-Wrong Logit Difference",
        output_path / "logit_diff.png",
    )
    return layer_results, mean_results


def assert_finite_rows(rows: Sequence[dict[str, Any]]) -> None:
    for row in rows:
        for key in ("target_logit", "target_prob", "top1_logit", "logit_diff"):
            if not math.isfinite(float(row[key])):
                raise FloatingPointError(f"Non-finite {key} for {row['sample_id']} layer {row['layer']}.")
        if not 0.0 <= float(row["target_prob"]) <= 1.0:
            raise FloatingPointError(
                f"Probability out of range for {row['sample_id']} layer {row['layer']}."
            )
