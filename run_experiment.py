"""Run a layer-wise Logit Lens experiment on a local Llama causal LM."""

from __future__ import annotations

import argparse
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Sequence

import torch

from dataset import load_samples
from utils import assert_finite_rows, compute_metrics, prepare_samples, save_results, token_piece


DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode the correct answer from every Llama Transformer layer with the final norm and LM head."
    )
    parser.add_argument("--model_path", required=True, help="Path to a local Hugging Face Llama model directory.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, for example cuda:0 or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float16")
    parser.add_argument(
        "--answer_mode",
        choices=("first_token", "single_token"),
        default="first_token",
        help=(
            "How to handle multi-token answers: evaluate their first continuation token "
            "(default), or skip them in strict single_token mode."
        ),
    )
    parser.add_argument("--dataset_json", default=None, help="Optional JSON list (or {'samples': [...]}) to replace built-ins.")
    parser.add_argument("--output_dir", default="results", help="Directory for CSV and PNG outputs.")
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom model/tokenizer code from the local model directory.",
    )
    return parser.parse_args()


def validate_runtime(device: torch.device, dtype: torch.dtype) -> None:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested, but torch.cuda.is_available() is false.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible."
            )
    elif dtype == torch.float16:
        raise ValueError("float16 is intended for CUDA here; use --dtype float32 for CPU.")


def _import_transformers() -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "transformers is not installed. Run: pip install -r requirements.txt"
        ) from error
    return AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_path: str, trust_remote_code: bool = False) -> Any:
    _, auto_tokenizer = _import_transformers()
    return auto_tokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )


def load_model(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
) -> Any:
    auto_model, _ = _import_transformers()
    # `dtype=` is the non-deprecated name in recent Transformers, while the
    # oldest supported 4.x releases still expect `torch_dtype=`.
    version_parts = package_version("transformers").split(".")[:2]
    transformers_major_minor = tuple(int(part) for part in version_parts)
    dtype_argument = "dtype" if transformers_major_minor >= (4, 56) else "torch_dtype"
    model = auto_model.from_pretrained(
        model_path,
        **{dtype_argument: dtype},
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    if not hasattr(model, "model") or not hasattr(model.model, "norm") or not hasattr(model, "lm_head"):
        raise TypeError("Expected a Llama-style causal LM exposing model.model.norm and model.lm_head.")
    model.to(device)
    model.eval()
    return model


def load_model_and_tokenizer(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Convenience loader; main() loads/validates the tokenizer first."""
    tokenizer = load_tokenizer(model_path, trust_remote_code=trust_remote_code)
    model = load_model(model_path, device, dtype, trust_remote_code=trust_remote_code)
    return model, tokenizer


def collect_raw_last_token_states(
    model: Any,
    model_inputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Return [num_layers, hidden_size] raw post-block states.

    Hugging Face's hidden_states contains embeddings and one entry per block,
    but its final entry is already passed through the model's final RMSNorm.
    A single pre-hook on that norm captures the final raw state; this is not a
    per-layer hook. All earlier raw block states come from output_hidden_states.
    """
    num_layers = int(model.config.num_hidden_layers)
    if "input_ids" not in model_inputs or model_inputs["input_ids"].shape[0] != 1:
        raise ValueError("collect_raw_last_token_states expects exactly one prompt (batch size 1).")
    captured: list[torch.Tensor] = []

    def capture_final_raw(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        if not inputs:
            raise RuntimeError("Final norm pre-hook received no positional input.")
        captured.append(inputs[0][:, -1, :].detach().clone())

    handle = model.model.norm.register_forward_pre_hook(capture_final_raw)
    try:
        outputs = model.model(
            **model_inputs,
            output_hidden_states=True,
            output_attentions=False,
            use_cache=False,
            return_dict=True,
        )
    finally:
        handle.remove()

    hidden_states = outputs.hidden_states
    if hidden_states is None or len(hidden_states) != num_layers + 1:
        actual = None if hidden_states is None else len(hidden_states)
        raise RuntimeError(
            f"Expected embedding + {num_layers} layer states ({num_layers + 1} total), got {actual}."
        )
    if len(captured) != 1:
        raise RuntimeError(f"Expected final norm to run exactly once, but captured {len(captured)} inputs.")

    # hidden_states[0] is the embedding output. Indices 1..N-1 are raw block
    # outputs; index N is final-normalized, so replace it with the hook capture.
    raw_states = [hidden_states[index][:, -1, :] for index in range(1, num_layers)]
    raw_states.append(captured[0])
    stacked = torch.cat(raw_states, dim=0)
    del outputs, hidden_states, captured
    return stacked


def run_experiment(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: torch.device,
    output_dir: str | Path,
    answer_mode: str = "first_token",
) -> tuple[Any, Any]:
    model.eval()
    valid_samples = prepare_samples(samples, tokenizer, answer_mode=answer_mode)
    return run_prepared_experiment(model, tokenizer, valid_samples, device, output_dir)


def run_prepared_experiment(
    model: Any,
    tokenizer: Any,
    valid_samples: Sequence[dict[str, Any]],
    device: torch.device,
    output_dir: str | Path,
) -> tuple[Any, Any]:
    """Run after prepare_samples(), allowing CLI validation before 7B loading."""
    model.eval()
    all_answer_ids = sorted({sample["target_token_id"] for sample in valid_samples})
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for sample_index, sample in enumerate(valid_samples, start=1):
            encoded = tokenizer(sample["prompt"], return_tensors="pt", add_special_tokens=True)
            model_inputs = {
                key: value.to(device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask"}
            }
            if "input_ids" not in model_inputs:
                raise RuntimeError("Tokenizer did not return input_ids.")
            if model_inputs["input_ids"].shape[0] != 1:
                raise RuntimeError("This first version expects one prompt per forward pass.")

            raw_last_states = collect_raw_last_token_states(model, model_inputs)
            # Decode all layers in one small [layers, hidden] operation. Only the
            # final-token residual states survive beyond the backbone forward.
            layer_logits = model.lm_head(model.model.norm(raw_last_states)).float()
            del raw_last_states, model_inputs, encoded

            target_id = int(sample["target_token_id"])
            wrong_ids = [token_id for token_id in all_answer_ids if token_id != target_id]
            for layer_index, logits in enumerate(layer_logits, start=1):
                metrics = compute_metrics(logits, target_id, wrong_ids)
                rows.append(
                    {
                        "sample_id": sample["sample_id"],
                        "prompt": sample["prompt"],
                        "answer": sample["answer"],
                        "answer_num_tokens": sample["answer_num_tokens"],
                        "answer_token_ids": sample["answer_token_ids"],
                        "answer_tokens": sample["answer_tokens"],
                        "target_token_id": target_id,
                        "target_token": sample["target_token"],
                        "layer": layer_index,
                        **metrics,
                        "top1_token": token_piece(tokenizer, int(metrics["top1_token_id"])),
                    }
                )
            del layer_logits
            print(f"[{sample_index:>2}/{len(valid_samples)}] {sample['sample_id']}: {sample['answer']}")

    assert_finite_rows(rows)
    layer_results, mean_results = save_results(rows, output_dir)
    return layer_results, mean_results


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    validate_runtime(device, dtype)
    samples = load_samples(args.dataset_json)
    print(f"Loading tokenizer from {args.model_path!r} and validating answers...")
    tokenizer = load_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    valid_samples = prepare_samples(samples, tokenizer, answer_mode=args.answer_mode)
    print(f"Loading local model on {device} ({args.dtype})...")
    model = load_model(args.model_path, device, dtype, trust_remote_code=args.trust_remote_code)
    layer_results, mean_results = run_prepared_experiment(
        model, tokenizer, valid_samples, device, args.output_dir
    )
    output_dir = Path(args.output_dir).resolve()
    print(
        f"Done: {len(layer_results)} rows from {int(mean_results['n_samples'].iloc[0])} samples "
        f"and {len(mean_results)} layers. Results: {output_dir}"
    )


if __name__ == "__main__":
    main()
