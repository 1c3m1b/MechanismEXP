"""Built-in data and JSON loading for the capital-city experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


BUILTIN_SAMPLES: list[dict[str, str]] = [
    {"id": "france", "country": "France", "answer": "Paris"},
    {"id": "germany", "country": "Germany", "answer": "Berlin"},
    {"id": "italy", "country": "Italy", "answer": "Rome"},
    {"id": "japan", "country": "Japan", "answer": "Tokyo"},
    {"id": "united_kingdom", "country": "the United Kingdom", "answer": "London"},
    {"id": "spain", "country": "Spain", "answer": "Madrid"},
    {"id": "portugal", "country": "Portugal", "answer": "Lisbon"},
    {"id": "austria", "country": "Austria", "answer": "Vienna"},
    {"id": "greece", "country": "Greece", "answer": "Athens"},
    {"id": "ireland", "country": "Ireland", "answer": "Dublin"},
    {"id": "norway", "country": "Norway", "answer": "Oslo"},
    {"id": "sweden", "country": "Sweden", "answer": "Stockholm"},
    {"id": "finland", "country": "Finland", "answer": "Helsinki"},
    {"id": "poland", "country": "Poland", "answer": "Warsaw"},
    {"id": "czech_republic", "country": "the Czech Republic", "answer": "Prague"},
    {"id": "russia", "country": "Russia", "answer": "Moscow"},
    {"id": "china", "country": "China", "answer": "Beijing"},
    {"id": "south_korea", "country": "South Korea", "answer": "Seoul"},
    {"id": "egypt", "country": "Egypt", "answer": "Cairo"},
    {"id": "turkey", "country": "Turkey", "answer": "Ankara"},
    {"id": "iraq", "country": "Iraq", "answer": "Baghdad"},
    {"id": "iran", "country": "Iran", "answer": "Tehran"},
    {"id": "canada", "country": "Canada", "answer": "Ottawa"},
    {"id": "australia", "country": "Australia", "answer": "Canberra"},
    {"id": "cuba", "country": "Cuba", "answer": "Havana"},
    {"id": "peru", "country": "Peru", "answer": "Lima"},
    {"id": "chile", "country": "Chile", "answer": "Santiago"},
    {"id": "kenya", "country": "Kenya", "answer": "Nairobi"},
    {"id": "thailand", "country": "Thailand", "answer": "Bangkok"},
    {"id": "vietnam", "country": "Vietnam", "answer": "Hanoi"},
]


def _normalise_sample(raw: Any, index: int) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"Sample {index} must be a JSON object, got {type(raw).__name__}.")

    answer = raw.get("answer")
    if not isinstance(answer, str) or not answer or answer != answer.strip():
        raise ValueError(f"Sample {index} has an empty or untrimmed 'answer'.")

    prompt = raw.get("prompt")
    country = raw.get("country")
    if prompt is None:
        if not isinstance(country, str) or not country.strip():
            raise ValueError(f"Sample {index} needs either a non-empty 'prompt' or 'country'.")
        prompt = f"The capital of {country.strip()} is"
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(f"Sample {index} has an invalid 'prompt'.")
    if prompt != prompt.rstrip():
        raise ValueError(
            f"Sample {index} prompt must not end in whitespace; the answer token adds its own leading space."
        )

    sample_id = raw.get("id", raw.get("sample_id", f"sample_{index:03d}"))
    if not isinstance(sample_id, (str, int)) or str(sample_id) == "":
        raise ValueError(f"Sample {index} has an invalid 'id'.")
    return {"sample_id": str(sample_id), "prompt": prompt, "answer": answer}


def normalise_samples(raw_samples: Iterable[Any]) -> list[dict[str, str]]:
    samples = [_normalise_sample(raw, index) for index, raw in enumerate(raw_samples)]
    ids = [sample["sample_id"] for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Sample IDs must be unique.")
    if not samples:
        raise ValueError("Dataset is empty.")
    return samples


def load_samples(json_path: str | Path | None = None) -> list[dict[str, str]]:
    """Load built-in samples, or a JSON list / {"samples": [...]} document."""
    if json_path is None:
        return normalise_samples(BUILTIN_SAMPLES)

    path = Path(json_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        if "samples" not in payload:
            raise ValueError("A JSON object dataset must contain a 'samples' list.")
        payload = payload["samples"]
    if not isinstance(payload, list):
        raise ValueError("Dataset JSON must be a list or an object containing a 'samples' list.")
    return normalise_samples(payload)

