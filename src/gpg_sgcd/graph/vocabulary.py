"""Spatial vocabulary and synonym tables used for GPG grounding and evaluation."""

from __future__ import annotations

from typing import Dict, List, Set

SPATIAL_SYNONYMS: Dict[str, List[str]] = {
    "inside": ["in", "inside", "into", "within"],
    "containing": ["with", "holding", "carrying", "contains", "in"],
    "overlap": ["on", "against", "touching", "over", "with", "near"],
    "disjoint": ["next", "beside", "near", "left", "right", "across", "behind", "front"],
    "above": ["on", "above", "over", "top"],
    "below": ["under", "below", "beneath", "bottom"],
    "left": ["left", "next", "beside"],
    "right": ["right", "next", "beside"],
}

DEFAULT_SPATIAL_EVAL_VOCAB: Set[str] = {
    "left", "right", "above", "below", "inside",
    "on", "under", "next to", "near", "in front of", "behind",
}


def clean_detection_phrase(phrase: str) -> str:
    cleaned = phrase.replace(".", "").strip()
    return cleaned.split()[-1] if cleaned else "object"
