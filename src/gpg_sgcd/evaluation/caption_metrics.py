"""Standard N-gram image captioning metrics (BLEU-1, BLEU-4, ROUGE-L, CIDEr-D) + Jaccard overlap."""

from __future__ import annotations

import logging
import re
from typing import Dict, List

logger = logging.getLogger(__name__)


def evaluate_captions(
    hypotheses: Dict[str, List[str]],
    references: Dict[str, List[str]],
) -> Dict[str, float]:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    scorers = [
        (Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        (Rouge(), "ROUGE-L"),
        (Cider(), "CIDEr-D"),
    ]
    results: Dict[str, float] = {}
    for scorer, metric_name in scorers:
        try:
            score, _ = scorer.compute_score(references, hypotheses)
            if isinstance(metric_name, list):
                for name, val in zip(metric_name, score):
                    if name in {"BLEU-1", "BLEU-4"}:
                        results[name] = round(float(val), 4)
            else:
                results[metric_name] = round(float(score), 4)
        except Exception as exc:
            logger.warning("Failed to compute metric %s: %s", metric_name, exc)
    return results


def quick_overlap_score(hypothesis: str, references: List[str]) -> float:
    hyp_words = set(re.sub(r"[^\w\s]", "", hypothesis.lower()).split())
    if not hyp_words:
        return 0.0
    best_score = 0.0
    for ref in references:
        ref_words = set(re.sub(r"[^\w\s]", "", ref.lower()).split())
        if not ref_words:
            continue
        union = hyp_words | ref_words
        if union:
            best_score = max(best_score, len(hyp_words & ref_words) / len(union))
    return best_score
