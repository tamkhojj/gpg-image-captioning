"""Experiment 5: Spatial Lexical Precision, Recall, and F1-Score."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

from gpg_sgcd.graph.vocabulary import DEFAULT_SPATIAL_EVAL_VOCAB


def extract_spatial_terms(text: str, spatial_vocab: Iterable[str]) -> Set[str]:
    lowered = text.lower()
    return {w for w in spatial_vocab if re.search(rf"\b{re.escape(w)}\b", lowered)}


def compute_spatial_lexical_metrics(
    hypotheses: Dict[str, List[str]],
    references: Dict[str, List[str]],
    spatial_vocab: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    vocab = set(spatial_vocab) if spatial_vocab is not None else DEFAULT_SPATIAL_EVAL_VOCAB
    tp, fp, fn = 0, 0, 0
    for img_id, hyp_list in hypotheses.items():
        hyp = hyp_list[0] if hyp_list else ""
        refs = references.get(img_id, [])
        pred_sp = extract_spatial_terms(hyp, vocab)
        gt_sp: Set[str] = set()
        for ref in refs:
            gt_sp.update(extract_spatial_terms(ref, vocab))
        tp += len(pred_sp & gt_sp)
        fp += len(pred_sp - gt_sp)
        fn += len(gt_sp - pred_sp)

    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "Spatial Precision": round(precision, 2),
        "Spatial Recall": round(recall, 2),
        "Spatial F1-Score": round(f1, 2),
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }
