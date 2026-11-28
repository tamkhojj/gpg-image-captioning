"""Symbolic Graph-Constrained Decoding (SGCD) LogitsProcessor."""

from __future__ import annotations

from typing import Any, Iterable, Optional

from gpg_sgcd.decoding.token_mapper import SpatialTokenMapper

try:
    from transformers import LogitsProcessor as _BaseLogitsProcessor
except ImportError:
    class _BaseLogitsProcessor:
        pass


class GPGLogitsProcessor(_BaseLogitsProcessor):
    def __init__(
        self,
        tokenizer: Any,
        valid_spatial_words: Iterable[str],
        lambda_weight: float = 1.0,
        use_penalty: bool = True,
        use_boost: bool = True,
        penalty_alpha: float = 5.0,
        boost_alpha: float = 0.5,
        constrained_spatial_words: Optional[Iterable[str]] = None,
    ) -> None:
        self.lambda_weight = float(lambda_weight)
        self.use_penalty = bool(use_penalty)
        self.use_boost = bool(use_boost)
        self.penalty_alpha = float(penalty_alpha)
        self.boost_alpha = float(boost_alpha)

        all_words = constrained_spatial_words or ("left", "right", "above", "below", "inside")
        mapper = SpatialTokenMapper(tokenizer=tokenizer, constrained_spatial_words=all_words)
        self.boost_token_ids, self.penalty_token_ids = mapper.build_boost_and_penalty_ids(valid_spatial_words)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.lambda_weight == 0.0:
            return scores
        if self.use_penalty and self.penalty_token_ids:
            delta = self.lambda_weight * self.penalty_alpha
            for tid in self.penalty_token_ids:
                scores[:, tid] -= delta
        if self.use_boost and self.boost_token_ids:
            delta = self.lambda_weight * self.boost_alpha
            for tid in self.boost_token_ids:
                scores[:, tid] += delta
        return scores
