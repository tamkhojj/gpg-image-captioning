"""Maps symbolic spatial relation labels to VLM tokenizer vocabulary IDs."""

from __future__ import annotations

from typing import Any, Iterable, List, Set, Tuple


class SpatialTokenMapper:
    def __init__(self, tokenizer: Any, constrained_spatial_words: Iterable[str]) -> None:
        self.tokenizer = tokenizer
        self.all_spatial: Set[str] = set(constrained_spatial_words)

    def normalize_valid_words(self, raw_relations: Iterable[str]) -> Set[str]:
        mapped: Set[str] = set()
        for rel in raw_relations:
            if rel in self.all_spatial:
                mapped.add(rel)
            elif rel == "containing" and "inside" in self.all_spatial:
                mapped.add("inside")
        return mapped

    def get_token_variants(self, words: Iterable[str]) -> List[int]:
        token_ids: Set[int] = set()
        for word in words:
            for variant in (word, f" {word}", word.capitalize(), f" {word.capitalize()}"):
                encoded = self.tokenizer.encode(variant, add_special_tokens=False)
                if len(encoded) == 1:
                    token_ids.add(int(encoded[0]))
                elif len(encoded) == 2:
                    token_ids.add(int(encoded[-1]))
        return sorted(token_ids)

    def build_boost_and_penalty_ids(self, raw_valid_relations: Iterable[str]) -> Tuple[List[int], List[int]]:
        valid_words = self.normalize_valid_words(raw_valid_relations)
        invalid_words = self.all_spatial - valid_words
        return self.get_token_variants(valid_words), self.get_token_variants(invalid_words)
