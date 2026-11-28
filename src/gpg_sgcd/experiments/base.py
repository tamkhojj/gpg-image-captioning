"""Shared base class and mutable runtime state for Experiments 1–9."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from gpg_sgcd.config.schema import MasterConfig
from gpg_sgcd.data.base import CaptionDataset
from gpg_sgcd.evaluation.runner import EvaluationEngine, QualitativeRecord
from gpg_sgcd.graph.builder import GPGFramework


@dataclass
class ExperimentContext:
    config: MasterConfig
    datasets: List[CaptionDataset]
    gpg: GPGFramework
    eval_engine: Optional[EvaluationEngine] = None
    best_lambda: float = 1.0
    best_qualitative_records: List[QualitativeRecord] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)


class BaseExperiment(ABC):
    experiment_id: str = ""
    title: str = ""
    requires_vlm: bool = True

    def __init__(self, ctx: ExperimentContext) -> None:
        self.ctx = ctx
        self.logger = logging.getLogger(f"gpg_sgcd.exp{self.experiment_id}")

    def log_banner(self) -> None:
        self.logger.info("=" * 76)
        self.logger.info("EXPERIMENT %s: %s", self.experiment_id, self.title)
        self.logger.info("=" * 76)

    @abstractmethod
    def run(self) -> Any:
        pass
