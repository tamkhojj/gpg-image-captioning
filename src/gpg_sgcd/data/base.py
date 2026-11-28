"""Base abstractions for image captioning benchmark datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ImageSample:
    dataset_name: str
    image_id: str
    image_name: str
    image_path: str
    references: List[str]


class CaptionDataset(ABC):
    def __init__(self, name: str, images_dir: str, captions_path: str) -> None:
        self.name = name
        self.images_dir = Path(images_dir)
        self.captions_path = Path(captions_path)
        self._validate_paths()
        self._gts: Dict[str, List[str]] = self._load_annotations()

    def _validate_paths(self) -> None:
        if not str(self.images_dir).strip() or not str(self.captions_path).strip():
            raise ValueError(
                f"[{self.name}] Dataset path is empty. Download the dataset (see data/README.md) "
                f"and configure paths in configs/datasets.yaml or .env."
            )
        if not self.images_dir.exists():
            raise FileNotFoundError(f"[{self.name}] Images directory not found: {self.images_dir}")
        if not self.captions_path.exists():
            raise FileNotFoundError(f"[{self.name}] Captions file not found: {self.captions_path}")

    @abstractmethod
    def _load_annotations(self) -> Dict[str, List[str]]:
        pass

    @abstractmethod
    def normalize_image_id(self, filename: str) -> str:
        pass

    def list_samples(self, limit: Optional[int] = None) -> List[ImageSample]:
        image_files = sorted(
            f.name for f in self.images_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if limit is not None:
            image_files = image_files[:limit]

        return [
            ImageSample(
                dataset_name=self.name,
                image_id=self.normalize_image_id(name),
                image_name=name,
                image_path=str(self.images_dir / name),
                references=self._gts.get(self.normalize_image_id(name), ["A photo."]),
            )
            for name in image_files
        ]

    @property
    def ground_truths(self) -> Dict[str, List[str]]:
        return self._gts
