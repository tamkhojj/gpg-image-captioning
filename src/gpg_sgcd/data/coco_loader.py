"""MS-COCO 2017 captioning dataset loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from gpg_sgcd.data.base import CaptionDataset


class COCODataset(CaptionDataset):
    def __init__(self, images_dir: str, captions_path: str, name: str = "COCO") -> None:
        super().__init__(name=name, images_dir=images_dir, captions_path=captions_path)

    def _load_annotations(self) -> Dict[str, List[str]]:
        coco_gts: Dict[str, List[str]] = {}
        with self.captions_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for ann in payload.get("annotations", []):
            key = str(ann["image_id"]).zfill(12)
            coco_gts.setdefault(key, []).append(str(ann["caption"]).strip())
        return coco_gts

    def normalize_image_id(self, filename: str) -> str:
        return Path(filename).stem.zfill(12)
