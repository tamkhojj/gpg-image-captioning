"""Flickr30k captioning dataset loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from gpg_sgcd.data.base import CaptionDataset


class Flickr30kDataset(CaptionDataset):
    def __init__(self, images_dir: str, captions_path: str, name: str = "Flickr30k") -> None:
        super().__init__(name=name, images_dir=images_dir, captions_path=captions_path)

    def _load_annotations(self) -> Dict[str, List[str]]:
        flickr_gts: Dict[str, List[str]] = {}
        with self.captions_path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()

        start_idx = 1 if lines and ("image" in lines[0].lower() or "comment" in lines[0].lower()) else 0
        for line in lines[start_idx:]:
            if ".jpg" not in line:
                continue
            img_part, cap_part = line.split(".jpg", 1)
            caption = re.sub(r"^[\s,|#0-9]+", "", cap_part).strip()
            if caption:
                flickr_gts.setdefault(img_part.strip(), []).append(caption)
        return flickr_gts

    def normalize_image_id(self, filename: str) -> str:
        return Path(filename).stem
