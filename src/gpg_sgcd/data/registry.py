"""Factory & registry for loading configured benchmark datasets."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from gpg_sgcd.config.schema import DatasetEntryConfig
from gpg_sgcd.data.base import CaptionDataset
from gpg_sgcd.data.coco_loader import COCODataset
from gpg_sgcd.data.flickr_loader import Flickr30kDataset

logger = logging.getLogger(__name__)

DATASET_CLS_MAP = {
    "coco": COCODataset,
    "flickr30k": Flickr30kDataset,
    "flickr": Flickr30kDataset,
}


def build_datasets(
    dataset_configs: Dict[str, DatasetEntryConfig],
    selected_keys: Optional[List[str]] = None,
) -> List[CaptionDataset]:
    datasets: List[CaptionDataset] = []
    allowed = {k.lower() for k in selected_keys} if selected_keys else None

    for key, ds_cfg in dataset_configs.items():
        if not ds_cfg.enabled:
            continue
        if allowed is not None and key.lower() not in allowed and ds_cfg.name.lower() not in allowed:
            continue
        if not ds_cfg.images_dir or not ds_cfg.captions_path:
            logger.warning(
                "Skipping dataset '%s': paths are blank. Download it (see data/README.md) "
                "and configure configs/datasets.yaml or .env.",
                ds_cfg.name,
            )
            continue

        cls = DATASET_CLS_MAP.get(key.lower())
        if cls is None:
            raise ValueError(f"Unsupported dataset key: {key}")
        datasets.append(cls(images_dir=ds_cfg.images_dir, captions_path=ds_cfg.captions_path, name=ds_cfg.name))
        logger.info("Loaded dataset '%s' from %s", ds_cfg.name, ds_cfg.images_dir)

    if not datasets:
        logger.error("No datasets loaded. Please configure COCO and/or Flickr30k paths.")
    return datasets
