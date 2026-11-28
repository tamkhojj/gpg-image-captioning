"""Compatibility monkey-patches bridging Grounding DINO with modern Transformers."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def ensure_grounding_dino_on_path(repo_path: Optional[str] = None) -> None:
    if repo_path:
        resolved = str(Path(repo_path).resolve())
        if Path(resolved).exists() and resolved not in sys.path:
            sys.path.insert(0, resolved)


def apply_grounding_dino_patches(repo_path: Optional[str] = None) -> None:
    import torch
    import transformers

    ensure_grounding_dino_on_path(repo_path)
    transformers.logging.set_verbosity_error()

    try:
        import transformers.utils.type_validators as tv
        if not hasattr(tv, "interval"):
            tv.interval = lambda *args, **kwargs: (lambda x: x)
    except ImportError:
        pass

    from transformers.models.bert.modeling_bert import BertEmbeddings, BertModel

    try:
        from groundingdino.models.GroundingDINO.bertwarper import BertModelWarper

        if not hasattr(BertModelWarper, "get_head_mask"):
            def _get_head_mask_warper(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                return [None] * num_hidden_layers

            BertModelWarper.get_head_mask = _get_head_mask_warper
    except ImportError:
        logger.debug("BertModelWarper not importable yet; skipping warper patch.")

    if not hasattr(BertModel, "get_extended_attention_mask"):
        def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
            if dtype is None:
                dtype = next(self.parameters()).dtype
            if attention_mask.dim() == 3:
                extended = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                extended = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for attention_mask: {attention_mask.shape}")
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        BertModel.get_extended_attention_mask = _get_extended_attention_mask

    if not hasattr(BertModel, "invert_attention_mask"):
        def _invert_attention_mask(self, encoder_attention_mask):
            dtype = next(self.parameters()).dtype
            if encoder_attention_mask.dim() == 3:
                extended = encoder_attention_mask[:, None, :, :]
            elif encoder_attention_mask.dim() == 2:
                extended = encoder_attention_mask[:, None, None, :]
            else:
                raise ValueError(f"Wrong shape for encoder_attention_mask: {encoder_attention_mask.shape}")
            extended = extended.to(dtype=dtype)
            return (1.0 - extended) * torch.finfo(dtype).min

        BertModel.invert_attention_mask = _invert_attention_mask

    if not hasattr(BertEmbeddings, "_patched_for_gdino"):
        orig_forward = BertEmbeddings.forward

        def _patched_embeddings_forward(self, *args, **kwargs):
            kwargs.pop("past_key_values_length", None)
            return orig_forward(self, *args, **kwargs)

        BertEmbeddings.forward = _patched_embeddings_forward
        BertEmbeddings._patched_for_gdino = True

    logger.info("Applied Transformers compatibility patches for Grounding DINO.")
