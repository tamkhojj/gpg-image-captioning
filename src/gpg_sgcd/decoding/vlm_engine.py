"""Vision-Language Model (Qwen2-VL) caption generation engine with GPG-SGCD support."""

from __future__ import annotations

import logging
from typing import Iterable, Optional

from PIL import Image

from gpg_sgcd.config.schema import LogitInterventionConfig, VLMConfig
from gpg_sgcd.decoding.logits_processor import GPGLogitsProcessor

logger = logging.getLogger(__name__)


def _resolve_dtype(dtype_name: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_name.lower(), torch.float16)


class VLMCaptionEngine:
    def __init__(
        self,
        vlm_cfg: VLMConfig,
        logit_cfg: LogitInterventionConfig,
        constrained_spatial_words: Iterable[str],
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.vlm_cfg = vlm_cfg
        self.logit_cfg = logit_cfg
        self.constrained_spatial_words = tuple(constrained_spatial_words)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading VLM backbone: %s", vlm_cfg.model_id)
        self.processor = AutoProcessor.from_pretrained(
            vlm_cfg.model_id,
            trust_remote_code=vlm_cfg.trust_remote_code,
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            vlm_cfg.model_id,
            device_map=vlm_cfg.device_map,
            torch_dtype=_resolve_dtype(vlm_cfg.torch_dtype),
            trust_remote_code=vlm_cfg.trust_remote_code,
        )
        self.model.eval()

    def generate_caption(
        self,
        image_path: str,
        valid_spatial_words: Iterable[str],
        lambda_val: float = 1.0,
        use_penalty: bool = True,
        use_boost: bool = True,
        num_beams: int = 5,
        prompt: Optional[str] = None,
    ) -> str:
        import torch
        from transformers import LogitsProcessorList

        raw_image = Image.open(image_path).convert("RGB")
        text_query = prompt or self.vlm_cfg.prompt_template
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": raw_image},
                {"type": "text", "text": text_query},
            ],
        }]
        chat_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_prompt],
            images=[raw_image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        logits_processor = LogitsProcessorList([
            GPGLogitsProcessor(
                tokenizer=self.processor.tokenizer,
                valid_spatial_words=valid_spatial_words,
                lambda_weight=lambda_val,
                use_penalty=use_penalty,
                use_boost=use_boost,
                penalty_alpha=self.logit_cfg.penalty_alpha,
                boost_alpha=self.logit_cfg.boost_alpha,
                constrained_spatial_words=self.constrained_spatial_words,
            )
        ])

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.vlm_cfg.max_new_tokens,
                logits_processor=logits_processor,
                num_beams=num_beams,
                early_stopping=(num_beams > 1),
                do_sample=self.vlm_cfg.do_sample,
            )
            trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def unload(self) -> None:
        del self.model
        del self.processor
