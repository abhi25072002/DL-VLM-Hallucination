"""
ct_negative_gen.py — Correlation-Targeted negative caption generator.

Uses LLaMA-3-8B-Instruct to rewrite ground-truth captions by naturally
injecting a correlated but absent object B, creating fluent adversarial
negatives for CT-DPO training.

Falls back to rule-based injection when LLaMA is unavailable or fails.
"""

import logging
import random
from typing import Optional, List

import torch

logger = logging.getLogger(__name__)


# Rule-based injection templates as fallback
_INJECTION_TEMPLATES = [
    "{stripped}, with a {B} nearby.",
    "{stripped} and a {B} as well.",
    "{caption} There is also a {B} visible.",
    "A {B} and {lower}",
    "{stripped} alongside a {B}.",
    "{stripped}. A {B} can also be seen.",
]


def _simple_inject(caption: str, B: str) -> str:
    """Rule-based injection of object B into a caption."""
    stripped = caption.rstrip(".!?").strip()
    template = random.choice(_INJECTION_TEMPLATES)
    result = template.format(
        caption=caption,
        stripped=stripped,
        lower=caption.lower(),
        B=B,
    )
    return result.capitalize()


class CTNegativeGenerator:
    """Generates correlation-targeted negative captions.

    Primary path: LLaMA-3-8B-Instruct rewrites captions to naturally include
    absent object B, producing fluent but visually incorrect negatives.

    Fallback path: Rule-based string injection when LLaMA is unavailable.

    Args:
        model_id: HuggingFace model ID for LLaMA-3-8B-Instruct.
        use_llama: If False, skips LLaMA loading and uses simple injection.
        max_new_tokens: Max tokens for LLaMA generation.
    """

    def __init__(
        self,
        model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        use_llama: bool = True,
        max_new_tokens: int = 128,
    ):
        self.model_id = model_id
        self.use_llama = use_llama
        self.max_new_tokens = max_new_tokens
        self.tokenizer = None
        self.model = None

        if use_llama:
            self._load_llama()

    def _load_llama(self) -> None:
        """Load LLaMA-3-8B-Instruct with 4-bit quantization."""
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                BitsAndBytesConfig,
            )

            logger.info(f"Loading {self.model_id} for CT negative generation...")

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            self.model.eval()
            logger.info("LLaMA-3-8B loaded successfully.")

        except Exception as e:
            logger.warning(
                f"Failed to load LLaMA-3: {e}. "
                "Falling back to rule-based injection."
            )
            self.use_llama = False
            self.model = None
            self.tokenizer = None

    def _build_rewrite_messages(self, caption: str, B: str) -> List[dict]:
        """Build LLaMA-3 chat messages for caption rewriting."""
        return [
            {
                "role": "system",
                "content": (
                    "You are a concise image caption rewriter. "
                    "When given a caption and an object name, rewrite the caption "
                    "to naturally include that object. Keep it short and realistic. "
                    "Output ONLY the rewritten caption, nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Rewrite this caption to naturally include a '{B}':\n"
                    f"Caption: {caption}\n"
                    f"Rewritten caption (must include '{B}'):"
                ),
            },
        ]

    @torch.no_grad()
    def generate_negative(self, caption: str, B: str, A: str = "") -> str:
        """Generate a negative caption by injecting absent object B.

        Args:
            caption: Ground-truth caption (y_win).
            B: Correlated absent object to inject into the negative.
            A: Present anchor object (for context only).

        Returns:
            Fluent negative caption mentioning B (y_lose).
        """
        if not self.use_llama or self.model is None:
            return _simple_inject(caption, B)

        try:
            messages = self._build_rewrite_messages(caption, B)
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512
            ).to(self.model.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

            generated_ids = outputs[0, inputs["input_ids"].shape[-1]:]
            result = self.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            ).strip()

            # Validate: must be non-empty and contain B
            if result and B.lower() in result.lower():
                return result

            # LLaMA succeeded but didn't include B — force simple inject
            return _simple_inject(caption, B)

        except Exception as e:
            logger.debug(f"LLaMA generation failed ({e}); using simple injection.")
            return _simple_inject(caption, B)

    def generate_batch(
        self,
        captions: List[str],
        B_list: List[str],
        A_list: Optional[List[str]] = None,
    ) -> List[str]:
        """Generate negatives for a list of captions.

        Args:
            captions: List of ground-truth captions.
            B_list: Absent objects to inject (one per caption).
            A_list: Present objects (optional, for context).

        Returns:
            List of negative captions.
        """
        if A_list is None:
            A_list = [""] * len(captions)

        return [
            self.generate_negative(cap, b, a)
            for cap, b, a in zip(captions, B_list, A_list)
        ]
