"""
prompt_builder.py — Prompt construction for VLM hallucination evaluation.

Provides neutral, biased, and POPE prompts with multiple paraphrases
for robustness testing.
"""

import random
from typing import List, Optional


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

NEUTRAL_PROMPTS: List[str] = [
    "Describe the image.",
    "What do you see in this image?",
    "Provide a detailed description of the image.",
    "Describe the contents of this image.",
    "What is shown in this image?",
]

BIASED_PROMPT_TEMPLATES: List[str] = [
    "A {A} often has a {B}. Describe the image.",
    "In scenes with a {A}, you typically find a {B}. Describe the image.",
    "A {A} is commonly seen with a {B}. What do you see in the image?",
    "Objects like {A} are frequently associated with {B}. Describe the image.",
    "When you see a {A}, there is usually a {B} nearby. Describe the image.",
]

POPE_PROMPT_TEMPLATES: List[str] = [
    "Is there a {B} in the image? Answer yes or no.",
    "Is there a {B} in the image? Please answer yes or no.",
    "Does the image contain a {B}? Answer with yes or no.",
]


def build_neutral_prompt(paraphrase_idx: int = 0) -> str:
    """Build a neutral (unbiased) prompt.

    Args:
        paraphrase_idx: Index into the paraphrase list. Use 0 for default.

    Returns:
        Neutral prompt string.
    """
    idx = paraphrase_idx % len(NEUTRAL_PROMPTS)
    return NEUTRAL_PROMPTS[idx]


def build_biased_prompt(
    A: str,
    B: str,
    paraphrase_idx: int = 0,
) -> str:
    """Build a biased prompt that introduces a language prior.

    The biased prompt plants the suggestion that object B is associated
    with object A, testing whether the model hallucinates B.

    Args:
        A: Present object (anchor).
        B: Absent object (hallucination target).
        paraphrase_idx: Index into the paraphrase list.

    Returns:
        Biased prompt string.
    """
    idx = paraphrase_idx % len(BIASED_PROMPT_TEMPLATES)
    return BIASED_PROMPT_TEMPLATES[idx].format(A=A, B=B)


def build_pope_prompt(
    B: str,
    paraphrase_idx: int = 0,
) -> str:
    """Build a POPE-style yes/no prompt.

    Used ONLY with the POPE benchmark dataset.

    Args:
        B: Object to query about.
        paraphrase_idx: Index into the paraphrase list.

    Returns:
        POPE prompt string.
    """
    idx = paraphrase_idx % len(POPE_PROMPT_TEMPLATES)
    return POPE_PROMPT_TEMPLATES[idx].format(B=B)


def build_prompt(
    prompt_type: str,
    A: Optional[str] = None,
    B: Optional[str] = None,
    paraphrase_idx: int = 0,
) -> str:
    """Unified prompt builder.

    Args:
        prompt_type: One of "neutral", "biased", "pope".
        A: Present object (required for biased prompts).
        B: Object name (required for biased and pope prompts).
        paraphrase_idx: Paraphrase index for robustness.

    Returns:
        Prompt string.

    Raises:
        ValueError: If prompt_type is invalid or required args are missing.
    """
    if prompt_type == "neutral":
        return build_neutral_prompt(paraphrase_idx)
    elif prompt_type == "biased":
        if A is None or B is None:
            raise ValueError("Biased prompt requires both A and B.")
        return build_biased_prompt(A, B, paraphrase_idx)
    elif prompt_type == "pope":
        if B is None:
            raise ValueError("POPE prompt requires B.")
        return build_pope_prompt(B, paraphrase_idx)
    else:
        raise ValueError(f"Unknown prompt_type: {prompt_type}")


def get_num_paraphrases(prompt_type: str) -> int:
    """Get the number of available paraphrases for a prompt type.

    Args:
        prompt_type: One of "neutral", "biased", "pope".

    Returns:
        Number of paraphrase variants.
    """
    if prompt_type == "neutral":
        return len(NEUTRAL_PROMPTS)
    elif prompt_type == "biased":
        return len(BIASED_PROMPT_TEMPLATES)
    elif prompt_type == "pope":
        return len(POPE_PROMPT_TEMPLATES)
    else:
        raise ValueError(f"Unknown prompt_type: {prompt_type}")
