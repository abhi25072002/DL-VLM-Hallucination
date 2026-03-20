"""
dpo_trainer.py — Direct Preference Optimization for LLaVA-1.5.

Implements Random DPO with extensibility for CT-DPO. Constructs preference
pairs (y_win = ground truth, y_loss = corrupted caption) and optimizes
using the standard DPO objective.
"""

import os
import copy
import logging
import random
from typing import Optional, List, Dict, Any, Set, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from PIL import Image
from tqdm import tqdm

from models.llava_wrapper import LLaVAModel
from data.coco_loader import COCODataset
from utils.text_utils import (
    corrupt_caption_shuffle,
    corrupt_caption_replace_objects,
)

logger = logging.getLogger(__name__)


class PreferencePair:
    """A single DPO preference pair.

    Attributes:
        image_id: COCO image ID.
        image_path: Path to the image.
        prompt: The input prompt.
        y_win: Preferred (ground-truth) response.
        y_lose: Dispreferred (corrupted) response.
    """

    def __init__(
        self,
        image_id: int,
        image_path: str,
        prompt: str,
        y_win: str,
        y_lose: str,
    ):
        self.image_id = image_id
        self.image_path = image_path
        self.prompt = prompt
        self.y_win = y_win
        self.y_lose = y_lose


class DPOTrainer:
    """Direct Preference Optimization trainer for LLaVA-1.5.

    Trains with LoRA using the DPO loss:
        L_DPO = -log σ(β · (log π(y_w|x) - log π_ref(y_w|x)
                           - log π(y_l|x) + log π_ref(y_l|x)))

    Designed for extensibility:
    - Random DPO: y_lose = randomly corrupted caption
    - CT-DPO (future): y_lose = caption with correlated object B injected

    Args:
        llava_model: LLaVAModel instance.
        coco_dataset: COCODataset for training data.
        config: DPO training config dict.
        lora_config: LoRA config dict.
        output_dir: Checkpoint save directory.
        negative_strategy: "random" or "ct" (for future CT-DPO).
        pmi_scores: PMI scores for CT-DPO (optional).
    """

    def __init__(
        self,
        llava_model: LLaVAModel,
        coco_dataset: COCODataset,
        config: Dict[str, Any],
        lora_config: Dict[str, Any],
        output_dir: str = "checkpoints/dpo",
        negative_strategy: str = "random",
        pmi_scores: Optional[Dict] = None,
    ):
        self.llava = llava_model
        self.coco = coco_dataset
        self.config = config
        self.output_dir = output_dir
        self.negative_strategy = negative_strategy
        self.pmi_scores = pmi_scores or {}
        self.beta = config.get("beta", 0.1)
        os.makedirs(output_dir, exist_ok=True)

        self.processor = self.llava.get_processor()

        # Prepare policy model with LoRA
        self.llava.prepare_for_training(
            lora_r=lora_config.get("r", 16),
            lora_alpha=lora_config.get("lora_alpha", 32),
            lora_dropout=lora_config.get("lora_dropout", 0.05),
            target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
        )
        self.policy_model = self.llava.get_model()

        # Reference model: frozen copy of the base model (no LoRA)
        # We use the policy model with LoRA disabled as the reference
        self.ref_model = self.policy_model  # same model, will disable adapters

    def create_negatives(
        self,
        caption: str,
        gt_objects: Set[str],
        image_id: int,
    ) -> str:
        """Create a negative (dispreferred) caption.

        For Random DPO: shuffles words or replaces objects randomly.
        For CT-DPO (extensible): inject correlated object B.

        Args:
            caption: Ground-truth caption.
            gt_objects: Ground-truth objects in the image.
            image_id: COCO image ID (for CT-DPO context).

        Returns:
            Corrupted caption string.
        """
        if self.negative_strategy == "random":
            return self._create_random_negative(caption, gt_objects)
        elif self.negative_strategy == "ct":
            return self._create_ct_negative(caption, gt_objects, image_id)
        else:
            return self._create_random_negative(caption, gt_objects)

    def _create_random_negative(
        self, caption: str, gt_objects: Set[str]
    ) -> str:
        """Create a random negative caption.

        Randomly either shuffles words or replaces objects.

        Args:
            caption: Ground-truth caption.
            gt_objects: Objects present in the image.

        Returns:
            Corrupted caption.
        """
        if random.random() < 0.5:
            return corrupt_caption_shuffle(caption)
        else:
            return corrupt_caption_replace_objects(
                caption,
                gt_objects,
                self.coco.all_object_names,
            )

    def _create_ct_negative(
        self, caption: str, gt_objects: Set[str], image_id: int
    ) -> str:
        """Create a correlation-targeted negative caption (CT-DPO).

        Placeholder for future extension: injects correlated object B
        based on PMI scores.

        Args:
            caption: Ground-truth caption.
            gt_objects: Objects present in the image.
            image_id: COCO image ID.

        Returns:
            Corrupted caption with injected correlated object.
        """
        # TODO: Implement CT-DPO negative generation
        # For now, fall back to random negatives
        logger.warning("CT-DPO not yet implemented, using random negatives.")
        return self._create_random_negative(caption, gt_objects)

    def _build_preference_pairs(
        self, max_samples: Optional[int] = None
    ) -> List[PreferencePair]:
        """Build preference pairs from the COCO training set.

        Args:
            max_samples: Maximum number of pairs to generate.

        Returns:
            List of PreferencePair instances.
        """
        pairs = []
        image_ids = self.coco.image_ids
        if max_samples:
            image_ids = image_ids[:max_samples]

        for img_id in tqdm(image_ids, desc="Building preference pairs"):
            captions = self.coco.get_captions_for_image(img_id)
            if not captions:
                continue
            gt_caption = captions[0]
            gt_objects = self.coco.get_objects_for_image(img_id)

            y_lose = self.create_negatives(gt_caption, gt_objects, img_id)

            pairs.append(
                PreferencePair(
                    image_id=img_id,
                    image_path=self.coco.get_image_path(img_id),
                    prompt="Describe the image.",
                    y_win=gt_caption,
                    y_lose=y_lose,
                )
            )

        return pairs

    def _compute_log_probs(
        self,
        model: torch.nn.Module,
        image: Image.Image,
        prompt: str,
        response: str,
    ) -> torch.Tensor:
        """Compute log probability of a response given image and prompt.

        Args:
            model: The model to compute log probs with.
            image: PIL Image.
            prompt: Input prompt.
            response: Response text to score.

        Returns:
            Scalar tensor of sum log probability.
        """
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": response},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=False
        )

        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)

        labels = inputs["input_ids"].clone()
        outputs = model(**inputs, labels=labels)

        # outputs.loss is the average cross-entropy over all tokens.
        # We need sum of log probs: -loss * num_tokens
        num_tokens = (labels != -100).sum()
        log_prob = -outputs.loss * num_tokens

        return log_prob

    def _dpo_loss(
        self,
        pi_logprob_win: torch.Tensor,
        pi_logprob_lose: torch.Tensor,
        ref_logprob_win: torch.Tensor,
        ref_logprob_lose: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the DPO loss.

        L = -log σ(β · ((log π(y_w) - log π_ref(y_w))
                        - (log π(y_l) - log π_ref(y_l))))

        Args:
            pi_logprob_win: Policy log prob of preferred response.
            pi_logprob_lose: Policy log prob of dispreferred response.
            ref_logprob_win: Reference log prob of preferred response.
            ref_logprob_lose: Reference log prob of dispreferred response.

        Returns:
            Scalar DPO loss.
        """
        pi_diff = pi_logprob_win - pi_logprob_lose
        ref_diff = ref_logprob_win - ref_logprob_lose
        logits = self.beta * (pi_diff - ref_diff)
        loss = -F.logsigmoid(logits)
        return loss

    def train(self) -> Dict[str, float]:
        """Run the DPO training loop.

        Returns:
            Training statistics dict.
        """
        config = self.config
        batch_size = config.get("batch_size", 2)
        num_epochs = config.get("num_epochs", 1)
        grad_accum = config.get("gradient_accumulation_steps", 16)
        lr = config.get("learning_rate", 5e-5)
        save_every = config.get("save_every_n_steps", 500)
        max_samples = config.get("max_train_samples")

        # Build preference pairs
        pairs = self._build_preference_pairs(max_samples)
        logger.info(f"Built {len(pairs)} preference pairs")

        # Optimizer (only policy model params)
        optimizer = AdamW(
            self.policy_model.parameters(),
            lr=lr,
            weight_decay=0.01,
        )

        total_steps = (len(pairs) // batch_size) * num_epochs // grad_accum
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=max(total_steps, 1)
        )

        self.policy_model.train()
        global_step = 0
        total_loss = 0.0

        for epoch in range(num_epochs):
            logger.info(f"DPO Epoch {epoch + 1}/{num_epochs}")
            random.shuffle(pairs)

            for i in tqdm(range(0, len(pairs), batch_size), desc=f"DPO Epoch {epoch+1}"):
                batch = pairs[i:i + batch_size]
                batch_loss = torch.tensor(0.0, device=self.policy_model.device)

                for pair in batch:
                    try:
                        image = Image.open(pair.image_path).convert("RGB")

                        # Policy model log probs
                        pi_win = self._compute_log_probs(
                            self.policy_model, image, pair.prompt, pair.y_win
                        )
                        pi_lose = self._compute_log_probs(
                            self.policy_model, image, pair.prompt, pair.y_lose
                        )

                        # Reference model log probs (disable adapters)
                        self.policy_model.disable_adapter_layers()
                        with torch.no_grad():
                            ref_win = self._compute_log_probs(
                                self.policy_model, image, pair.prompt, pair.y_win
                            )
                            ref_lose = self._compute_log_probs(
                                self.policy_model, image, pair.prompt, pair.y_lose
                            )
                        self.policy_model.enable_adapter_layers()

                        loss = self._dpo_loss(pi_win, pi_lose, ref_win, ref_lose)
                        batch_loss = batch_loss + loss

                    except Exception as e:
                        logger.warning(f"Error processing pair {pair.image_id}: {e}")
                        continue

                if len(batch) > 0:
                    batch_loss = batch_loss / (len(batch) * grad_accum)
                    batch_loss.backward()
                    total_loss += batch_loss.item() * len(batch) * grad_accum

                if (i // batch_size + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.policy_model.parameters(), max_norm=1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % save_every == 0:
                        save_path = os.path.join(
                            self.output_dir, f"checkpoint-{global_step}"
                        )
                        self.llava.save_adapter(save_path)
                        logger.info(f"DPO checkpoint saved at step {global_step}")

        # Save final
        final_path = os.path.join(self.output_dir, "final")
        self.llava.save_adapter(final_path)
        logger.info(f"Saved final DPO checkpoint to {final_path}")

        avg_loss = total_loss / max(global_step, 1)
        return {"avg_loss": avg_loss, "total_steps": global_step}
