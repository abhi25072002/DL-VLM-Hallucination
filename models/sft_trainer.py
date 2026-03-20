"""
sft_trainer.py — Supervised Fine-Tuning for LLaVA-1.5 on COCO captions.

Implements LoRA-based SFT with standard cross-entropy loss on
(image, caption) pairs from COCO training data.
"""

import os
import logging
from typing import Optional, List, Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from PIL import Image
from tqdm import tqdm

from models.llava_wrapper import LLaVAModel
from data.coco_loader import COCODataset

logger = logging.getLogger(__name__)


class CaptionDataset(Dataset):
    """PyTorch dataset for (image, caption) SFT training.

    Args:
        coco_dataset: COCODataset instance (training split).
        max_samples: Optional limit on the number of samples.
    """

    def __init__(
        self,
        coco_dataset: COCODataset,
        max_samples: Optional[int] = None,
    ):
        self.coco = coco_dataset
        self.samples = []

        image_ids = coco_dataset.image_ids
        if max_samples:
            image_ids = image_ids[:max_samples]

        for img_id in image_ids:
            captions = coco_dataset.get_captions_for_image(img_id)
            if captions:
                self.samples.append({
                    "image_id": img_id,
                    "image_path": coco_dataset.get_image_path(img_id),
                    "caption": captions[0],  # Use first caption
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class SFTTrainer:
    """Supervised Fine-Tuning trainer for LLaVA-1.5 with LoRA.

    Trains the model on (image, caption) pairs using standard
    cross-entropy loss with parameter-efficient LoRA adapters.

    Args:
        llava_model: LLaVAModel instance (will be modified in-place).
        coco_dataset: COCODataset for training data.
        config: Training configuration dict with keys:
            num_epochs, batch_size, gradient_accumulation_steps,
            learning_rate, warmup_steps, max_train_samples,
            save_every_n_steps.
        lora_config: LoRA configuration dict with keys:
            r, lora_alpha, lora_dropout, target_modules.
        output_dir: Directory to save checkpoints.
    """

    def __init__(
        self,
        llava_model: LLaVAModel,
        coco_dataset: COCODataset,
        config: Dict[str, Any],
        lora_config: Dict[str, Any],
        output_dir: str = "checkpoints/sft",
    ):
        self.llava = llava_model
        self.coco = coco_dataset
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Prepare model for LoRA training
        self.llava.prepare_for_training(
            lora_r=lora_config.get("r", 16),
            lora_alpha=lora_config.get("lora_alpha", 32),
            lora_dropout=lora_config.get("lora_dropout", 0.05),
            target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
        )

        # Create dataset
        self.dataset = CaptionDataset(
            coco_dataset,
            max_samples=config.get("max_train_samples"),
        )

        self.processor = self.llava.get_processor()
        self.model = self.llava.get_model()

    def _prepare_batch(
        self, batch: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        """Prepare a batch of samples for training.

        Creates input_ids and labels for teacher-forcing loss computation.

        Args:
            batch: List of sample dicts with image_path and caption.

        Returns:
            Dict with input_ids, attention_mask, pixel_values, labels.
        """
        images = []
        texts = []

        for sample in batch:
            image = Image.open(sample["image_path"]).convert("RGB")
            images.append(image)

            # Build conversation with response for training
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe the image."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": sample["caption"]},
                    ],
                },
            ]
            text = self.processor.apply_chat_template(
                conversation, add_generation_prompt=False
            )
            texts.append(text)

        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        # Labels = input_ids (shifted inside the model for causal LM loss)
        inputs["labels"] = inputs["input_ids"].clone()

        return inputs

    def train(self) -> Dict[str, float]:
        """Run the SFT training loop.

        Returns:
            Dict with training statistics (avg_loss, etc.).
        """
        config = self.config
        batch_size = config.get("batch_size", 4)
        num_epochs = config.get("num_epochs", 3)
        grad_accum = config.get("gradient_accumulation_steps", 8)
        lr = config.get("learning_rate", 2e-4)
        warmup_steps = config.get("warmup_steps", 100)
        save_every = config.get("save_every_n_steps", 500)

        # Optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01,
        )

        total_steps = (len(self.dataset) // batch_size) * num_epochs // grad_accum
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        self.model.train()
        global_step = 0
        total_loss = 0.0

        for epoch in range(num_epochs):
            logger.info(f"SFT Epoch {epoch + 1}/{num_epochs}")

            # Simple batching (no DataLoader for multimodal data)
            indices = list(range(len(self.dataset)))
            for i in tqdm(range(0, len(indices), batch_size), desc=f"Epoch {epoch+1}"):
                batch_indices = indices[i:i + batch_size]
                batch = [self.dataset[j] for j in batch_indices]

                try:
                    inputs = self._prepare_batch(batch)
                except Exception as e:
                    logger.warning(f"Skipping batch due to error: {e}")
                    continue

                outputs = self.model(**inputs)
                loss = outputs.loss / grad_accum
                loss.backward()

                total_loss += loss.item() * grad_accum

                if (i // batch_size + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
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
                        logger.info(f"Saved checkpoint at step {global_step}")

            logger.info(f"Epoch {epoch+1} avg loss: {total_loss / max(global_step, 1):.4f}")

        # Save final checkpoint
        final_path = os.path.join(self.output_dir, "final")
        self.llava.save_adapter(final_path)
        logger.info(f"Saved final SFT checkpoint to {final_path}")

        avg_loss = total_loss / max(global_step, 1)
        return {"avg_loss": avg_loss, "total_steps": global_step}
