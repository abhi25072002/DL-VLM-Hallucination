"""
llava_wrapper.py — LLaVA-1.5 model wrapper for inference and fine-tuning.

Provides a unified interface for loading LLaVA-1.5 with optional 4-bit
quantization, generating text from image+prompt pairs, and preparing
the model for LoRA fine-tuning.
"""

import torch
from typing import Optional, List, Union

from PIL import Image
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)


class LLaVAModel:
    """Wrapper around HuggingFace LLaVA-1.5 for inference and fine-tuning.

    Args:
        model_id: HuggingFace model identifier (e.g., "llava-hf/llava-1.5-7b-hf").
        torch_dtype: Data type for model weights.
        load_in_4bit: Whether to use 4-bit quantization.
        device: Target device. Defaults to CUDA if available.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0 = greedy).
        do_sample: Whether to use sampling.
    """

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        torch_dtype: str = "float16",
        load_in_4bit: bool = True,
        device: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        do_sample: bool = False,
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample

        # Resolve device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Resolve dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(torch_dtype, torch.float16)

        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_id)

        # Load model
        model_kwargs = {"torch_dtype": self.torch_dtype}

        if load_in_4bit and self.device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = "auto"

        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id, **model_kwargs
        )
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        image: Union[Image.Image, str],
        prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Generate text given an image and a prompt.

        Args:
            image: PIL Image or path to image file.
            prompt: Text prompt.
            max_new_tokens: Override default max_new_tokens.

        Returns:
            Generated text string.
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Format the conversation for the processor
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )

        inputs = self.processor(
            text=text_prompt,
            images=image,
            return_tensors="pt",
        ).to(self.model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "do_sample": self.do_sample,
        }
        if self.do_sample and self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        output_ids = self.model.generate(**inputs, **gen_kwargs)

        # Decode only newly generated tokens
        generated_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
        response = self.processor.decode(generated_ids, skip_special_tokens=True)

        return response.strip()

    def generate_batch(
        self,
        images: List[Union[Image.Image, str]],
        prompts: List[str],
        max_new_tokens: Optional[int] = None,
    ) -> List[str]:
        """Generate text for a batch of image-prompt pairs.

        Note: Batched generation with LLaVA can be memory-intensive.
        Falls back to sequential generation for simplicity and reliability.

        Args:
            images: List of PIL Images or image paths.
            prompts: List of prompts (one per image).
            max_new_tokens: Override default max_new_tokens.

        Returns:
            List of generated text strings.
        """
        results = []
        for img, prompt in zip(images, prompts):
            results.append(self.generate(img, prompt, max_new_tokens))
        return results

    def prepare_for_training(
        self,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
    ) -> None:
        """Prepare the model for LoRA fine-tuning.

        Freezes the base model and attaches LoRA adapters to the
        language model's attention layers.

        Args:
            lora_r: LoRA rank.
            lora_alpha: LoRA scaling factor.
            lora_dropout: Dropout rate for LoRA layers.
            target_modules: List of module names to apply LoRA to.
        """
        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]

        # Prepare for k-bit training if quantized
        self.model = prepare_model_for_kbit_training(self.model)

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def save_adapter(self, save_dir: str) -> None:
        """Save LoRA adapter weights.

        Args:
            save_dir: Directory to save the adapter to.
        """
        if isinstance(self.model, PeftModel):
            self.model.save_pretrained(save_dir)
        else:
            self.model.save_pretrained(save_dir)

    def load_adapter(self, adapter_dir: str) -> None:
        """Load LoRA adapter weights from a directory.

        Args:
            adapter_dir: Directory containing saved adapter weights.
        """
        if isinstance(self.model, PeftModel):
            # Already a PeftModel, load new adapter
            self.model.load_adapter(adapter_dir)
        else:
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()

    def get_model(self) -> LlavaForConditionalGeneration:
        """Get the underlying model (useful for training loops).

        Returns:
            The LLaVA model (possibly wrapped in PeftModel).
        """
        return self.model

    def get_processor(self) -> AutoProcessor:
        """Get the processor for tokenization/image processing.

        Returns:
            The HuggingFace processor.
        """
        return self.processor
