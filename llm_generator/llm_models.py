from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LLmAgent:
    def __init__(self, model_name="Qwen/Qwen2.5-72B-Instruct", device="auto"):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        print("PYTORCH_CUDA_ALLOC_CONF set to expandable_segments:True")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            padding_side="left",     # Qwen requires LEFT padding
        )

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=device,
        )
        self.model.eval()

    def generate_responses(
        self,
        system_prompt="",
        temperature=0.01,
        top_k=50,
        top_p=1.0,
        max_new_tokens=250,
    ):
        """
        Generate responses using Qwen-style chat template.
        """

        # Build Qwen chat messages
        messages = [
            {"role": "system", "content": system_prompt}
        ]

        # Apply Qwen chat template
        inputs = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return decoded

