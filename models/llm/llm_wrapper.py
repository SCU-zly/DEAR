import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


class LLMWrapper(nn.Module):
    """Wraps an LLM (e.g., Llama-2) with LoRA for report generation."""

    def __init__(self, model_path, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                 target_modules=None, max_new_tokens=512):
        super().__init__()
        self.max_new_tokens = max_new_tokens

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        self.model.config.use_cache = False

        # Apply LoRA
        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        self.model = get_peft_model(self.model, lora_config)

        # LoRA freezes base model embeddings, but gradient checkpointing
        # needs inputs_embeds.requires_grad=True to save the computation graph.
        # enable_input_require_grads() adds a hook to make this work.
        self.model.enable_input_require_grads()
        self.model.gradient_checkpointing_enable()

        self.hidden_size = self.model.config.hidden_size

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, prefix_embeds, input_ids=None, attention_mask=None,
                labels=None):
        """
        Args:
            prefix_embeds: [B, N_prefix, E_llm] - visual/entity prompt embeddings
            input_ids: [B, seq_len] - tokenized report
            attention_mask: [B, seq_len]
            labels: [B, seq_len] - for computing LM loss
        Returns:
            loss or generated_ids
        """
        B = prefix_embeds.shape[0]
        device = prefix_embeds.device
        prefix_len = prefix_embeds.shape[1]

        embed_layer = self.get_input_embeddings()

        if input_ids is not None:
            # Training mode: compute loss
            text_embeds = embed_layer(input_ids)  # [B, seq, E]
            # Concatenate prefix + text embeddings
            inputs_embeds = torch.cat(
                [prefix_embeds.to(text_embeds.dtype), text_embeds], dim=1
            )

            # Build attention mask for prefix (all ones) + text
            prefix_attn = torch.ones(
                B, prefix_len, dtype=torch.long, device=device
            )
            if attention_mask is not None:
                full_attn_mask = torch.cat([prefix_attn, attention_mask], dim=1)
            else:
                full_attn_mask = torch.ones(
                    B, inputs_embeds.shape[1], dtype=torch.long, device=device
                )

            # Build labels: -100 for prefix positions, actual labels for text
            if labels is not None:
                prefix_labels = torch.full(
                    (B, prefix_len), -100, dtype=torch.long, device=device
                )
                full_labels = torch.cat([prefix_labels, labels], dim=1)
            else:
                full_labels = None

            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attn_mask,
                labels=full_labels,
            )
            return outputs.loss

        else:
            # Generation mode
            return self._generate(prefix_embeds)

    def _generate(self, prefix_embeds):
        """Auto-regressive generation from prefix embeddings."""
        B = prefix_embeds.shape[0]
        device = prefix_embeds.device
        prefix_len = prefix_embeds.shape[1]

        # Start with BOS token
        bos_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
        cur_ids = torch.full((B, 1), bos_id, dtype=torch.long, device=device)

        embed_layer = self.get_input_embeddings()
        generated = []

        past_key_values = None
        inputs_embeds = prefix_embeds.to(torch.float16)

        for step in range(self.max_new_tokens):
            if step > 0:
                inputs_embeds = embed_layer(cur_ids)

            outputs = self.model(
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            cur_ids = next_token

            # Stop if all sequences have generated EOS
            if (next_token == self.tokenizer.eos_token_id).all():
                break

        generated = torch.cat(generated, dim=1)
        return generated
