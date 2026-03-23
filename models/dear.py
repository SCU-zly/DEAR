import torch
import torch.nn as nn

from models.vision import VisionEncoder
from models.text import PhraseEncoder
from models.entity_aligner import DualStreamEntityAligner
from models.llm.prompt_builder import PromptBuilder
from models.llm.llm_wrapper import LLMWrapper


class DEARModel(nn.Module):
    """DEAR: Dual-stream Entity Alignment Reporting network.

    Full pipeline:
    1. volume -> vision encoder -> vision_tokens, grid_shape
    2. phrase encoder -> organ_embeds, lesion_embeds
    3. dual-stream aligner -> organ_aligned, lesion_aligned
    4. prompt builder -> prefix_embeds
    5. LLM + LoRA -> loss / generated report
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        # Vision encoder
        self.vision_encoder = VisionEncoder(
            in_channels=cfg["vision"]["in_channels"],
            patch_size=tuple(cfg["vision"]["patch_size"]),
            embed_dim=cfg["vision"]["embed_dim"],
            depth=cfg["vision"]["depth"],
            num_heads=cfg["vision"]["num_heads"],
            mlp_ratio=cfg["vision"]["mlp_ratio"],
            drop_rate=cfg["vision"]["drop_rate"],
            volume_size=tuple(cfg["data"]["volume_size"]),
        )

        # Phrase encoder
        self.phrase_encoder = PhraseEncoder(
            model_name=cfg["phrase_encoder"]["model_name"],
            freeze=cfg["phrase_encoder"]["freeze"],
        )

        # Dual-stream entity aligner
        self.entity_aligner = DualStreamEntityAligner(
            hidden_dim=cfg["entity_aligner"]["hidden_dim"],
            num_heads=cfg["entity_aligner"]["num_heads"],
            ogca_top_k=cfg["entity_aligner"]["ogca"]["top_k"],
            ogca_delta=cfg["entity_aligner"]["ogca"]["delta"],
            lgca_alpha_init=cfg["entity_aligner"]["lgca"]["alpha_init"],
            phrase_dim=cfg["phrase_encoder"]["hidden_size"],
            ogca_max_kv_tokens=cfg["entity_aligner"]["ogca"].get("max_kv_tokens", 256),
        )

        # Prompt builder
        self.prompt_builder = PromptBuilder(
            visual_in=cfg["vision"]["embed_dim"],
            text_in=cfg["entity_aligner"]["hidden_dim"],
            llm_hidden=cfg["mapping"]["llm_hidden"],
            num_visual_tokens=cfg["mapping"].get("num_visual_tokens", 64),
        )

        # LLM
        self.llm = LLMWrapper(
            model_path=cfg["llm"]["model_path"],
            lora_r=cfg["llm"]["lora"]["r"],
            lora_alpha=cfg["llm"]["lora"]["alpha"],
            lora_dropout=cfg["llm"]["lora"]["dropout"],
            target_modules=cfg["llm"]["lora"]["target_modules"],
            max_new_tokens=cfg["llm"]["max_new_tokens"],
        )

        # Instruction tokens (learnable or fixed)
        self.instruction_text = (
            "You are a radiologist. Based on the following chest CT scan features, "
            "generate a detailed radiology report."
        )

    def _get_instruction_embeds(self, batch_size, device):
        """Encode the instruction text as LLM input embeddings."""
        tokens = self.llm.tokenizer(
            [self.instruction_text] * batch_size,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        ).to(device)
        with torch.no_grad():
            embed_layer = self.llm.get_input_embeddings()
            inst_embeds = embed_layer(tokens["input_ids"])
        return inst_embeds

    def forward(self, batch, generate=False):
        """
        Args:
            batch: dict with keys:
                - volume: [B, 1, D, H, W]
                - organ_phrases: list of str
                - lesion_phrases: list of str
                - input_ids: [B, seq_len] (training only)
                - attention_mask: [B, seq_len] (training only)
                - report_text: list of str
            generate: if True, generate reports instead of computing loss
        Returns:
            loss (training) or generated_ids (inference)
        """
        device = batch["volume"].device
        B = batch["volume"].shape[0]

        # 1. Vision encoder
        vision_tokens, grid_shape = self.vision_encoder(batch["volume"])

        # 2. Phrase encoder
        organ_embeds, lesion_embeds = self.phrase_encoder(
            batch["organ_phrases"], batch["lesion_phrases"], device
        )

        # 3. Dual-stream aligner
        organ_aligned, lesion_aligned = self.entity_aligner(
            vision_tokens, organ_embeds, lesion_embeds, grid_shape
        )

        # 4. Instruction embeddings
        inst_embeds = self._get_instruction_embeds(B, device)

        # 5. Prompt builder
        prefix_embeds, prefix_len = self.prompt_builder(
            vision_tokens, organ_aligned, lesion_aligned, inst_embeds
        )

        # 6. LLM
        if generate:
            self.llm.model.config.use_cache = True
            generated = self.llm(prefix_embeds)
            self.llm.model.config.use_cache = False
            return generated
        else:
            # Build labels from input_ids (shift is handled inside HF model)
            labels = batch["input_ids"].clone()
            labels[labels == self.llm.tokenizer.pad_token_id] = -100

            loss = self.llm(
                prefix_embeds,
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels,
            )
            return loss

    def generate_report(self, batch):
        """Generate reports for a batch."""
        generated_ids = self.forward(batch, generate=True)
        reports = self.llm.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )
        return reports
