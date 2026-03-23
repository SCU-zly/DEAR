import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptBuilder(nn.Module):
    """Constructs the prompt embedding for the LLM.

    Includes adaptive pooling to compress vision tokens before feeding to LLM.
    Prompt = [instruction] [pooled_visual] [organ_entity] [lesion_entity]
    """

    def __init__(self, visual_in=768, text_in=768, llm_hidden=4096,
                 num_visual_tokens=64):
        super().__init__()
        self.num_visual_tokens = num_visual_tokens

        # Learnable queries for visual token pooling (perceiver-style)
        self.visual_queries = nn.Parameter(
            torch.randn(1, num_visual_tokens, visual_in) * 0.02
        )
        self.pool_attn = nn.MultiheadAttention(
            visual_in, num_heads=8, batch_first=True
        )
        self.pool_norm = nn.LayerNorm(visual_in)

        # Visual mapping Mv
        self.visual_mapping = nn.Sequential(
            nn.Linear(visual_in, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden),
        )
        # Textual mapping Mt (for entity-aligned features)
        self.organ_mapping = nn.Sequential(
            nn.Linear(text_in, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden),
        )
        self.lesion_mapping = nn.Sequential(
            nn.Linear(text_in, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden),
        )

    def forward(self, vision_tokens, organ_aligned, lesion_aligned,
                instruction_embeds=None):
        """
        Args:
            vision_tokens: [B, N_vis, E_vis]  (N_vis can be 2048)
            organ_aligned: [B, N_org, E_text]
            lesion_aligned: [B, N_les, E_text]
            instruction_embeds: [B, N_inst, E_llm] or None
        Returns:
            prefix_embeds: [B, N_prefix, E_llm]
            prefix_length: int
        """
        B = vision_tokens.shape[0]

        # Pool vision tokens: [B, 2048, E] -> [B, 64, E]
        queries = self.visual_queries.expand(B, -1, -1)
        pooled, _ = self.pool_attn(queries, vision_tokens, vision_tokens)
        pooled = self.pool_norm(queries + pooled)

        vis_proj = self.visual_mapping(pooled)             # [B, 64, E_llm]
        org_proj = self.organ_mapping(organ_aligned)       # [B, N_org, E_llm]
        les_proj = self.lesion_mapping(lesion_aligned)     # [B, N_les, E_llm]

        parts = []
        if instruction_embeds is not None:
            parts.append(instruction_embeds)
        parts.extend([vis_proj, org_proj, les_proj])

        prefix_embeds = torch.cat(parts, dim=1)
        return prefix_embeds, prefix_embeds.shape[1]
