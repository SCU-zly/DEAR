import torch
import torch.nn as nn
import torch.nn.functional as F


class OGCA(nn.Module):
    """Organ-Guided Cross Attention.

    Memory-efficient: processes organ phrases in chunks and caps
    dilated KV length to max_kv_tokens.
    """

    def __init__(self, hidden_dim=768, num_heads=8, top_k=32, delta=1,
                 max_kv_tokens=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.delta = delta
        self.max_kv_tokens = max_kv_tokens

        self.proj_phrase = nn.Linear(hidden_dim, hidden_dim)
        self.proj_visual = nn.Linear(hidden_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def _select_tokens_for_phrase(self, sim_bp, grid_shape, visual_tokens_b):
        """Select and dilate tokens for a single (batch, phrase) pair.

        Args:
            sim_bp: [N] similarity for one phrase
            grid_shape: (d, h, w)
            visual_tokens_b: [N, E]
        Returns:
            kv_tokens: [K, E] where K <= max_kv_tokens
        """
        N = sim_bp.shape[0]
        d, h, w = grid_shape

        k = min(self.top_k, N)
        _, topk_idx = sim_bp.topk(k)  # [k]

        # Build mask, dilate via max_pool3d
        mask = torch.zeros(1, 1, d, h, w, device=sim_bp.device)
        mask.view(-1)[topk_idx] = 1.0

        if self.delta > 0:
            ks = 2 * self.delta + 1
            mask = F.max_pool3d(mask, kernel_size=ks, stride=1, padding=self.delta)

        selected = mask.view(-1).nonzero(as_tuple=True)[0]  # [K]

        # Cap at max_kv_tokens — keep the highest-similarity ones
        if selected.shape[0] > self.max_kv_tokens:
            scores = sim_bp[selected]
            _, keep = scores.topk(self.max_kv_tokens)
            selected = selected[keep]

        return visual_tokens_b[selected]  # [K, E]

    def forward(self, visual_tokens, organ_embeds, grid_shape):
        """
        Args:
            visual_tokens: [B, N, E]
            organ_embeds: [P, E]
            grid_shape: (d, h, w)
        Returns:
            organ_aligned: [B, P, E]
        """
        B, N, E = visual_tokens.shape
        P = organ_embeds.shape[0]

        v_proj = F.normalize(self.proj_visual(visual_tokens), dim=-1)
        p_proj = F.normalize(self.proj_phrase(organ_embeds), dim=-1)

        # Cosine similarity: [B, P, N]
        sim = torch.matmul(p_proj.unsqueeze(0).expand(B, -1, -1),
                           v_proj.transpose(1, 2))

        organ_query = organ_embeds.unsqueeze(0).expand(B, -1, -1)
        results = []

        # Process phrase by phrase to avoid B*P explosion in memory
        for p_idx in range(P):
            q = organ_query[:, p_idx:p_idx+1, :]  # [B, 1, E]

            # Gather KV for each batch element, pad to same length
            kv_list = []
            for b in range(B):
                kv_b = self._select_tokens_for_phrase(
                    sim[b, p_idx], grid_shape, visual_tokens[b]
                )
                kv_list.append(kv_b)

            max_len = max(kv.shape[0] for kv in kv_list)
            kv_padded = torch.zeros(B, max_len, E, device=visual_tokens.device)
            kv_mask = torch.ones(B, max_len, dtype=torch.bool, device=visual_tokens.device)
            for b, kv in enumerate(kv_list):
                kv_padded[b, :kv.shape[0]] = kv
                kv_mask[b, :kv.shape[0]] = False  # False = attend

            attn_out, _ = self.cross_attn(q, kv_padded, kv_padded,
                                          key_padding_mask=kv_mask)
            results.append(attn_out.squeeze(1))  # [B, E]

        attn_out = torch.stack(results, dim=1)  # [B, P, E]

        out = self.norm(organ_query + attn_out)
        out = out + self.ffn(self.norm2(out))
        return out


class LGCA(nn.Module):
    """Lesion-Guided Cross Attention.

    Uses gradient checkpointing for the cross-attention to save memory.
    """

    def __init__(self, hidden_dim=768, num_heads=8, alpha_init=0.5):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.proj_phrase = nn.Linear(hidden_dim, hidden_dim)
        self.proj_visual = nn.Linear(hidden_dim, hidden_dim)

        self.alpha = nn.Parameter(torch.tensor(alpha_init))

        laplacian = torch.zeros(1, 1, 3, 3, 3)
        laplacian[0, 0, 1, 1, 1] = -6.0
        laplacian[0, 0, 0, 1, 1] = 1.0
        laplacian[0, 0, 2, 1, 1] = 1.0
        laplacian[0, 0, 1, 0, 1] = 1.0
        laplacian[0, 0, 1, 2, 1] = 1.0
        laplacian[0, 0, 1, 1, 0] = 1.0
        laplacian[0, 0, 1, 1, 2] = 1.0
        self.register_buffer("laplacian_kernel", laplacian)

        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, visual_tokens, lesion_embeds, grid_shape):
        B, N, E = visual_tokens.shape
        d, h, w = grid_shape
        P = lesion_embeds.shape[0]

        v_proj = F.normalize(self.proj_visual(visual_tokens), dim=-1)
        p_proj = F.normalize(
            self.proj_phrase(lesion_embeds), dim=-1
        ).unsqueeze(0).expand(B, -1, -1)

        sim = torch.bmm(p_proj, v_proj.transpose(1, 2))  # [B, P, N]
        weights = F.softmax(sim, dim=-1)

        # Laplacian enhancement on attention weights
        attn_3d = weights.view(B * P, 1, d, h, w)
        laplacian_out = F.conv3d(attn_3d, self.laplacian_kernel, padding=1)
        laplacian_out = laplacian_out.view(B, P, N)

        enhanced_weights = weights + self.alpha * laplacian_out
        enhanced_weights = F.softmax(enhanced_weights, dim=-1)
        enhanced_vis = torch.bmm(enhanced_weights, visual_tokens)  # [B, P, E]

        lesion_query = lesion_embeds.unsqueeze(0).expand(B, -1, -1)

        attn_out, _ = self.cross_attn(lesion_query, visual_tokens, visual_tokens)

        combined = attn_out + enhanced_vis
        out = self.norm(lesion_query + combined)
        out = out + self.ffn(self.norm2(out))
        return out


class DualStreamEntityAligner(nn.Module):
    """Dual-stream entity aligner with OGCA and LGCA."""

    def __init__(self, hidden_dim=768, num_heads=8,
                 ogca_top_k=32, ogca_delta=1, lgca_alpha_init=0.5,
                 phrase_dim=768, ogca_max_kv_tokens=256):
        super().__init__()
        self.ogca = OGCA(hidden_dim, num_heads, ogca_top_k, ogca_delta,
                         ogca_max_kv_tokens)
        self.lgca = LGCA(hidden_dim, num_heads, lgca_alpha_init)
        if phrase_dim != hidden_dim:
            self.phrase_proj = nn.Linear(phrase_dim, hidden_dim)
        else:
            self.phrase_proj = nn.Identity()

    def forward(self, visual_tokens, organ_embeds, lesion_embeds, grid_shape):
        organ_embeds = self.phrase_proj(organ_embeds)
        lesion_embeds = self.phrase_proj(lesion_embeds)
        organ_aligned = self.ogca(visual_tokens, organ_embeds, grid_shape)
        lesion_aligned = self.lgca(visual_tokens, lesion_embeds, grid_shape)
        return organ_aligned, lesion_aligned
