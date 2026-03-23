import torch
import torch.nn as nn
import math
from einops import rearrange


class PatchEmbed3D(nn.Module):
    """3D Patch Embedding for CT volumes."""

    def __init__(self, in_channels=1, patch_size=(4, 16, 16), embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: [B, C, D, H, W]
        x = self.proj(x)  # [B, E, d, h, w]
        grid_shape = x.shape[2:]  # (d, h, w)
        x = rearrange(x, "b e d h w -> b (d h w) e")
        x = self.norm(x)
        return x, grid_shape


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class VisionEncoder(nn.Module):
    """3D Vision Transformer encoder for CT volumes.

    Outputs vision_tokens and grid_shape for the entity aligner.
    """

    def __init__(self, in_channels=1, patch_size=(4, 16, 16), embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, drop_rate=0.0,
                 volume_size=(32, 256, 256)):
        super().__init__()
        self.patch_embed = PatchEmbed3D(in_channels, patch_size, embed_dim)

        # Compute number of patches
        grid_d = volume_size[0] // patch_size[0]
        grid_h = volume_size[1] // patch_size[1]
        grid_w = volume_size[2] // patch_size[2]
        num_patches = grid_d * grid_h * grid_w

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """
        Args:
            x: [B, 1, D, H, W]
        Returns:
            vision_tokens: [B, N, E]
            grid_shape: (d, h, w) tuple
        """
        x, grid_shape = self.patch_embed(x)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, grid_shape
