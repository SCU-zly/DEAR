#!/usr/bin/env python
"""Quick smoke test to verify the DEAR pipeline runs end-to-end."""

import os
import sys
import yaml
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.bimcv_r import load_phrases
from models.dear import DEARModel


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, "configs/default.yaml")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Use smaller vision encoder for smoke test
    cfg["vision"]["depth"] = 2
    cfg["vision"]["embed_dim"] = 256
    cfg["vision"]["num_heads"] = 4
    cfg["entity_aligner"]["hidden_dim"] = 256
    cfg["mapping"]["visual_in"] = 256
    cfg["data"]["volume_size"] = [16, 64, 64]
    cfg["vision"]["patch_size"] = [4, 16, 16]
    cfg["entity_aligner"]["ogca"]["top_k"] = 4
    cfg["entity_aligner"]["ogca"]["delta"] = 1
    cfg["entity_aligner"]["ogca"]["max_kv_tokens"] = 32
    cfg["mapping"]["num_visual_tokens"] = 8

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load phrases
    organ_phrases = load_phrases(
        os.path.join(project_root, cfg["data"]["organ_phrases"])
    )
    lesion_phrases = load_phrases(
        os.path.join(project_root, cfg["data"]["lesion_phrases"])
    )
    print(f"Organs: {len(organ_phrases)}, Lesions: {len(lesion_phrases)}")

    # Build model
    print("Building model...")
    model = DEARModel(cfg)
    model = model.to(device)
    model.train()

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total:,} total, {trainable:,} trainable")

    # Create fake batch
    B = 2
    D, H, W = cfg["data"]["volume_size"]
    volume = torch.randn(B, 1, D, H, W, device=device)

    tokenizer = model.llm.tokenizer
    texts = ["This is a test radiology report.", "Normal chest CT findings."]
    encoded = tokenizer(
        texts, max_length=64, padding="max_length",
        truncation=True, return_tensors="pt"
    ).to(device)

    batch = {
        "volume": volume,
        "organ_phrases": organ_phrases,
        "lesion_phrases": lesion_phrases,
        "report_text": texts,
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }

    # Forward pass
    print("Running forward pass...")
    with torch.cuda.amp.autocast(enabled=True):
        loss = model(batch)
    print(f"Loss: {loss.item():.4f}")

    # Backward pass
    print("Running backward pass...")
    loss.backward()
    print("Backward pass OK!")

    # Check gradients exist
    grad_count = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"Parameters with gradients: {grad_count}")

    print("\nSmoke test PASSED!")


if __name__ == "__main__":
    main()
