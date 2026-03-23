import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class PhraseEncoder(nn.Module):
    """Encodes entity phrases (organ/lesion) using a pretrained biomedical LM.

    Caches phrase embeddings after the first forward pass to avoid redundant computation.
    """

    def __init__(self, model_name="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
                 freeze=True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

        # Cache
        self._organ_cache = None
        self._lesion_cache = None

    def _encode_phrases(self, phrases, device):
        """Encode a list of phrases to embeddings."""
        encoded = self.tokenizer(
            phrases, padding=True, truncation=True,
            max_length=32, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = self.model(**encoded)
        # Use CLS token as phrase embedding
        return outputs.last_hidden_state[:, 0, :]  # [num_phrases, hidden]

    def forward(self, organ_phrases, lesion_phrases, device):
        """
        Returns:
            organ_embeds: [num_organs, hidden]
            lesion_embeds: [num_lesions, hidden]
        """
        if self._organ_cache is None or self._organ_cache.device != device:
            self._organ_cache = self._encode_phrases(organ_phrases, device)
        if self._lesion_cache is None or self._lesion_cache.device != device:
            self._lesion_cache = self._encode_phrases(lesion_phrases, device)
        return self._organ_cache, self._lesion_cache

    def reset_cache(self):
        self._organ_cache = None
        self._lesion_cache = None
