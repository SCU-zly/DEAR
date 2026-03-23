import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom


class BIMCVRDataset(Dataset):
    """BIMCV-R dataset for chest CT report generation.

    Uses lightweight nibabel + scipy.ndimage.zoom to avoid
    high memory usage from MONAI's full transform chain in DataLoader workers.
    """

    def __init__(self, csv_path, data_root, volume_size=(32, 256, 256),
                 organ_phrases=None, lesion_phrases=None, max_report_len=512,
                 tokenizer=None, is_train=True):
        self.df = pd.read_csv(csv_path)
        self.data_root = data_root
        self.volume_size = volume_size
        self.organ_phrases = organ_phrases or []
        self.lesion_phrases = lesion_phrases or []
        self.max_report_len = max_report_len
        self.tokenizer = tokenizer
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def _load_volume(self, path):
        import nibabel as nib
        full_path = os.path.join(self.data_root, path)
        if not os.path.exists(full_path):
            return torch.zeros(1, *self.volume_size)
        try:
            img = nib.load(full_path)
            data = img.get_fdata(dtype=np.float32)

            # Clip to CT window and normalize to [0, 1]
            data = np.clip(data, -1024, 1024)
            data = (data + 1024.0) / 2048.0

            # Resize to target volume_size using scipy zoom
            D, H, W = self.volume_size
            factors = (D / data.shape[0], H / data.shape[1], W / data.shape[2])
            data = zoom(data, factors, order=1)  # bilinear

            vol = torch.from_numpy(data).float().unsqueeze(0)  # [1, D, H, W]
            return vol
        except Exception:
            return torch.zeros(1, *self.volume_size)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume = self._load_volume(row["path"])
        report_text = str(row["Report_en"]) if pd.notna(row["Report_en"]) else ""

        item = {
            "volume": volume,
            "report_text": report_text,
            "organ_phrases": self.organ_phrases,
            "lesion_phrases": self.lesion_phrases,
            "meta": {
                "patient_id": str(row.get("PatientID", "")),
                "report_id": str(row.get("ReportID", "")),
                "path": str(row.get("path", "")),
            },
        }

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                report_text,
                max_length=self.max_report_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            item["input_ids"] = encoded["input_ids"].squeeze(0)
            item["attention_mask"] = encoded["attention_mask"].squeeze(0)

        return item


def load_phrases(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def collate_fn(batch):
    volumes = torch.stack([b["volume"] for b in batch])
    result = {
        "volume": volumes,
        "report_text": [b["report_text"] for b in batch],
        "organ_phrases": batch[0]["organ_phrases"],
        "lesion_phrases": batch[0]["lesion_phrases"],
        "meta": [b["meta"] for b in batch],
    }
    if "input_ids" in batch[0]:
        result["input_ids"] = torch.stack([b["input_ids"] for b in batch])
        result["attention_mask"] = torch.stack([b["attention_mask"] for b in batch])
    return result
