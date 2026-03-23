# DEAR: Dual-Stream Entity Alignment for 3D Radiology Report Generation

Official PyTorch implementation of **"Mitigating Entity Hallucinations in 3D Radiology Report Generation via Dual-Stream Alignment"** (AAAI 2026).

## Abstract

Entity hallucination poses a major challenge in radiology report generation (RRG), particularly for 3D CT scans where complex spatial contexts amplify factual errors. Current methods use unified cross-attention for volume-phrase alignment, failing to account for anatomical specificity during the alignment process.

We introduce the **Dual-stream Entity Alignment Reporting network (DEAR)** that separately models organ and lesion entities to resolve anatomical bias:

- **Organ-Guided Cross-Attention (OGCA)**: enforces structural consistency by retrieving top-*k* voxel tokens via similarity and preserving spatial connectivity through morphological dilation.
- **Lesion-Guided Cross-Attention (LGCA)**: enhances anomaly sensitivity via phrase-weighted attention and refines lesion boundaries using 3D residual Laplacian filtering.

## Architecture

```
3D CT Volume
    |
    v
[Vision Encoder]  (3D ViT: patch embedding + transformer)
    |
    v
vision_tokens (N, E)
    |
    +---> [OGCA] <--- organ_phrase_embeds   (from BiomedBERT)
    |         |
    |         v
    |     organ_aligned_features
    |
    +---> [LGCA] <--- lesion_phrase_embeds  (from BiomedBERT)
    |         |
    |         v
    |     lesion_aligned_features
    |
    v
[Prompt Builder]  (Perceiver pooling + Mv/Mt mapping)
    |
    v
prefix_embeds  -->  [LLM + LoRA]  -->  Report
```

## Project Structure

```
DEAR/
├── configs/default.yaml                   # All hyperparameters
├── datasets/bimcv_r.py                    # BIMCV-R dataset loader
├── models/
│   ├── dear.py                            # Full model assembly
│   ├── vision/encoder.py                  # 3D Vision Transformer
│   ├── text/phrase_encoder.py             # BiomedBERT phrase encoder
│   ├── entity_aligner/dual_stream.py      # OGCA + LGCA
│   └── llm/
│       ├── prompt_builder.py              # Perceiver pooling + Mv/Mt projection
│       └── llm_wrapper.py                 # LLM + LoRA wrapper
├── trainers/trainer.py                    # Training loop (DDP-ready)
├── scripts/
│   ├── train.py                           # Training entry point
│   └── smoke_test.py                      # Quick end-to-end verification
└── resources/entity_phrases/
    ├── organs.txt                         # 32 organ phrases
    └── lesions.txt                        # 48 lesion phrases
```

## Installation

```bash
conda create -n dear python=3.9
conda activate dear

pip install torch==2.0.1 torchvision --index-url https://download.pytorch.org/whl/cu117
pip install transformers==4.28.1 peft==0.7.1
pip install nibabel scipy einops pyyaml pandas
```

## Data Preparation (BIMCV-R)

We provide instructions using [BIMCV-R](https://bimcv.cipf.es/) as the default dataset.

### 1. Download BIMCV-R

Obtain the dataset and organize it as follows:

```
/path/to/BIMCV-R/
├── data_root/                  # .nii.gz CT volumes
│   ├── sub-S03048_ses-E20387_acq-2_run-3_bp-chest_ct.nii.gz
│   ├── sub-S03048_ses-E50810_run-3_bp-chest_ct.nii.gz
│   └── ...
├── train.csv                   # Training split
├── valid.csv                   # Validation split
└── test.csv                    # Test split
```

Each CSV file should contain the following columns:

| Column | Description |
|--------|-------------|
| `PatientID` | Patient identifier |
| `ReportID` | Report/session identifier |
| `path` | Filename of the `.nii.gz` volume (relative to `data_root/`) |
| `Report_en` | English radiology report text |

### 2. Configure paths

Edit `configs/default.yaml`:

```yaml
data:
  data_root: /path/to/BIMCV-R/data_root
  csv_root: /path/to/BIMCV-R

llm:
  model_path: meta-llama/Llama-2-7b-chat-hf   # or local path
```

## Training

### Single GPU

```bash
python scripts/train.py --config configs/default.yaml
```

### Multi-GPU (DDP)

```bash
# 2 GPUs
torchrun --nproc_per_node=2 scripts/train.py --config configs/default.yaml

# 4 GPUs
torchrun --nproc_per_node=4 scripts/train.py --config configs/default.yaml
```

### Quick Smoke Test

Verify the full pipeline runs end-to-end with synthetic data (no dataset required):

```bash
python scripts/smoke_test.py
```

## Configuration Guide

All hyperparameters are in `configs/default.yaml`. Key parameters for different hardware:

### Memory-sensitive parameters

| Parameter | Description | Default | Effect on VRAM |
|-----------|-------------|---------|----------------|
| `mapping.num_visual_tokens` | Vision tokens after Perceiver pooling | 64 | +2-6 GB per doubling |
| `data.max_report_len` | Max report token length | 256 | +3-5 GB at 512 |
| `vision.depth` | Vision encoder transformer layers | 6 | +1-2 GB at 12 |
| `entity_aligner.ogca.delta` | OGCA dilation radius | 1 | +1-3 GB at 3 |
| `training.batch_size` | Per-GPU batch size | 1 | +5-10 GB per step |

### Hardware-specific recommendations

<details>
<summary><b>2x RTX 4090 (24GB) — default config</b></summary>

The default `configs/default.yaml` is tuned for this setup.

```bash
torchrun --nproc_per_node=2 scripts/train.py --config configs/default.yaml
```
</details>

<details>
<summary><b>2x A100 (40GB)</b></summary>

```yaml
vision:
  depth: 12
mapping:
  num_visual_tokens: 128
data:
  max_report_len: 512
entity_aligner:
  ogca:
    top_k: 64
    delta: 2
    max_kv_tokens: 512
training:
  batch_size: 2
  grad_accum_steps: 8
```
</details>

<details>
<summary><b>4x A100 (80GB)</b></summary>

```yaml
vision:
  depth: 12
mapping:
  num_visual_tokens: 256
data:
  max_report_len: 512
entity_aligner:
  ogca:
    top_k: 64
    delta: 3
    max_kv_tokens: 1024
training:
  batch_size: 4
  grad_accum_steps: 4
```
</details>

<details>
<summary><b>Single RTX 4090 (24GB)</b></summary>

```yaml
vision:
  depth: 4
mapping:
  num_visual_tokens: 32
data:
  max_report_len: 128
  volume_size: [16, 128, 128]
training:
  batch_size: 1
  grad_accum_steps: 32
```

Or use 4-bit QLoRA (requires `pip install bitsandbytes`).
</details>

## Numerical Precision

The training pipeline uses the following precision scheme:

| Component | Precision | Notes |
|-----------|-----------|-------|
| Base LLM (Llama-2) | fp16 | Frozen, no gradients |
| LoRA adapters | fp32 | Upcast for stable training |
| Vision encoder | fp32 | Trainable |
| Entity aligner | fp32 | Trainable |
| Forward autocast | bf16 | RTX 4090 / A100 / H100 native support |

For GPUs without bf16 support (e.g., V100), the trainer will fall back to no autocast. You may also manually enable fp16 autocast with `GradScaler` — see `trainers/trainer.py` for details.

## Citation

```bibtex
@inproceedings{zly2026dear,
  title={Mitigating Entity Hallucinations in 3D Radiology Report Generation via Dual-Stream Alignment},
  author={Liyang Zhang and others},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026}
}
```

## Contact

For inquiries, please contact: `scu_zly@stu.scu.edu.cn`
