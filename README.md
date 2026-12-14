# MolDGR

**Molecularly Regularized Dual-Graph Learning for Spatial Transcriptomics Prediction from Histopathology Images**

> **The training code will be released upon acceptance of the paper.**

This release includes preprocessing, model architecture and checkpoint inference. Training and evaluation implementations, datasets and weights are not included.

![MolDGR architecture showing H&E patch encoding, spatial and semantic graph branches, gated fusion, and molecular supervision during training](figures/MolDGR.png)

MolDGR predicts expression for 250 genes at each tissue spot. A LoRA-adapted UNI encoder extracts patch features. Two graph attention networks add spatial and morphological context, and a gate combines the three representations. During training, a molecular encoder provides contrastive supervision. The prediction path uses histology and spot coordinates.

[Requirements](#requirements) · [Installation](#installation) · [Project Structure](#project-structure) · [Usage](#usage) · [Configuration](#configuration) · [Citation](#citation)

## Requirements

- Python 3.11, PyTorch 2.4.1, torchvision 0.19.1 and PyTorch Lightning 2.5.0.post0.
- CUDA 12.1 for GPU inference, or use `--device cpu` for CPU inference.
- Original [UNI](https://huggingface.co/MahmoodLab/UNI) ViT-L/16 weights (`pytorch_model.bin`). The selected profile specifies the expected SHA-256.
- The `vips` command-line tools for cropping patches from whole-section images.

## Installation

Clone the repository and install its dependencies in an isolated environment.

```bash
git clone https://github.com/fruit2rbj/MolDGR.git
cd MolDGR
conda create -n moldgr python=3.11 -y
conda activate moldgr
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
moldgr --help
```

The editable installation reads [requirements.txt](requirements.txt). On Ubuntu, install `libvips-tools` if you need to extract patches. Datasets and pretrained weights are supplied separately.

## Project Structure

```text
MolDGR/
├── config/             # One profile.json and ordered genes.npy per dataset
├── figures/            # Model overview
├── src/
│   ├── dataset/        # Section readers, patch datasets and graph loading
│   ├── preprocess/     # Patch extraction, expression alignment and dual graphs
│   ├── model/          # UNI, LoRA, graph attention, fusion and molecular encoder
│   ├── experiment/     # Checkpoint inference and prediction export
│   ├── main.py         # Command-line entry point
│   └── utils.py        # Profile selection, splits and integrity checks
├── tests/              # Alignment, profile and command-line tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Usage

### Datasets

| Dataset | Profile | Held-out folds | Sections | Spots | LoRA rank | Checkpoint monitor |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Her2ST | [her2st](config/her2st/profile.json) | 8 | 36 | 13,620 | 16 | Pooled PCC-50 |
| ST-Net | [stnet](config/stnet/profile.json) | 8 | 68 | 30,627 | 16 | Pooled PCC-50 |
| SCC | [scc](config/scc/profile.json) | 4 | 12 | 8,671 | 16 | Pooled PCC-50 |
| PCW | [pcw](config/pcw/profile.json) | 3 | 19 | 3,052 | 4 | Pooled PCC-250 |

The three cancer datasets use patient-grouped folds. PCW holds out one developmental stage per fold. Set these variables once in Bash. Replace the paths with your dataset root and UNI checkpoint.

```bash
DATASET=her2st
DATA=/path/to/her2st
UNI=/path/to/pytorch_model.bin
```

Run the stages below from the project root. The installed `moldgr` command is equivalent to `python src/main.py`. The default workspace is `work/<dataset>/`. To use a different directory, pass the same `--work-dir PATH` to each stage.

### Preprocessing

Start with section-level count tables, coordinates and H&E images or existing 224 × 224 RGB patches. Each count table must contain the genes in the selected profile.

| Input | Her2ST, ST-Net and SCC | PCW |
| --- | --- | --- |
| Counts | `ST-cnts/<section>_sub.parquet` | `gene_exp/<section>_count.csv` |
| Coordinates | `ST-spotfiles/<section>_selection.tsv` | `coord/<section>_coord.csv` |
| Images | `image/<section>.png` or native `ST-imgs/` | `image/<section>.png` |
| Patch table | `patches/<section>/per_patch.csv` or native section folder | `PCW/<section>/per_patch.csv` |

Use array IDs such as `12x34` for the Parquet index and TSV columns `x`, `y`, `pixel_x`, `pixel_y`. PCW uses spot IDs in the first CSV column and pixel coordinates `xaxis`, `yaxis`. Patch tables contain `x`, `y` and `path`.

```bash
python src/main.py preprocess --dataset "$DATASET" --data-root "$DATA" --uni "$UNI"
```

Add `--extract-patches` on the first run if only whole-section images are available. This writes patches under the data root. Preprocessing normalizes counts to 10,000 per spot on the fixed panel, applies `log10(1+x)` and averages available spots within a 3 × 3 window. It then builds both graphs from frozen UNI features and coordinates and checks spot order and edge indices.

For individual stages, see `moldgr extract-patches --help`, `moldgr prepare --help`, `moldgr graphs --help` and `moldgr validate-graphs --help`. Use only trusted graph files with `--historical-graphs`.

### Inference

Supply a compatible MolDGR checkpoint for the selected dataset and held-out fold. UNI weights alone do not contain the trained MolDGR parameters. The command below uses the prepared workspace and does not pass the expression targets to the model.

```bash
python src/main.py predict --dataset "$DATASET" --data-root "$DATA" --uni "$UNI" \
    --fold 0 --checkpoint /path/to/best.ckpt
```

The archive `work/<dataset>/replay/fold0/predictions.npz` contains the spot-by-gene prediction matrix, gene names, spot and section IDs, and array and pixel coordinates. Use `--output PATH` for a different output directory, or `--device cpu` for CPU inference. Only load trusted checkpoints and graph files.

## Configuration

`--dataset` selects [config/<dataset>/profile.json](config/) and its ordered `genes.npy` panel. The default is `pcw`. Each profile records the split assignments, gene order, training settings, graph parameters and model settings. Use a fresh workspace when changing a profile.

### Training Configuration

The `training` block documents the settings used for each dataset. The `folds` field lists the corresponding section assignments.

| Setting | Value |
| --- | --- |
| Seed | 2020 |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.0001 |
| Schedule | StepLR, step size 25 epochs, factor 0.6 |
| Batch size | 8 for training, 1 for validation |
| Gradient accumulation / clipping | 4 batches / 1.0 |
| Precision | `16-mixed` |
| Maximum epochs / patience | 200 / 20 |

The dataset table lists the checkpoint selection criterion for each profile.

### Model Configuration

The `graph` block controls [graph construction](src/preprocess/graphs.py). The `model` block supplies parameters to [MolDGR](src/model/moldgr.py), including `lora_rank`, `lora_alpha`, `emb_dim` and `graph_num_heads`.

| Component | Setting |
| --- | --- |
| UNI | ViT-L/16, 1,024 features per patch |
| LoRA | Rank from the dataset profile, alpha 32, dropout 0.1 |
| Spatial graph | 8 coordinate neighbors, 8 clusters |
| Semantic graph | 20 feature neighbors, 10 clusters |
| Graph attention | 8, 8, 8 and 1 heads, respectively |
| Fused embedding | 512 dimensions |
| Molecular encoder | Two intra-spot and two inter-spot layers, 4 heads each |
| Contrastive alignment | Independent 128-dimensional visual and molecular projections |
| Prediction | 250 genes per spot |

## Citation

Ren et al. *MolDGR: Molecularly Regularized Dual-Graph Learning for Spatial Transcriptomics Prediction from Histopathology Images*.
