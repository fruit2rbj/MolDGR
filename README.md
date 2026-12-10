# MolDGR

**Molecularly Regularized Dual-Graph Learning for Spatial Transcriptomics Prediction from Histopathology Images**

MolDGR predicts spot-level gene expression from H&E images and spatial coordinates. This release provides data-preparation utilities; core model, graph, training, inference, and evaluation implementations are not included.

## Method

MolDGR combines LoRA-adapted histology features with spatial and semantic graphs. A training-time molecular branch provides expression-based regularization; inference uses histology and coordinates.

## Datasets

| Dataset | Resource |
| --- | --- |
| Her2ST | [HER2-positive breast cancer](https://github.com/almaan/her2st) |
| ST-Net | [Breast cancer](https://data.mendeley.com/datasets/29ntw7sh4r/5) |
| SCC | [Cutaneous squamous cell carcinoma](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144239) |
| PCW | [Developing human heart, processed collection](https://huggingface.co/datasets/jiawennnn/STimage-1K4M) |

The [selected 250-gene panels](data/selected_genes/selected_genes.xlsx) cover all four datasets. The runnable preparation utilities currently cover PCW.

## Installation

Use Python 3.11.

```sh
git clone https://github.com/fruit2rbj/MolDGR.git
cd MolDGR
python -m pip install -e .
```

Patch extraction also requires the `vips` command-line tools.

## Run

Place PCW coordinate, count, and image files under `pcw-data/coord/`, `pcw-data/gene_exp/`, and `pcw-data/image/`, named `<section>_coord.csv`, `<section>_count.csv`, and `<section>.png`.

```sh
# Skip extraction if pcw-data/PCW/<section>/ already contains patches and per_patch.csv.
moldgr extract-patches --data-root ./pcw-data
moldgr prepare --data-root ./pcw-data --output ./work/pcw/inputs
```

Prepared arrays and a manifest are written to the output directory. Use a new output directory for each preparation run.

## Citation

Ren et al. *MolDGR: Molecularly Regularized Dual-Graph Learning for Spatial Transcriptomics Prediction from Histopathology Images*.
