# MolDGR

**Molecularly Regularized Dual-Graph Learning for Spatial Transcriptomics Prediction from Histopathology Images**

This is the official project repository for **MolDGR**, a framework for predicting spatial gene expression from hematoxylin and eosin (H&E) histopathology images.

> **Release status:** The code is being organized for release. This repository currently provides the project introduction; the implementation and usage instructions will be uploaded after code preparation is complete.

## Overview

MolDGR combines tissue morphology, spatial context, and molecular supervision to learn representations for spot-level gene expression prediction. Its visual branch distinguishes two complementary relationships: local anatomical continuity and similarity between morphologically related regions that may be spatially distant.

During training, paired spatial transcriptomics profiles provide structured molecular supervision. At inference, prediction uses **H&E images and spot coordinates**, without requiring the target spots' measured gene expression or executing the molecular branch.

## Method

- **Histology representation:** A pretrained UNI backbone with low-rank adaptation (LoRA) encodes H&E patches.
- **Spatial graph:** Coordinate-based connections capture local tissue organization and spatial context.
- **Semantic graph:** Morphology-based connections capture similarities between tissue regions beyond immediate spatial neighborhoods.
- **Gated fusion:** The model combines patch features with the spatial and semantic graph representations for expression prediction.
- **Molecular regularization:** A training-only molecular branch models intra-spot gene dependencies and inter-spot transcriptomic relationships. Contrastive alignment connects the resulting molecular representations with the visual features.

## Datasets

The project includes experiments on four spatial transcriptomics datasets:

| Dataset | Tissue | Dataset resource |
| --- | --- | --- |
| Her2ST | HER2-positive breast cancer | [Her2ST project](https://github.com/almaan/her2st) |
| ST-Net | Breast cancer | [Mendeley Data](https://data.mendeley.com/datasets/29ntw7sh4r/5) |
| SCC | Cutaneous squamous cell carcinoma | [GEO GSE144239](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144239) |
| PCW | Developing human heart | [EGA EGAD00001005468](https://ega-archive.org/datasets/EGAD00001005468) / [STimage-1K4M processed collection](https://huggingface.co/datasets/jiawennnn/STimage-1K4M) |

Dataset access is governed by the respective providers. These links identify the source resources; experiment-specific preprocessing, gene panels, and sample splits will be documented with the code release.

## Planned Code Release

The release is being prepared to include:

- Model implementation and environment setup instructions.
- Data preparation, patch extraction, and graph construction scripts.
- Exact selected gene lists, dataset splits, and experiment configurations.
- Training, inference, and evaluation commands.
- Reproducibility documentation and instructions for required pretrained dependencies.

Installation commands, runnable examples, and citation information will be added when the implementation is released.

## 项目简介

MolDGR 是一种从 H&E 病理图像预测空间基因表达的方法，通过空间图与语义图分别建模局部组织结构和形态相似性，并在训练阶段利用分子分支进行表达监督与跨模态对齐。推理阶段使用病理图像和 spot 坐标，无需目标位置的真实表达数据。

目前仓库仅发布项目介绍；具体代码、运行说明及复现配置将在整理完成后上传。
