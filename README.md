# IMIR - Intermodal Image Representations for Image Registration
Image-based data analysis often relies on images acquired with multiple imaging modalities, whose complementary information can help address challenging tasks. However, effectively combining these modalities requires accurate pixel- or voxel-level multimodal image registration.
Representation learning addresses these differences by mapping each modality to a shared, image-like representation, thereby converting multimodal registration into a generally easier monomodal problem. In this work, we introduce Intermodal Image Representations (IMIRs), a representation learning method based on a novel loss function that combines similarity, mutual information, cross-modal gradient alignment, and distribution-matching terms. IMIRs are trained on paired images without transformation labels, require little training data, and do not require an initial alignment at inference time. We evaluate IMIRs on three public multimodal rigid registration benchmarks (aerial, cytological, and histological images) using both feature-based SIFT and intensity-based alpha-AMD registration. IMIRs reach near-perfect registration success on aerial images and improve it on cytological images by 19.7% over contrastive representations (CoMIRs). Few-shot experiments demonstrate that IMIRs degrade substantially less than CoMIRs trained on the same data, maintaining relatively high registration success despite limited training data.


## Table of Contents

- [Introduction](#introduction)
- [How does it work?](#how-does-it-work)
- [Key findings of the paper](#key-findings-of-the-paper)
- [Datasets](#datasets)
- [Creation of IMIR](#creation-of-cbir)
- [Scripts](#scripts)
- [Citation](#citation)


## Introduction
Multimodal imaging is a powerful tool used for many tissue characterizations as well as cancer diagnostics. The developments in the field of Digital Pathology make it possible that large datasets can be automatically acquired. 

<p align="center">
  <img src="resources/ImgRetrieval.png" width=700 />
</p>

## How does it work?

## Key findings of the paper

## Datasets
We used the following publicly available dataset:
* Multimodal Biomedical Dataset for Evaluating Registration Methods: https://zenodo.org/record/3874362

## Creation of IMIR

## Scripts

## Citation

