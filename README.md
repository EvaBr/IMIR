# IMIR - Intermodal Image Representations for Image Registration
IMIRs (Intermodal Image Representations) are shared, image-like representations that map images from different modalities into a common space for easier multimodal registration. They are learned using a loss that combines image similarity, mutual information, gradient alignment, and distribution matching to preserve spatial structures and fine details across modalities.


## Table of Contents

- [Introduction](#introduction)
- [How does it work?](#how-does-it-work)
- [Key findings of the paper](#key-findings-of-the-paper)
- [Datasets](#datasets)
- [Creation of IMIR](#creation-of-cbir)
- [Scripts](#scripts)



## Introduction
Multimodal imaging is a powerful tool used for many tissue characterizations as well as cancer diagnostics. Often these modalities have to be captured by different sensors or imaging devices and spatial alignment of the resulting images has to be done either manually or by the means of multimodal image registration. IMIRs is a representation-learning method for multimodal image registration that maps images from different modalities into a shared, image-like representation. Its novel training objective combines similarity, mutual information, cross-modal gradient alignment, and distribution matching to preserve fine-scale structural details. IMIRs are trained on paired images without transformation labels, require limited training data, and do not need an initial alignment during inference. We evaluate the method on aerial, cytological, and histological multimodal registration benchmarks using both SIFT-based and intensity-based registration approaches. IMIRs achieve near-perfect registration on aerial images, improve cytological registration success by 19.7% over CoMIRs, and demonstrate strong performance in few-shot settings.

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


