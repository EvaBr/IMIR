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
  <img src="resources/IMIR_overview.png" width=700 />
</p>

## How does it work?
IMIRs use a two-stream, group-equivariant ResNet to process images from two different modalities and generate corresponding, single-channel image-like representations. The network is trained on paired image patches without transformation labels or explicit registration supervision. Its loss combines representation similarity, mutual information, cross-modal gradient alignment, and distribution matching to encourage shared structure, preserve fine details, and prevent feature collapse. After training, the modality-specific images are transformed into visually consistent IMIRs, reducing multimodal registration to a standard monomodal registration problem. These representations can then be registered using established methods such as SIFT or α-AMD, without requiring an initial alignment during inference.

## Key findings of the paper

* **IMIRs achieved near-perfect registration on aerial imagery**, reaching 99.8% registration success with SIFT and 99.1% with α-AMD.

* **IMIRs substantially improved intensity-based registration on cytological images**, outperforming the current state of the art method by 19.7 percentage points on the cytological dataset and by 7.3 percentage points on aerial dataset.

* **IMIRs were more data-efficient than the current SotA in few-shot experiments**, degrading less as the number of training pairs decreased and remaining effective - even when trained with a single paired image.


## Datasets
We used the following publicly available dataset:
* Multimodal Biomedical Dataset for Evaluating Registration Methods: https://zenodo.org/record/3874362



## Reproduction of the results
The following section describes the steps required to reproduce the results.

### 1) Requirements
Requirements are in the requirements.txt file

### 2) Training 
#### 2.1) Histological Dataset


#### 2.2) Cytological Dataset

#### 2.3) Aerial Dataset

### 3) Inference 
#### 3.1) Histological Dataset


#### 3.2) Cytological Dataset

#### 3.3) Aerial Dataset

### 4) Registration


## Scripts


