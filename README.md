# VGG11 (configuration A) — Reproduction

This repository implements the VGG-11 (Configuration A) network from Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition" (2014): https://arxiv.org/pdf/1409.1556 for CS 480.

How this project mirrors VGG11
- **Architecture**: follows VGG **Configuration A** (VGG-11) with layer sequence [64, M, 128, M, 256, 256, M, 512, 512, M, 512, 512, M] where `M` = 2x2 max-pooling (total 8 convolutional weight layers + 3 fully-connected layers).
- **Convolutions**: all conv layers use 3x3 kernels, stride 1, padding 1, and are followed by ReLU nonlinearities.
- **Pooling**: 2x2 max-pooling with stride 2 between blocks, matching the paper's downsampling.
- **Classifier**: three fully-connected (FC) layers (4096, 4096, `num_classes`), consistent with the VGG design (ImageNet uses 1000 classes).
- **Implementation**: core model code is in [src/vgg_11.py](src/vgg_11.py). Model creation helper is in [src/create_model.py](src/create_model.py). Training and augmentation utilities are in [src/train.py](src/train.py) and [src/augmentation.py](src/augmentation.py).
- **Pretrained weights**: example weights are stored at [src/model/vgg11.pt](src/model/vgg11.pt) and [src/model/vgg11aug.pt](src/model/vgg11aug.pt).

Quick usage

1. Instantiate model (example):

```python
from src.create_model import create_vgg11
import torch

model = create_vgg11(num_classes=1000)
state = torch.load('src/model/vgg11.pt')
model.load_state_dict(state)
```

2. Train using the repository's training loop:

```bash
python src/train.py
```

Notes
- This implementation focuses on matching the VGG-11 layer configuration and core design choices (3x3 convs, ReLU, pooling, FC classifier). Training hyperparameters, input preprocessing, or dataset-specific augmentations may differ from the exact setup used in the paper.

Reference
- Simonyan, K. & Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition. https://arxiv.org/pdf/1409.1556
