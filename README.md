<div align="center">

# Unified 3D MRI Representations via Sequence-Invariant Contrastive Learning

[![Paper](https://img.shields.io/badge/Paper-SASHIMI_2025-red)](https://doi.org/10.1007/978-3-032-05573-6_7)
[![arXiv](https://img.shields.io/badge/arXiv-2501.12057-b31b1b)](https://arxiv.org/abs/2501.12057v2)
[![Demo](https://img.shields.io/badge/Demo-Notebook-blue)](src/data_demo.ipynb)
[![Weights](https://img.shields.io/badge/🤗_Weights-HuggingFace-yellow)](https://huggingface.co/collections/liamchalcroft/sashimi-2025)

</div>

## Links

| Resource | Link |
|----------|------|
| 📄 Paper | [SASHIMI 2025 (MICCAI 2025 workshop), LNCS](https://doi.org/10.1007/978-3-032-05573-6_7) |
| 📄 Preprint | [arXiv:2501.12057](https://arxiv.org/abs/2501.12057v2) |
| 🎮 Demo | [Data Augmentation Demo](src/data_demo.ipynb) |
| 🤗 Models | [Download weights](https://huggingface.co/collections/liamchalcroft/sashimi-2025) |

---

This repository contains the official implementation of **[Unified 3D MRI Representations via Sequence-Invariant Contrastive Learning](https://doi.org/10.1007/978-3-032-05573-6_7)**, published at the 10th International Workshop on Simulation and Synthesis in Medical Imaging (SASHIMI 2025), held in conjunction with MICCAI 2025. Our method learns robust, sequence-agnostic representations from multi-site, multi-sequence MRI data using self-supervised learning, enabling improved performance on downstream tasks like segmentation and denoising.

## Installation

The repository does not include a requirements file. The steps below list the packages imported by the code in `src/`, without pinned versions.

```bash
git clone https://github.com/liamchalcroft/contrast-squared.git
cd contrast-squared
python -m venv .venv
source .venv/bin/activate

# Install PyTorch first, choosing the build that matches your CUDA version:
# https://pytorch.org/get-started/locally/
pip install torch torchvision

pip install monai nibabel numpy pandas tqdm wandb matplotlib seaborn scikit-learn pillow cornucopia
pip install git+https://github.com/balbasty/nitorch
```

Some notes on these dependencies:

- [`nitorch`](https://github.com/balbasty/nitorch) is not published on PyPI, so it is installed from GitHub. It and [`cornucopia`](https://github.com/balbasty/cornucopia) are used by the Bloch-equation sequence simulation in `src/bloch.py`.
- `nibabel` is not imported directly. MONAI uses it to read the NIfTI (`.nii`, `.nii.gz`) files that the scripts load.
- The pre-training and downstream training scripts log to Weights & Biases, so run `wandb login` before training.

The scripts in `src/` read data from absolute paths written into each file (for example `/home/lchalcroft/MPM_DATA/...` in `src/preprocess_3d.py`). Edit these paths to point at your own data before running them. The shell scripts in `scripts/` call `python ../src/...`, so run them from inside the `scripts/` directory.

## Quick Start

Explore our data augmentation pipeline in the [Data Demo Notebook](src/data_demo.ipynb), which visualizes:
- Standard geometric/intensity augmentations
- Sequence simulation via Bloch equations
- Paired multi-contrast views

<div align="center">
<img src="assets/cvpr-simclr-bloch.png" width="800px"/>
</div>

## Cite this Work

```bibtex
@inproceedings{chalcroft2025unified,
  title={Unified 3D MRI Representations via Sequence-Invariant Contrastive Learning},
  author={Chalcroft, Liam and Crinion, Jenny and Price, Cathy J. and Ashburner, John},
  booktitle={Simulation and Synthesis in Medical Imaging (SASHIMI 2025)},
  series={Lecture Notes in Computer Science},
  publisher={Springer Nature Switzerland},
  pages={63--74},
  year={2025},
  doi={10.1007/978-3-032-05573-6_7}
}
```

DOI: [10.1007/978-3-032-05573-6_7](https://doi.org/10.1007/978-3-032-05573-6_7). The preprint is available as [arXiv:2501.12057](https://arxiv.org/abs/2501.12057v2).

## License

This code is released under the MIT License. See [LICENSE](LICENSE).
