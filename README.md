# <p align="center">CardioComposer: Leveraging Differentiable Geometry for Compositional Control of Anatomical Diffusion Models <br><br> ICLR 2026</p>

<div align="center">

  [![arXiv](https://img.shields.io/badge/arXiv-2509.08015-b31b1b.svg)](https://arxiv.org/abs/2509.08015)
  [![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202026-8c1b13.svg)](https://openreview.net/forum?id=JyboUMeEUi)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
  [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Models-blue)](https://huggingface.co/kkadry/CardioComposer)
  [![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json&style=flat-square)](https://pixi.sh)

</div>
<br>
<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

## Highlights

1. Differentiable and GPU-accelerated measurement of voxel-wise geometric moments (mass, centroid, covariance).
2. Explicit and implicit ellipsoid transforms for conditioning voxel-based diffusion models.
3. Compositional and independent energy-based guidance for imposing geometric constraints on anatomical diffusion models.


<p align="center">
  <img src="assets/method.png" width="100%">
</p>


## Setup

Install [pixi](https://pixi.sh):

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Install dependencies and extract data:

```bash
pixi install
pixi run setup-data
pixi run setup-checkpoints
```

All commands below should be run inside `pixi shell` or prefixed with `pixi run`.

## Pretrained Checkpoints

We provide four pretrained checkpoints. The **unconditional** model generates without anatomical conditioning. The **explicit** and **implicit** models are two alternative conditioning baselines: explicit conditioning broadcasts ellipsoid parameters directly onto the voxel grid, while implicit conditioning renders soft Mahalanobis distance masks as input channels.

| Description | Checkpoint path |
|:------------|:----------------|
| Autoencoder (VAE) | [`checkpoints/pretrained/autoencoder.pth`](checkpoints/pretrained/autoencoder.pth) |
| Diffusion — unconditional | [`checkpoints/pretrained/diffusion_uncond.pth`](checkpoints/pretrained/diffusion_uncond.pth) |
| Diffusion — explicit conditioning | [`checkpoints/pretrained/diffusion_explicit.pth`](checkpoints/pretrained/diffusion_explicit.pth) |
| Diffusion — implicit conditioning | [`checkpoints/pretrained/diffusion_implicit.pth`](checkpoints/pretrained/diffusion_implicit.pth) |

## Quick Start

```python
import torch
from cardiocomposer.anatomy.embedders.anatomic_embedder import AnatomicEmbedder
from cardiocomposer.anatomy.parser import GlobalParser
from cardiocomposer.anatomy.measurement.geo_measurements import GeometricMomentMeasurement

TISSUE_KEYS = ["background", "Aorta", "PA", "PV", "IVC", "SVC", "LA", "RA", "LV", "RV", "Myo"]

# each combo selects one chamber → four independent ellipsoids
embedder = AnatomicEmbedder(
    parser=GlobalParser(union_combos=[[6], [7], [8], [9]], grid_res=[128, 128, 128]),
    measurements={"geo": GeometricMomentMeasurement()},
    structure_name="chamber",
)
embedder.set_tissue_names(TISSUE_KEYS)

voxel = torch.randn(1, 11, 128, 128, 128)           # (B, C, H, W, D)

out = embedder(voxel)                               # AnatomicMeasurements

out["chamber"]["mass"]["LV"]                        # (1, 1)       – volume fraction
out["chamber"]["center"]["LV"]                      # (1, 1, 3)    – centroid
out["chamber"]["covariance"]["LV"]                  # (1, 1, 3, 3) – covariance matrix

# fully differentiable – gradients flow back to the input voxel
voxel.requires_grad_(True)
out = embedder(voxel)
out["chamber"]["mass"]["LV"].sum().backward()
voxel.grad.shape                                    # (1, 11, 128, 128, 128)
```


## Training

### Autoencoder

```bash
python run_vae.py experiment=autoencoder/train_autoencoder
```

### Diffusion

```bash
python run_diffusion.py experiment=diffusion/train_diffusion_unconditional
python run_diffusion.py experiment=diffusion/train_diffusion_explicit
python run_diffusion.py experiment=diffusion/train_diffusion_implicit
```

## Inference
### Unconditional sampling

```bash
python run_generate.py experiment=generate/gen_unconditional
```

### Conditional sampling

```bash
python run_generate.py experiment=generate/gen_explicit
python run_generate.py experiment=generate/gen_implicit
```

### Energy-based guided sampling

```bash
# Control myocardium geometry (default)
python run_generate.py experiment=generate/gen_guided

# Control both ventricles jointly
python run_generate.py experiment=generate/gen_guided \
  emb_models.chamber.parser.union_combos=[[8,9,10]]

# Control all chambers separately
python run_generate.py experiment=generate/gen_guided \
  emb_models.chamber.parser.union_combos=[[6],[7],[8],[9]]

# Control myocardium centroid independently 
python run_generate.py experiment=generate/gen_guided \
  loss.chamber_loss.measurement_weights.geo.mass=0 \
  loss.chamber_loss.measurement_weights.geo.covariance=0
```

## Notebooks

See `notebooks/` for interactive walkthroughs:

- `embedder_tutorial.ipynb` — anatomical embedder module walkthrough
- `encoder_tutorial.ipynb` — anatomical encoder module walkthrough
- `visualize_results.ipynb` — loading and visualizing generation results

## Repository Structure

```
cardiocomposer/
├── anatomy/              # Anatomical embedders, measurements, parsers, conditioning transforms
├── guidance/             # Energy-based guidance and anatomic loss
├── models/               # VAE and diffusion model
├── modules/              # U-Net backbone and attention
├── data/                 # Data loading
└── utils/                # Sampling, evaluation, visualization

configs/                  # Hydra experiment configs
notebooks/                # Interactive tutorials
run_vae.py                # Train autoencoder
run_diffusion.py          # Train diffusion model
run_generate.py           # Generate samples
```

## Citation

```bibtex
@article{kadry2025cardiocomposer,
  title={CardioComposer: Leveraging Differentiable Geometry for Compositional Control of Anatomical Diffusion Models},
  author={Kadry, Karim and Goraya, Shoaib and Manicka, Ajay and Abdelwahed, Abdalla and Chutisilp, Naravich and Nezami, Farhad and Edelman, Elazer},
  journal={arXiv preprint arXiv:2509.08015},
  year={2025}
}
```
