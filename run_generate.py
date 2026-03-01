"""Generate synthetic cardiac volumes using a trained diffusion model.

Config: configs/generate.yaml
"""

import os

os.environ["HYDRA_FULL_ERROR"] = "1"
import warnings

import hydra
import torch

from cardiocomposer.engines import GenerationEngine

warnings.filterwarnings("ignore")


@hydra.main(version_base=None, config_path="configs", config_name="generate")
def main(cfg):
    torch.manual_seed(cfg.seed)

    model = GenerationEngine(cfg).cuda(cfg.lightning.devices[0]).eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        results = model.generate()



if __name__ == "__main__":
    main()
