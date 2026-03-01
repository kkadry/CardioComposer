import os

os.environ["HYDRA_FULL_ERROR"] = "1"
import sys
import warnings

import hydra
import lightning as L
import matplotlib
import torch
from lightning.pytorch.loggers import WandbLogger

from cardiocomposer.engines import DiffusionEngine

warnings.filterwarnings("ignore")
if "pydevd" not in sys.modules:
    matplotlib.use("Agg")


@hydra.main(version_base=None, config_path="configs", config_name="train_diffusion")
def main(cfg):
    torch.manual_seed(cfg.seed)
    model = DiffusionEngine(cfg)
    wandb_logger = WandbLogger(**cfg.wandb, reinit=False)
    trainer = L.Trainer(**cfg.lightning, logger=wandb_logger)
    trainer.fit(
        model=model,
        train_dataloaders=model.training_loader,
        val_dataloaders=model.val_loader,
    )


if __name__ == "__main__":
    main()
