"""Training and generation engines (Lightning modules).

Engine classes orchestrate training/inference workflows by composing model components
(VAE, diffusion, conditioner) into Lightning modules. They are not models themselves.

Classes:
    KLDivergenceLoss — KL divergence helper for VAE training.
    DiffusionEngine — Train a conditional/unconditional diffusion model with EDM loss.
    AutoencoderEngine — Train a VAE with DiceCE + KL losses.
    GenerationEngine — Sample from a trained diffusion model, re-encode measurements, save.
"""

import os
import time

import lightning as L
import monai
import numpy as np
import torch
from hydra.utils import instantiate
from jaxtyping import Float
from omegaconf import DictConfig
from torch import Tensor

from cardiocomposer.anatomy.anatomic_encoder import prepare_encoder
from cardiocomposer.anatomy_pipeline import AnatomyPipeline
from cardiocomposer.models.autoencoder import prepare_VAE
from cardiocomposer.models.diffusion_model import prepare_diffusion
from cardiocomposer.utils.checkpoint_utils import (
    AutoencoderCheckpointData,
    DiffusionCheckpointData,
)
from cardiocomposer.utils.encoder_utils import prob2bool
from cardiocomposer.utils.results_utils import AnatomicSamplingResults, EvalResults
from cardiocomposer.utils.sample_utils import make_sample_density

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


class KLDivergenceLoss(torch.nn.Module):
    """KL divergence between latent Gaussian and standard normal."""

    def forward(
        self,
        z_mu: Float[Tensor, "batch latent_ch lat_h lat_w lat_d"],
        z_sigma: Float[Tensor, "batch latent_ch lat_h lat_w lat_d"],
    ) -> Float[Tensor, ""]:
        kl_per_sample = 0.5 * torch.sum(
            z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1,
            dim=[1, 2, 3, 4],
        )
        return kl_per_sample.mean()


def slice_volume_mid(
    vol: Float[Tensor, "batch classes height width depth"],
) -> Float[Tensor, "height width"]:
    """Extract argmax class indices at the middle depth slice."""
    mid = vol.shape[-1] // 2
    return vol[0, :, :, mid].argmax(0).cpu().float()


def apply_colormap(arr: np.ndarray, num_classes: int):
    """Normalize by class count and apply viridis colormap, returning a PIL Image."""
    import matplotlib.pyplot as plt
    from PIL import Image

    normalized = arr / (num_classes - 1)
    colored = plt.cm.viridis(normalized)
    return Image.fromarray((colored[:, :, :3] * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# Training engines
# ---------------------------------------------------------------------------


class AutoencoderEngine(L.LightningModule):
    """Train a VAE with DiceCE reconstruction and KL divergence losses."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.training_config = cfg.training
        self.checkpoint = cfg.autoencoder_checkpoint

        self.VAE = prepare_VAE(cfg.autoencoder, cfg.autoencoder_checkpoint)

        datamod = instantiate(cfg.data)
        self.training_loader = datamod.train_dataloader()
        self.val_loader = datamod.val_dataloader()

        self.recons_fn = monai.losses.DiceCELoss(
            include_background=True,
            softmax=True,
            smooth_dr=0.0001,
            smooth_nr=0.0001,
        )
        self.kl_loss_fn = KLDivergenceLoss()
        self.kl_weight = cfg.training.kl_weight

    def forward(self, x):
        return self.VAE(x)

    def training_step(self, batch, batch_idx):
        img = batch["label"]["data"].float()
        img_recon, z_mu, z_sigma = self.VAE(img)
        recons_loss = self.recons_fn(img_recon, img)
        kl_loss = self.kl_loss_fn(z_mu, z_sigma)

        loss = recons_loss + self.kl_weight * kl_loss
        self.log_dict(
            {
                "train_recons_loss": recons_loss,
                "train_kl_loss": kl_loss * self.kl_weight,
                "train_loss": loss,
                "latent_std": z_sigma.mean(),
                "latent_mu": z_mu.mean(),
            }
        )
        return loss

    def validation_step(self, batch, batch_idx):
        img = batch["label"]["data"].float()
        img_recon, z_mu, z_sigma = self.VAE(img)
        recons_loss = self.recons_fn(img_recon, img)
        kl_loss = self.kl_loss_fn(z_mu, z_sigma)
        loss = recons_loss + self.kl_weight * kl_loss
        gdice_score = monai.metrics.compute_generalized_dice(torch.softmax(img_recon, dim=1), img)
        self.log_dict(
            {
                "val_loss": loss.mean().item(),
                "val_kl_loss": kl_loss.mean().item() * self.kl_weight,
                "val_gdice_score": gdice_score.mean().item(),
            }
        )
        return loss

    def on_validation_epoch_end(self):
        import wandb

        dataloader = self.trainer.val_dataloaders
        batch = next(iter(dataloader))
        img = batch["label"]["data"].float().to(self.device)
        img_recon, _, _ = self.VAE(img)

        img_slice = slice_volume_mid(img)
        img_recon_slice = slice_volume_mid(img_recon)
        img_compare = torch.cat([img_slice, img_recon_slice], dim=1)

        num_classes = batch["label"]["data"].shape[1]
        image_compare = apply_colormap(img_compare.numpy(), num_classes)
        self.logger.experiment.log(
            {"val_reconstructions": wandb.Image(image_compare, caption="Original | Reconstructed")}
        )

        # Save VAE checkpoint
        save_path = self.checkpoint.save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        print(f"Saving checkpoint to {save_path}")
        AutoencoderCheckpointData(state_dict=self.VAE.state_dict(), cfg_autoencoder=self.cfg).save(
            save_path
        )

    def configure_optimizers(self):
        params = self.VAE.parameters()
        optimizer = torch.optim.Adam(params, lr=self.training_config.lr)
        return optimizer


class DiffusionEngine(L.LightningModule):
    """Train a conditional or unconditional diffusion model with EDM loss.

    Standalone LightningModule that only requires VAE (frozen), diffusion model,
    conditioner, and data — no guidance, evaluator, plotter, or pipeline.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.training_config = cfg.training
        self.checkpoint = cfg.diffusion_checkpoint

        self.VAE = prepare_VAE(cfg.autoencoder, cfg.autoencoder_checkpoint)
        self.diffusion = prepare_diffusion(cfg.diffusion, diffusion_state_dict=None)
        self.AnatomyConditioner = prepare_encoder(cfg.conditioner, "Conditioner")

        self.datamod = instantiate(cfg.data)
        self.training_loader = self.datamod.train_dataloader()
        self.val_loader = self.datamod.val_dataloader()

        self.sample_density = make_sample_density(cfg.diffusion.sampling_params)

    def shared_step(self, batch):
        x = batch["label"]["data"].float()
        with torch.no_grad():
            e = self.VAE.get_ldm_inputs(x)
        cond = self.AnatomyConditioner({"x": x})
        noise = torch.randn_like(e)
        sigma = self.sample_density([x.shape[0]], device=x.device)
        loss_batch = self.diffusion.loss(e, noise, sigma, cond=cond)
        return loss_batch.mean()

    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        os.makedirs(os.path.dirname(self.checkpoint.save_path), exist_ok=True)
        print(f"\nSaving diffusion checkpoint to {self.checkpoint.save_path}")
        DiffusionCheckpointData(
            cfg_diffusion=self.cfg,
            state_dict=self.diffusion.state_dict(),
            cond_state_dict=self.AnatomyConditioner.state_dict(),
            train_subjects=None,
            val_subjects=None,
        ).save(self.checkpoint.save_path)

    def configure_optimizers(self):
        params = list(self.diffusion.parameters()) + list(self.AnatomyConditioner.parameters())
        return torch.optim.Adam(params, lr=self.training_config.lr)


# ---------------------------------------------------------------------------
# Generation engine
# ---------------------------------------------------------------------------


class GenerationEngine(L.LightningModule):
    """Sample from a trained diffusion model, re-encode measurements, and save.

    Builds an AnatomyPipeline internally and runs the full generation loop:
    generate -> binarize -> re-encode through logger/conditioner -> wrap in EvalResults.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.seed = cfg.seed
        self.sampling_cfg = cfg.sampling

        # Load checkpoint (diffusion weights + conditioner weights)
        self.diffusion_ckpt = DiffusionCheckpointData.from_config(cfg.diffusion_checkpoint)
        if cfg.diffusion_checkpoint.load_path:
            print(f"\nLoading diffusion checkpoint from {cfg.diffusion_checkpoint.load_path}")

        # Build core components
        self.VAE = prepare_VAE(cfg.autoencoder, cfg.autoencoder_checkpoint)
        diffusion_cfg = (
            self.diffusion_ckpt.cfg_diffusion.diffusion
            if self.diffusion_ckpt.cfg_diffusion
            else cfg.diffusion
        )
        self.diffusion = prepare_diffusion(diffusion_cfg, self.diffusion_ckpt.state_dict)
        self.AnatomyConditioner = prepare_encoder(
            cfg.conditioner,
            "Conditioner",
            state_dict=self.diffusion_ckpt.cond_state_dict,
        )
        self.mask_encoder = prepare_encoder(cfg.mask, "Masker")

        # Build guidance with explicit components
        guided_diffusion = instantiate(
            cfg.guidance,
            diffusion=self.diffusion,
            VAE=self.VAE,
            conditioner=self.AnatomyConditioner,
        )

        # Build pipeline
        self.pipeline = AnatomyPipeline(
            VAE=self.VAE,
            guided_diffusion=guided_diffusion,
            mask_encoder=self.mask_encoder,
            conditioner=self.AnatomyConditioner,
            noise_dim=self.sampling_cfg.noise_dim,
            k_steps=self.sampling_cfg.k_steps,
            sigma_min=self.sampling_cfg.sigma_min,
            sigma_max=self.sampling_cfg.sigma_max,
            rho=self.sampling_cfg.rho,
            partial_t=self.sampling_cfg.partial_t,
            decode_bsz=self.sampling_cfg.decode_bsz,
        )

        self.AnatomyLogger = prepare_encoder(cfg.logger, "Logger")

        # Output config
        self.save_path = cfg.output.get("save_path", None)

        # Data
        self.datamod = instantiate(cfg.data)
        self.training_loader = self.datamod.train_dataloader()
        self.val_loader = self.datamod.val_dataloader()

    def get_loader(self):
        loader_name = self.sampling_cfg.get("loader", "val")
        if loader_name == "train":
            return self.training_loader
        elif loader_name == "val":
            return self.val_loader
        elif loader_name == "seed":
            return self.datamod.seed_dataloader(self.seed)
        elif loader_name == "seed_val":
            return self.datamod.seed_val_dataloader()
        raise ValueError(f"Unknown loader: {loader_name}")

    def generate(self):
        """Run sampling loop with measurement re-encoding, then save as EvalResults."""
        loader = self.get_loader()
        n_samples = self.sampling_cfg.n_samples
        sampling_results_list = []
        t0 = time.time()

        for i in range(n_samples):
            print(f"Sample {i + 1}/{n_samples}")
            sample_batch = next(iter(loader))
            seed = sample_batch["label"]["data"].to(self.device)

            # Generate
            sample_result = self.pipeline.sample(seed=seed)
            x_hat_bin = prob2bool(sample_result["x_hat"])

            # Re-encode through logger + conditioner
            batch_td, cond_td = self._log_measurements(x_hat_bin, seed)
            sampling_results_list.append(
                AnatomicSamplingResults(
                    batch_td,
                    cond_td,
                    x_hat_bin,
                    subjects=sample_batch["label"]["stem"],
                )
            )

        # Accumulate across batches
        sampling_results = torch.cat(sampling_results_list, dim=1)
        sampling_time = (time.time() - t0) / n_samples

        # Separate x_hats from results (large tensors, capped at 32 volumes)
        x_hats = self._extract_x_hats(sampling_results)

        # Build results
        results = EvalResults(
            anatomic_results=sampling_results,
            x_hats=x_hats,
            cfg_eval=self.cfg,
            cfg_diffusion=self.diffusion_ckpt.cfg_diffusion,
            sampling_time=sampling_time,
        )

        # Save
        if self.save_path:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            results.save(self.save_path)
            print(f"Results saved to {self.save_path}")

        print(f"Generation complete: {x_hats.shape[1]} volumes, {sampling_time:.1f}s/batch")
        return results

    def _log_measurements(self, x_hat_bin: torch.Tensor, seed: torch.Tensor):
        """Re-encode generated volumes through logger and conditioner."""
        volumes = {"x": x_hat_bin, "seed": seed}
        batch_td = self.AnatomyLogger.log_eval_measurements_td(volumes=volumes)
        cond_td = self.pipeline.AnatomyConditioner.log_cond_measurements_td(volumes=volumes)
        return batch_td, cond_td

    @staticmethod
    def _extract_x_hats(
        sampling_results: AnatomicSamplingResults,
        max_volumes: int = 32,
    ) -> torch.Tensor:
        """Pop x_hats from sampling_results and crop to at most max_volumes."""
        x_hats = sampling_results.get("x_hats")
        del sampling_results["x_hats"]
        n = x_hats.shape[1]
        if n > max_volumes:
            x_hats = x_hats[:, :max_volumes]
            print(f"Cropped x_hats from {n} to {max_volumes} volumes")
        return x_hats

    def forward(self, batch):
        """Lightning predict entry point. Delegates to generate()."""
        return self.generate()

    def predict_step(self, batch, batch_idx):
        """Required by trainer.predict()."""
        return self.generate()
