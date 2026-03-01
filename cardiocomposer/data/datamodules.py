"""Data modules for anatomic volume loading and partitioning."""

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torchio as tio
from torchio.data import SubjectsLoader
from tqdm import tqdm

# =============================================================================
# Seed datamodule
# =============================================================================


class AnatomicSeedDataModule:
    """Seed data module that returns a constant seed volume repeated to batch size."""

    def __init__(
        self,
        seed_folder: str,
        seed_idx: int,
        batch_size: int,
        **kwargs,
    ):
        self.patients = os.listdir(seed_folder)
        self.seed_path = os.path.join(seed_folder, self.patients[seed_idx])
        self.seed = tio.LabelMap(self.seed_path).data.unsqueeze(0)
        # Repeating the seed according to batch size
        self.seed = self.seed[0:1].repeat(batch_size, 1, 1, 1, 1)

    def __iter__(self):
        """Yield a single batch containing the repeated seed volume."""
        return iter([{"label": {"data": self.seed}}])

    def __next__(self):
        """Return the next seed batch."""
        return {"label": {"data": next(iter(self))}}

    def train_dataloader(self):
        """Return self as the training loader (single seed batch)."""
        return self

    def val_dataloader(self):
        """Return self as the validation loader (single seed batch)."""
        return self


# =============================================================================
# Base datamodule
# =============================================================================


class AnatomicDataModule(torch.nn.Module):
    """Base data module for anatomic volume loading with TorchIO patch-based sampling."""

    def __init__(
        self,
        batch_size: int,
        data_dir: str,
        label_dir: str,
        image_dir: str,
        train_val_ratio: float,
        samples_per_volume: int,
        max_queue_length: int,
        patch_size: tuple,
        num_workers: int,
        resol: float,
        droplast: bool,
        preload: bool,
        preprocessing_transforms: Optional[List[Any]] = None,
        augmentation_transforms: Optional[List[Any]] = None,
        **kwargs,
    ):
        """Initialize the AnatomicDataModule.

        Transforms are provided as lists of instantiated TorchIO transforms
        (typically via Hydra config). If both lists are None/empty, no
        transforms are applied.
        """
        super().__init__()
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.label_dir = Path(os.path.join(self.data_dir, label_dir))
        self.image_dir = Path(os.path.join(self.data_dir, image_dir)) if image_dir else None
        self.patients = [f.stem.replace(".nii", "") for f in self.label_dir.glob("*.nii.gz")]

        self.train_val_ratio = train_val_ratio
        self.samples_per_volume = samples_per_volume
        self.max_queue_length = max_queue_length
        self.patch_size = patch_size
        self.num_workers = num_workers
        self.resol = resol
        self.droplast = droplast
        self.preprocessing_transforms = preprocessing_transforms or []
        self.augmentation_transforms = augmentation_transforms or []
        self.preload = preload
        self.prepare_data()
        self.setup()

    def prepare_data(self):
        """Create TorchIO subjects from label and image files."""
        label_training_paths = sorted(self.label_dir.glob("*.nii.gz"))
        if self.image_dir is not None:
            image_training_paths = sorted(self.image_dir.glob("*.nii.gz"))
        else:
            image_training_paths = [None] * len(label_training_paths)
        self.subjects = []
        for (
            label_path,
            image_path,
        ) in zip(
            label_training_paths,
            image_training_paths,
        ):
            # Extract patient name by removing .nii.gz extension from stem
            patient = label_path.stem.replace(".nii", "")
            # Creating a subject for each patient
            subject = tio.Subject(label=tio.LabelMap(str(label_path), name=patient))
            # Adding the image to the subject if it exists
            if image_path is not None:
                subject.add_image(tio.ScalarImage(str(image_path)), "image")
            # Adding the subject to the list of subjects
            self.subjects.append(subject)

        if self.preload:
            for subject in tqdm(self.subjects):
                subject.load()

    def _partition_subjects(self) -> Tuple[list, list]:
        """Split subjects into train/val using train_val_ratio."""
        split_idx = int(len(self.subjects) * self.train_val_ratio)
        return self.subjects[:split_idx], self.subjects[split_idx:]

    def setup(self):
        """Set up the datasets and data loaders."""
        train_subjects, val_subjects = self._partition_subjects()

        self.transform = tio.Compose(self.preprocessing_transforms + self.augmentation_transforms)

        # Create training dataset
        self.train_set = tio.SubjectsDataset(train_subjects, transform=self.transform)

        # Set up patch-based sampling for training
        self.sampler = tio.data.UniformSampler(patch_size=self.patch_size)
        self.patches_train_set = tio.Queue(
            subjects_dataset=self.train_set,
            max_length=self.max_queue_length,
            samples_per_volume=self.samples_per_volume,
            sampler=self.sampler,
            num_workers=0,
            shuffle_subjects=True,
            shuffle_patches=True,
        )

        # Create validation dataset
        self.val_set = tio.SubjectsDataset(val_subjects, transform=self.transform)

        # Set up patch-based sampling for validation
        self.patches_validation_set = tio.Queue(
            subjects_dataset=self.val_set,
            max_length=self.max_queue_length,
            samples_per_volume=self.samples_per_volume,
            sampler=self.sampler,
            num_workers=self.num_workers,
            shuffle_subjects=False,
            shuffle_patches=False,
        )

        self.patches_seed_validation_set = tio.Queue(
            subjects_dataset=self.val_set,
            max_length=self.max_queue_length,
            samples_per_volume=self.batch_size,
            sampler=self.sampler,
            num_workers=self.num_workers,
            shuffle_subjects=True,
            shuffle_patches=False,
        )

    def train_dataloader(self):
        """Return the training data loader."""
        return SubjectsLoader(
            self.patches_train_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=self.droplast,
        )

    def val_dataloader(self):
        """Return the validation data loader."""
        return SubjectsLoader(
            self.patches_validation_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=self.droplast,
        )

    def seed_val_dataloader(self):
        """Return a data loader sampling from validation seed subjects."""
        return SubjectsLoader(
            self.patches_seed_validation_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=self.droplast,
        )

    def seed_dataloader(self, seed_idx: int = 0):
        """Return a data loader repeating a single validation subject as the seed."""
        seed_init = self.val_set[int(seed_idx)]
        seed_set = tio.SubjectsDataset([seed_init] * self.batch_size, transform=self.transform)
        return SubjectsLoader(
            seed_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=self.droplast,
        )
