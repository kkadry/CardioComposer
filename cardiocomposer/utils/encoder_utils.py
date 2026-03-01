"""Shared encoder utilities: parameter counting, probability conversion, batchification."""

from functools import wraps
from itertools import product

import torch
from jaxtyping import Float, Int
from torch import Tensor


def count_params(model: torch.nn.Module, verbose: bool = False) -> int:
    """Count total parameters in a model."""
    total_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"{model.__class__.__name__} has {total_params * 1.0e-6:.2f} M params.")
    return total_params


def prob2bool(
    img: Float[Tensor, "batch tissues height width depth"],
    threshold: float = 0.5,
) -> Int[Tensor, "batch tissues height width depth"]:
    """Convert probability map to binary labelmap via argmax or thresholding."""
    if img.shape[1] == 1:
        img_bool = img > threshold
    else:
        img_argmax = torch.argmax(img, 1)
        img_bool = torch.nn.functional.one_hot(img_argmax, num_classes=img.shape[1]).permute(
            0, 4, 1, 2, 3
        )
    return img_bool


def batchify(func):
    """Decorator to batchify a function over specified channels in given dimensions."""

    @wraps(func)
    def wrapper(self, inputs, *args, channels_dict=None, **kwargs):
        if channels_dict is None:
            raise ValueError(
                "`channels_dict` must be provided as a dictionary mapping dimensions to channels."
            )

        dims = sorted(channels_dict.keys())
        channels_per_dim = []

        for dim in dims:
            channels = channels_dict[dim]

            if channels in (-1, None):
                channels = list(range(inputs.size(dim)))
            elif isinstance(channels, (list, tuple)):
                channels = list(channels)

            channels_per_dim.append(channels)

        channel_combinations = list(product(*channels_per_dim))
        outputs = []
        for combo in channel_combinations:
            index = [slice(None)] * inputs.dim()
            for dim, c in zip(dims, combo):
                index[dim] = c
            input_slice = inputs[tuple(index)]
            output_slice = func(self, input_slice, *args, **kwargs)
            outputs.append(output_slice)

        stacked_output = torch.stack(outputs, dim=0)

        if len(dims) > 1:
            new_dims_sizes = [len(channels) for channels in channels_per_dim]
            stacked_output = stacked_output.view(*new_dims_sizes, *stacked_output.shape[1:])

        stacked_output = stacked_output.to(inputs.device)
        return stacked_output

    return wrapper


def append_dims(x: Tensor, target_dims: int) -> Tensor:
    """Append singleton dimensions to *x* until it has *target_dims* dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
    return x[(...,) + (None,) * dims_to_append]
