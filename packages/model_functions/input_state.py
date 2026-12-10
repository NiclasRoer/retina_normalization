"""Model-size input stages applied to raw ``[0, 1]`` images."""

from __future__ import annotations

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetNormalize(nn.Module):
    """Standardize images with the ImageNet channel statistics."""

    def __init__(
        self,
        mean: tuple[float, ...] = IMAGENET_MEAN,
        std: tuple[float, ...] = IMAGENET_STD,
    ) -> None:
        """Store the channel statistics as non-trainable buffers."""
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``(x - mean) / std`` for a ``[N, C, H, W]`` batch."""
        return (x - self.mean) / self.std


class InputStateModel(nn.Module):
    """Backbone preceded by an input stage, so inputs stay raw ``[0, 1]`` images."""

    def __init__(self, input_state: nn.Module, backbone: nn.Module) -> None:
        """Combine an input stage with a (dataset-adapted) backbone."""
        super().__init__()
        self.input_state = input_state
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the input stage, then the backbone."""
        return self.backbone(self.input_state(x))
