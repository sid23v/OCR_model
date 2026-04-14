from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class InputLayerConfig:
    input_size: Tuple[int, int]
    mean: Sequence[float] = (0.485, 0.456, 0.406)
    std: Sequence[float] = (0.229, 0.224, 0.225)
    in_channels: int = 3
    stem_channels: int = 32
    out_channels: int = 64
    apply_circular_mask: bool = False
    circular_mask_margin: float = 0.98


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaseInputLayer(nn.Module):
    def __init__(self, config: InputLayerConfig) -> None:
        super().__init__()
        self.config = config

        mean = torch.tensor(config.mean, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(config.std, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        self.stem = nn.Sequential(
            ConvBNAct(config.in_channels, config.stem_channels, kernel_size=3, stride=2),
            ConvBNAct(config.stem_channels, config.stem_channels, kernel_size=3, stride=1),
            ConvBNAct(config.stem_channels, config.out_channels, kernel_size=3, stride=2),
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected input shape [B, C, H, W], got {tuple(x.shape)}")

        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} channels, got {x.shape[1]}"
            )

        x = x.float()
        if x.max() > 1.0:
            x = x / 255.0

        x = F.interpolate(
            x,
            size=self.config.input_size,
            mode="bilinear",
            align_corners=False,
        )
        return (x - self.mean) / self.std

    def _build_circular_mask(self, batch_size: int, device: torch.device) -> torch.Tensor:
        height, width = self.config.input_size
        ys = torch.linspace(-1.0, 1.0, steps=height, device=device)
        xs = torch.linspace(-1.0, 1.0, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        radius = torch.sqrt(grid_x.square() + grid_y.square())
        mask = (radius <= self.config.circular_mask_margin).float()
        return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, height, width)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalize(x)

        if self.config.apply_circular_mask:
            mask = self._build_circular_mask(batch_size=x.shape[0], device=x.device)
            x = x * mask

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x)
        return self.stem(x)


class DetectorInputLayer(BaseInputLayer):
    """
    Input layer for the full-frame OBB detector.

    Responsibilities:
    - convert uint8 images to float
    - resize frames to a fixed training/inference size
    - optionally suppress the invalid outer lens region
    - normalize with ImageNet-style mean/std
    - produce early feature maps through a compact convolutional stem
    """

    def __init__(self) -> None:
        super().__init__(
            InputLayerConfig(
                input_size=(1024, 1024),
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                in_channels=3,
                stem_channels=32,
                out_channels=64,
                apply_circular_mask=True,
                circular_mask_margin=0.98,
            )
        )


class RecognizerInputLayer(BaseInputLayer):
    """
    Input layer for the rectified marker crop classifier.

    Responsibilities:
    - accept a perspective-corrected crop from the detector
    - resize to a canonical recognition resolution
    - normalize and produce low-level feature maps
    """

    def __init__(self) -> None:
        super().__init__(
            InputLayerConfig(
                input_size=(224, 224),
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                in_channels=3,
                stem_channels=24,
                out_channels=48,
                apply_circular_mask=False,
            )
        )


if __name__ == "__main__":
    detector_input = DetectorInputLayer()
    recognizer_input = RecognizerInputLayer()

    full_frame = torch.randint(0, 256, (2, 3, 720, 1280), dtype=torch.uint8)
    marker_crop = torch.randint(0, 256, (2, 3, 300, 300), dtype=torch.uint8)

    detector_features = detector_input(full_frame)
    recognizer_features = recognizer_input(marker_crop)

    print("Detector feature shape:", detector_features.shape)
    print("Recognizer feature shape:", recognizer_features.shape)
