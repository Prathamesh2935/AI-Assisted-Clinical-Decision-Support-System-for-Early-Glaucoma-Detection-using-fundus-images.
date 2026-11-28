"""Safe model construction and checkpoint loading for the Glaucoma CAD API."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import timm
import torch
from torch import nn

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DISC_WEIGHTS_FILENAME = "robust_attention_unet_disc.pth"
CUP_WEIGHTS_FILENAME = "robust_attention_unet_cup.pth"
CLASSIFIER_WEIGHTS_FILENAME = "best_glaucoma_model.pth"

SEGMENTATION_ARCHITECTURE = "smp.Unet(resnet34, classes=1)"
CLASSIFIER_ARCHITECTURE = "timm.tf_efficientnetv2_s(classes=2)"


class ModelCheckpointError(RuntimeError):
    """Raised when a model checkpoint cannot be loaded safely or exactly."""


class GlaucomaClassifier(nn.Module):
    """EfficientNet-V2-S classifier matching the supplied checkpoint layout.

    The training checkpoint stores all parameters below a ``backbone`` prefix
    and its classifier as a sequential ``Dropout -> Linear`` head. Keeping that
    layout allows strict checkpoint validation and prevents silent head changes.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        backbone = timm.create_model(
            "tf_efficientnetv2_s",
            pretrained=False,
            num_classes=0,
        )
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features=backbone.num_features, out_features=num_classes),
        )
        self.backbone = backbone

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        return self.backbone(image_tensor)


@dataclass(slots=True)
class ModelBundle:
    """Loaded models and runtime metadata shared by an API worker."""

    disc_segmenter: nn.Module
    cup_segmenter: nn.Module
    classifier: GlaucomaClassifier
    device: torch.device
    weights_dir: Path
    model_versions: dict[str, str]


def resolve_device(
    preferred_device: str | torch.device | None = None,
) -> torch.device:
    """Resolve and validate the inference device.

    ``None`` or ``"auto"`` selects CUDA when available and otherwise falls back
    to CPU. An explicitly requested unavailable accelerator raises an error
    instead of silently running on different hardware.
    """

    if preferred_device is None or str(preferred_device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(preferred_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise RuntimeError(f"Unsupported inference device: {device}")

    return device


def _extract_state_dict(checkpoint: Any, source: Path) -> dict[str, torch.Tensor]:
    """Extract a tensor state dictionary from a safely loaded checkpoint."""

    if not isinstance(checkpoint, Mapping):
        raise ModelCheckpointError(
            f"Checkpoint {source.name} does not contain a state dictionary."
        )

    if checkpoint and all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in checkpoint.items()
    ):
        return dict(checkpoint)

    for wrapper_key in ("state_dict", "model_state_dict"):
        wrapped = checkpoint.get(wrapper_key)
        if isinstance(wrapped, Mapping):
            return _extract_state_dict(wrapped, source)

    raise ModelCheckpointError(
        f"Checkpoint {source.name} uses an unsupported state-dictionary layout."
    )


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """Load a checkpoint with arbitrary-code execution disabled."""

    if not path.is_file():
        raise ModelCheckpointError(f"Model checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )
    except Exception as exc:
        raise ModelCheckpointError(
            f"Unable to load model checkpoint: {path.name}"
        ) from exc

    return _extract_state_dict(checkpoint, path)


def _load_segmentation_model(
    checkpoint_path: Path,
    device: torch.device,
) -> nn.Module:
    """Construct and strictly load one ResNet34 U-Net segmenter."""

    try:
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        ).to(device)
    except Exception as exc:
        raise ModelCheckpointError("Unable to construct the ResNet34 U-Net") from exc

    try:
        state_dict = _load_checkpoint(checkpoint_path, device)
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        del model
        raise ModelCheckpointError(
            f"Checkpoint {checkpoint_path.name} is incompatible with the "
            "ResNet34 U-Net architecture"
        ) from exc

    return model.eval().requires_grad_(False)


def _load_classifier(
    checkpoint_path: Path,
    device: torch.device,
) -> GlaucomaClassifier:
    """Construct and strictly load the EfficientNet-V2-S classifier."""

    try:
        model = GlaucomaClassifier(num_classes=2).to(device)
    except Exception as exc:
        raise ModelCheckpointError(
            "Unable to construct the EfficientNet-V2-S classifier"
        ) from exc

    try:
        state_dict = _load_checkpoint(checkpoint_path, device)
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        del model
        raise ModelCheckpointError(
            f"Checkpoint {checkpoint_path.name} is incompatible with the "
            "EfficientNet-V2-S classifier architecture"
        ) from exc

    return model.eval().requires_grad_(False)


def load_models(
    device: str | torch.device | None = None,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
) -> ModelBundle:
    """Load all clinical models once and return a ready-for-inference bundle.

    Args:
        device: Preferred PyTorch device. ``None``/``"auto"`` chooses CUDA when
            available and CPU otherwise.
        weights_dir: Directory containing the three required checkpoint files.

    Returns:
        A :class:`ModelBundle` containing models in evaluation mode with
        gradients disabled.

    Raises:
        ModelCheckpointError: If a checkpoint is missing, unsafe, structurally
            invalid, or incompatible with the expected architecture.
    """

    resolved_device = resolve_device(device)
    resolved_weights_dir = Path(weights_dir).expanduser().resolve()

    if not resolved_weights_dir.is_dir():
        raise ModelCheckpointError(
            f"Weights directory does not exist: {resolved_weights_dir}"
        )

    disc_segmenter: nn.Module | None = None
    cup_segmenter: nn.Module | None = None
    classifier: GlaucomaClassifier | None = None

    try:
        disc_segmenter = _load_segmentation_model(
            resolved_weights_dir / DISC_WEIGHTS_FILENAME,
            resolved_device,
        )
        cup_segmenter = _load_segmentation_model(
            resolved_weights_dir / CUP_WEIGHTS_FILENAME,
            resolved_device,
        )
        classifier = _load_classifier(
            resolved_weights_dir / CLASSIFIER_WEIGHTS_FILENAME,
            resolved_device,
        )
    except Exception:
        for model in (disc_segmenter, cup_segmenter, classifier):
            if model is not None:
                del model
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()
        raise

    return ModelBundle(
        disc_segmenter=disc_segmenter,
        cup_segmenter=cup_segmenter,
        classifier=classifier,
        device=resolved_device,
        weights_dir=resolved_weights_dir,
        model_versions={
            "disc_segmentation": SEGMENTATION_ARCHITECTURE,
            "cup_segmentation": SEGMENTATION_ARCHITECTURE,
            "glaucoma_classifier": CLASSIFIER_ARCHITECTURE,
        },
    )


def dispose_models(models: ModelBundle) -> None:
    """Release loaded models and cached accelerator memory during shutdown."""

    for model in (models.disc_segmenter, models.cup_segmenter, models.classifier):
        model.to("cpu")
    gc.collect()

    if models.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
