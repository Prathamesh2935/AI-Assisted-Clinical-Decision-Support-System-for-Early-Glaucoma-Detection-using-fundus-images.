"""LayerCAM explainability for the EfficientNet glaucoma classifier."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torch import Tensor, nn

CLASSIFIER_ROI_SIZE = 384


class LayerCAMGenerationError(RuntimeError):
    """Raised when a valid LayerCAM explanation cannot be generated."""


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise LayerCAMGenerationError("Classifier has no parameters.") from exc


def _validate_inputs(
    model: nn.Module, input_tensor: Tensor, roi_image: np.ndarray
) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a PyTorch module.")
    if not isinstance(input_tensor, Tensor) or input_tensor.ndim != 4:
        raise ValueError(
            "input_tensor must have shape [batch, channels, height, width]."
        )
    if input_tensor.shape[0] != 1 or input_tensor.shape[1] != 3:
        raise ValueError("input_tensor must have shape [1, 3, 384, 384].")
    if tuple(input_tensor.shape[-2:]) != (
        CLASSIFIER_ROI_SIZE,
        CLASSIFIER_ROI_SIZE,
    ):
        raise ValueError("Classifier input must be resized to 384x384.")

    if not isinstance(roi_image, np.ndarray) or roi_image.size == 0:
        raise ValueError("roi_image must be a non-empty OpenCV image.")
    if roi_image.dtype != np.uint8:
        raise ValueError("roi_image must use the uint8 pixel format.")
    if roi_image.ndim != 3 or roi_image.shape[2] != 3:
        raise ValueError("roi_image must be a three-channel BGR image.")


def _normalize_cam(grayscale_cam: np.ndarray) -> np.ndarray:
    cam = np.asarray(grayscale_cam, dtype=np.float32)
    if cam.ndim != 2 or cam.size == 0 or not np.isfinite(cam).all():
        raise LayerCAMGenerationError("LayerCAM returned an invalid activation map.")

    minimum = float(cam.min())
    maximum = float(cam.max())
    if maximum <= minimum:
        return np.zeros_like(cam, dtype=np.float32)
    return np.clip((cam - minimum) / (maximum - minimum), 0.0, 1.0)


def _encode_rgb_png(rgb_image: np.ndarray) -> str:
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", bgr_image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not success:
        raise LayerCAMGenerationError("Unable to encode the LayerCAM heatmap.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def generate_layercam(
    model: nn.Module,
    input_tensor: Tensor,
    roi_image: np.ndarray,
) -> str:
    """Generate a LayerCAM overlay for the predicted classifier class.

    The target layer is EfficientNet-V2-S's final convolutional projection,
    ``model.backbone.conv_head``. The optic-disc ROI is resized to 384x384,
    converted to RGB float values in [0, 1], blended with the activation map,
    and returned as a PNG data URL.

    Args:
        model: Loaded :class:`app.model_loader.GlaucomaClassifier` instance.
        input_tensor: Normalized classifier tensor shaped ``[1, 3, 384, 384]``.
        roi_image: Cropped optic-disc image as an OpenCV BGR uint8 array.

    Returns:
        Base64-encoded PNG data URL for API and PDF transport.

    Raises:
        LayerCAMGenerationError: If target discovery, inference, or image
            generation fails.
    """

    _validate_inputs(model, input_tensor, roi_image)

    try:
        target_layer = model.backbone.conv_head
    except AttributeError as exc:
        raise LayerCAMGenerationError(
            "Classifier target model.backbone.conv_head was not found."
        ) from exc

    device = _model_device(model)
    classifier_input = input_tensor.detach().to(device).clone().requires_grad_(True)
    roi_384 = cv2.resize(
        roi_image,
        (CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    roi_rgb = cv2.cvtColor(roi_384, cv2.COLOR_BGR2RGB)
    roi_float = np.ascontiguousarray(roi_rgb.astype(np.float32) / 255.0)

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    try:
        with (
            torch.enable_grad(),
            LayerCAM(
                model=model,
                target_layers=[target_layer],
            ) as cam,
        ):
            grayscale_cam = cam(input_tensor=classifier_input, targets=None)[0]
    except Exception as exc:
        raise LayerCAMGenerationError("LayerCAM inference failed.") from exc
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    resized_cam = cv2.resize(
        _normalize_cam(grayscale_cam),
        (CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    blended_rgb = show_cam_on_image(
        roi_float,
        resized_cam,
        use_rgb=True,
        image_weight=0.52,
    )
    return _encode_rgb_png(
        np.ascontiguousarray(np.clip(blended_rgb, 0, 255).astype(np.uint8))
    )
