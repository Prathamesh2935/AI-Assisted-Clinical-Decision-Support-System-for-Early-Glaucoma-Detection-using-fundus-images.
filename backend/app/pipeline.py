"""Preprocessing, model inference, evidence fusion, and artifact generation."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from app.explainability import (
    CLASSIFIER_ROI_SIZE,
    LayerCAMGenerationError,
    generate_layercam,
)
from app.model_loader import ModelBundle

SEGMENTATION_INPUT_SIZE = 512
DISC_MASK_THRESHOLD = 0.50
CUP_MASK_THRESHOLD = 0.70
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_LABELS = ("Normal", "Glaucoma")

HIGH_CDR_THRESHOLD = 0.6
LOW_CDR_THRESHOLD = 0.3
HIGH_CLASSIFIER_THRESHOLD = 0.6
MIN_DISC_AREA_FRACTION = 0.005
MAX_DISC_AREA_FRACTION = 0.60


class DiagnosticPipelineError(RuntimeError):
    """Raised when a required inference stage produces an invalid result."""


@dataclass(slots=True)
class PreprocessedImages:
    """Segmentation-ready tensors derived from a CLAHE-enhanced image."""

    clahe_rgb: np.ndarray
    segmentation_tensor: Tensor


@dataclass(slots=True)
class ClassificationEvidence:
    """EfficientNet class probabilities."""

    normal_probability: float
    glaucoma_probability: float
    predicted_label: str
    confidence: float
    class_index: int


@dataclass(slots=True)
class OpticDiscROI:
    """Cropped optic-disc region supplied to the classifier and explainer."""

    rgb_image: np.ndarray
    bounding_box: tuple[int, int, int, int]
    used_segmentation: bool


def _validate_cv2_image(cv2_image: np.ndarray) -> None:
    if not isinstance(cv2_image, np.ndarray) or cv2_image.size == 0:
        raise ValueError("Input must be a non-empty OpenCV image.")
    if cv2_image.dtype != np.uint8:
        raise ValueError("Input image must use the uint8 pixel format.")
    if cv2_image.ndim not in (2, 3):
        raise ValueError("Input image must be a 2D or 3D array.")
    if cv2_image.ndim == 3 and cv2_image.shape[2] not in (3, 4):
        raise ValueError("Input color image must contain three or four channels.")


def _to_rgb(cv2_image: np.ndarray) -> np.ndarray:
    if cv2_image.ndim == 2:
        return cv2.cvtColor(cv2_image, cv2.COLOR_GRAY2BGR)
    if cv2_image.shape[2] == 4:
        return cv2.cvtColor(cv2_image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)


def _resize_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    interpolation = (
        cv2.INTER_AREA
        if width > SEGMENTATION_INPUT_SIZE or height > SEGMENTATION_INPUT_SIZE
        else cv2.INTER_CUBIC
    )
    return cv2.resize(
        image,
        (SEGMENTATION_INPUT_SIZE, SEGMENTATION_INPUT_SIZE),
        interpolation=interpolation,
    )


def _apply_clahe(rgb_image: np.ndarray) -> np.ndarray:
    lab_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE,
    )
    lab_image[:, :, 0] = clahe.apply(lab_image[:, :, 0])
    return cv2.cvtColor(lab_image, cv2.COLOR_LAB2RGB)


def preprocess_fundus_image(cv2_image: np.ndarray) -> PreprocessedImages:
    """Resize and CLAHE-enhance a fundus image for segmentation.

    The segmentation tensor deliberately retains the trained ``[0, 255]``
    pixel range. Classification tensors are created later from the segmented
    optic-disc ROI so the classifier never receives a differently scaled image.
    """

    _validate_cv2_image(cv2_image)
    rgb_image = _resize_image(_to_rgb(cv2_image))
    clahe_rgb = np.ascontiguousarray(_apply_clahe(rgb_image))
    # Attention U-Net checkpoints were trained on raw RGB values in [0, 255].
    # Do not divide this tensor by 255 or apply ImageNet normalization here.
    segmentation_chw = np.transpose(clahe_rgb, (2, 0, 1)).astype(np.float32)
    segmentation_tensor = torch.from_numpy(segmentation_chw).unsqueeze(0)
    return PreprocessedImages(
        clahe_rgb=clahe_rgb,
        segmentation_tensor=segmentation_tensor,
    )


def prepare_classifier_tensor(roi_rgb: np.ndarray) -> Tensor:
    """Resize an RGB optic-disc ROI and apply ImageNet normalization."""

    if roi_rgb.dtype != np.uint8 or roi_rgb.ndim != 3 or roi_rgb.shape[2] != 3:
        raise ValueError("Classifier ROI must be an RGB uint8 image.")
    if roi_rgb.shape[:2] != (CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE):
        roi_rgb = cv2.resize(
            roi_rgb,
            (CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE),
            interpolation=cv2.INTER_CUBIC,
        )

    classifier_chw = roi_rgb.astype(np.float32) / 255.0
    classifier_chw = np.transpose(classifier_chw, (2, 0, 1))
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    classifier_chw = (classifier_chw - mean) / std
    return torch.from_numpy(np.ascontiguousarray(classifier_chw)).unsqueeze(0)


def extract_optic_disc_roi(
    clahe_rgb: np.ndarray,
    disc_mask: np.ndarray,
) -> OpticDiscROI:
    """Crop a square ROI around the segmented optic disc with spatial context."""

    image_height, image_width = clahe_rgb.shape[:2]
    foreground_y, foreground_x = np.nonzero(disc_mask)
    minimum_pixels = int(image_height * image_width * MIN_DISC_AREA_FRACTION)
    used_segmentation = foreground_x.size >= minimum_pixels

    if used_segmentation:
        center_x = int((foreground_x.min() + foreground_x.max()) / 2)
        center_y = int((foreground_y.min() + foreground_y.max()) / 2)
        disc_width = int(foreground_x.max() - foreground_x.min() + 1)
        disc_height = int(foreground_y.max() - foreground_y.min() + 1)
        crop_size = int(np.ceil(max(disc_width, disc_height) * 1.45))
    else:
        center_x = image_width // 2
        center_y = image_height // 2
        crop_size = min(image_width, image_height)

    crop_size = max(16, min(crop_size, image_width, image_height))
    half_size = crop_size // 2
    start_x = min(max(center_x - half_size, 0), image_width - crop_size)
    start_y = min(max(center_y - half_size, 0), image_height - crop_size)
    end_x = start_x + crop_size
    end_y = start_y + crop_size

    roi_crop = clahe_rgb[start_y:end_y, start_x:end_x]
    roi_resized = cv2.resize(
        roi_crop,
        (CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    return OpticDiscROI(
        rgb_image=np.ascontiguousarray(roi_resized),
        bounding_box=(start_x, start_y, end_x, end_y),
        used_segmentation=used_segmentation,
    )


def retain_largest_contour(mask: np.ndarray) -> np.ndarray:
    """Retain only the largest external contour in a binary mask."""

    binary_mask = np.asarray(mask)
    if binary_mask.ndim != 2:
        raise ValueError("Segmentation mask must be two-dimensional.")

    binary_mask = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return np.zeros_like(binary_mask)

    largest_contour = max(contours, key=cv2.contourArea)
    cleaned_mask = np.zeros_like(binary_mask)
    cv2.drawContours(
        cleaned_mask,
        [largest_contour],
        contourIdx=-1,
        color=1,
        thickness=-1,
    )
    return cleaned_mask


def calculate_cdr(disc_mask: np.ndarray, cup_mask: np.ndarray) -> float | None:
    """Calculate cup-to-disc ratio as ``sqrt(cup_pixels / disc_pixels)``."""

    disc_pixels = int(np.count_nonzero(disc_mask))
    cup_pixels = int(np.count_nonzero(cup_mask))
    if disc_pixels <= 0 or cup_pixels <= 0:
        return None
    if cup_pixels > disc_pixels:
        raise ValueError("Cup area cannot exceed disc area.")
    return float(np.sqrt(cup_pixels / disc_pixels))


def clean_binary_mask(
    mask_uint8: np.ndarray,
) -> tuple[np.ndarray, cv2.typing.MatLike | None]:
    """Keep only the largest external connected component of a binary mask."""

    binary_mask = (np.asarray(mask_uint8) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return np.zeros_like(binary_mask), None

    largest_contour = max(contours, key=cv2.contourArea)
    cleaned_mask = np.zeros_like(binary_mask)
    cv2.drawContours(
        cleaned_mask,
        [largest_contour],
        contourIdx=-1,
        color=1,
        thickness=cv2.FILLED,
    )
    return cleaned_mask, largest_contour


def predict_calibrated_cdr(
    disc_model: nn.Module,
    cup_model: nn.Module,
    img_512_rgb: np.ndarray,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Predict calibrated disc/cup masks and a conservative dual CDR.

    The segmentation models receive raw RGB values in ``[0, 255]``. Disc and
    cup logits are passed through sigmoid independently; the cup uses a higher
    threshold to suppress low-confidence rim over-prediction. The cup is
    clipped to an eroded disc interior before its contour is measured.
    """

    if (
        img_512_rgb.dtype != np.uint8
        or img_512_rgb.ndim != 3
        or img_512_rgb.shape[2] != 3
    ):
        raise ValueError("Segmentation input must be a 3-channel uint8 RGB image.")
    if img_512_rgb.shape[:2] != (SEGMENTATION_INPUT_SIZE, SEGMENTATION_INPUT_SIZE):
        raise ValueError("Segmentation input must be 512x512.")

    if device is None:
        device = _module_device(disc_model)
    target_device = torch.device(device)
    unet_input = (
        torch.as_tensor(img_512_rgb, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(target_device)
    )

    with torch.no_grad():
        disc_logits = disc_model(unet_input)
        cup_logits = cup_model(unet_input)

    if (
        not isinstance(disc_logits, Tensor)
        or not isinstance(cup_logits, Tensor)
        or disc_logits.ndim != 4
        or cup_logits.ndim != 4
        or disc_logits.shape[1] != 1
        or cup_logits.shape[1] != 1
    ):
        raise DiagnosticPipelineError(
            "Segmentation models must return one-channel logits."
        )

    disc_probability = torch.sigmoid(disc_logits.float())[0, 0].cpu().numpy()
    cup_probability = torch.sigmoid(cup_logits.float())[0, 0].cpu().numpy()
    raw_disc_mask = (disc_probability > DISC_MASK_THRESHOLD).astype(np.uint8)
    raw_cup_mask = (cup_probability > CUP_MASK_THRESHOLD).astype(np.uint8)
    disc_mask, disc_contour = clean_binary_mask(raw_disc_mask)
    cup_mask, _ = clean_binary_mask(raw_cup_mask)

    disc_pixels = int(np.count_nonzero(disc_mask))
    raw_cup_pixels = int(np.count_nonzero(raw_cup_mask))
    if disc_pixels == 0 or disc_contour is None:
        return {
            "disc_mask": disc_mask,
            "cup_mask": np.zeros_like(cup_mask),
            "disc_pixels": 0,
            "cup_pixels": 0,
            "raw_cup_pixels": raw_cup_pixels,
            "disc_height": 0,
            "cup_height": 0,
            "vertical_cdr": None,
            "area_cdr": None,
            "cdr": None,
            "cdr_status": "unavailable_disc",
            "risk_level": "Indeterminate",
            "disc_probability": disc_probability,
            "cup_probability": cup_probability,
            "containment_margin": 0,
        }

    disc_x, disc_y, disc_width, disc_height = cv2.boundingRect(disc_contour)
    if (
        disc_x <= 1
        or disc_y <= 1
        or disc_x + disc_width >= SEGMENTATION_INPUT_SIZE - 1
        or disc_y + disc_height >= SEGMENTATION_INPUT_SIZE - 1
    ):
        return {
            "disc_mask": disc_mask,
            "cup_mask": np.zeros_like(cup_mask),
            "disc_pixels": disc_pixels,
            "cup_pixels": 0,
            "raw_cup_pixels": raw_cup_pixels,
            "disc_height": int(disc_height),
            "cup_height": 0,
            "vertical_cdr": None,
            "area_cdr": None,
            "cdr": None,
            "cdr_status": "unavailable_disc_boundary",
            "risk_level": "Indeterminate",
            "disc_probability": disc_probability,
            "cup_probability": cup_probability,
            "containment_margin": 0,
        }

    margin = max(2, round(min(disc_width, disc_height) * 0.08))
    margin = min(margin, max(0, min(disc_width, disc_height) // 2 - 1))
    if margin > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * margin + 1, 2 * margin + 1),
        )
        disc_interior = cv2.erode(disc_mask, kernel)
    else:
        disc_interior = disc_mask

    # Hard anatomical containment; first enforce the exact disc invariant,
    # then remove the rim with the eroded interior.
    cup_mask = cv2.bitwise_and(cup_mask, disc_mask)
    cup_mask = cv2.bitwise_and(cup_mask, disc_interior)
    cup_mask, cup_contour = clean_binary_mask(cup_mask)
    cup_pixels = int(np.count_nonzero(cup_mask))

    if cup_pixels == 0 or cup_contour is None:
        return {
            "disc_mask": disc_mask,
            "cup_mask": cup_mask,
            "disc_pixels": disc_pixels,
            "cup_pixels": 0,
            "raw_cup_pixels": raw_cup_pixels,
            "disc_height": int(disc_height),
            "cup_height": 0,
            "vertical_cdr": None,
            "area_cdr": None,
            "cdr": None,
            "cdr_status": "unavailable_cup",
            "risk_level": "Indeterminate",
            "disc_probability": disc_probability,
            "cup_probability": cup_probability,
            "containment_margin": int(margin),
        }

    _, _, _, cup_height = cv2.boundingRect(cup_contour)
    vertical_cdr = min(float(cup_height) / float(disc_height), 1.0)
    area_cdr = min(float(np.sqrt(cup_pixels / disc_pixels)), 1.0)
    # The minimum is intentionally conservative: either a vertical rim or an
    # area-based overprediction can independently lower confidence.
    final_cdr = round(min(vertical_cdr, area_cdr), 3)

    if final_cdr < 0.45:
        risk_level = "Low Risk (Normal)"
    elif final_cdr <= 0.60:
        risk_level = "Moderate Risk (Borderline)"
    else:
        risk_level = "High Glaucoma Risk"

    return {
        "disc_mask": disc_mask,
        "cup_mask": cup_mask,
        "disc_pixels": disc_pixels,
        "cup_pixels": cup_pixels,
        "raw_cup_pixels": raw_cup_pixels,
        "disc_height": int(disc_height),
        "cup_height": int(cup_height),
        "disc_diameter": float(disc_height),
        "cup_diameter": float(cup_height),
        "vertical_cdr": round(vertical_cdr, 3),
        "area_cdr": round(area_cdr, 3),
        "cdr": final_cdr,
        "cdr_status": "available",
        "risk_level": risk_level,
        "disc_probability": disc_probability,
        "cup_probability": cup_probability,
        "containment_margin": int(margin),
    }


def _module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration as exc:
        raise DiagnosticPipelineError("Model has no parameters.") from exc


def classify_image(
    classifier: nn.Module, classifier_tensor: Tensor
) -> ClassificationEvidence:
    """Run EfficientNet classification on the 384x384 optic-disc ROI."""

    device = _module_device(classifier)
    with torch.inference_mode():
        logits = classifier(classifier_tensor.to(device))
    if not isinstance(logits, Tensor) or logits.shape != (1, 2):
        raise DiagnosticPipelineError("Classifier output must have shape (1, 2).")

    probabilities = torch.softmax(logits.float(), dim=1)[0].cpu()
    if not torch.isfinite(probabilities).all():
        raise DiagnosticPipelineError("Classifier returned non-finite probabilities.")

    normal_probability = float(probabilities[0])
    glaucoma_probability = float(probabilities[1])
    class_index = int(torch.argmax(probabilities).item())
    return ClassificationEvidence(
        normal_probability=normal_probability,
        glaucoma_probability=glaucoma_probability,
        predicted_label=CLASS_LABELS[class_index],
        confidence=max(normal_probability, glaucoma_probability),
        class_index=class_index,
    )


def _divergence_trust_score(
    cdr: float,
    structural_probability: float,
    classifier_probability: float,
) -> float:
    probability_separation = abs(structural_probability - classifier_probability)
    probability_component = min(1.0, probability_separation / 0.4)
    cdr_component = min(1.0, max(0.0, abs(cdr - 0.45) / 0.35))
    divergence_intensity = probability_component + cdr_component
    return round(max(25.0, 70.0 - 30.0 * divergence_intensity), 1)


def _trust_label(score: float) -> str:
    if score >= 90:
        return "High"
    if score >= 75:
        return "Good"
    if score >= 50:
        return "Moderate"
    return "Low"


def estimate_trust_and_risk(
    cdr: float | None,
    glaucoma_probability: float,
    normal_probability: float,
) -> dict[str, Any]:
    """Fuse structural and classifier evidence into trust and risk decisions."""

    if not 0.0 <= glaucoma_probability <= 1.0 or not 0.0 <= normal_probability <= 1.0:
        raise ValueError("Classifier probabilities must be between zero and one.")

    classifier_label = (
        "Glaucoma" if glaucoma_probability > normal_probability else "Normal"
    )
    uncertainty_reasons: list[str] = []
    requires_manual_review = False
    decision_status = "Moderate confidence"
    decision_explanation = (
        "Evidence is intermediate or insufficient for a high-confidence decision."
    )

    if cdr is None:
        reliability_score = 30.0
        risk_level = "Moderate"
        requires_manual_review = True
        evidence_consistency = "indeterminate"
        decision_status = "Uncertainty / Requires Manual Specialist Review"
        decision_explanation = (
            "The structural CDR could not be calculated reliably; the automated "
            "risk result requires manual specialist review."
        )
        uncertainty_reasons.append(
            "Optic-disc or cup segmentation was insufficient for CDR."
        )
    elif cdr > HIGH_CDR_THRESHOLD and glaucoma_probability > HIGH_CLASSIFIER_THRESHOLD:
        reliability_score = 100.0
        risk_level = "High"
        evidence_consistency = "consistent_high"
        decision_status = "High Confidence"
        decision_explanation = (
            "Elevated structural CDR and elevated glaucoma probability are concordant."
        )
    elif cdr <= LOW_CDR_THRESHOLD and normal_probability > HIGH_CLASSIFIER_THRESHOLD:
        reliability_score = 100.0
        risk_level = "Low"
        evidence_consistency = "consistent_low"
        decision_status = "High Confidence"
        decision_explanation = (
            "Low CDR and elevated normal-classification probability are concordant."
        )
    elif cdr > HIGH_CDR_THRESHOLD:
        requires_manual_review = True
        evidence_consistency = "divergent_high_cdr"
        risk_level = "Moderate"
        reliability_score = _divergence_trust_score(
            cdr,
            glaucoma_probability,
            normal_probability,
        )
        decision_status = "High Uncertainty / Requires Manual Specialist Review"
        decision_explanation = (
            "High CDR conflicts with a normal or low-confidence glaucoma prediction. "
            "Do not rely on the automated risk label without specialist review."
        )
        uncertainty_reasons.append(
            f"CDR {cdr:.3f} exceeds {HIGH_CDR_THRESHOLD:.2f}, but glaucoma probability is {glaucoma_probability:.1%}."
        )
    elif cdr <= LOW_CDR_THRESHOLD:
        requires_manual_review = True
        evidence_consistency = "divergent_low_cdr"
        risk_level = "Moderate"
        reliability_score = _divergence_trust_score(
            cdr,
            normal_probability,
            glaucoma_probability,
        )
        decision_status = "Uncertainty / Requires Manual Specialist Review"
        decision_explanation = (
            "Low CDR conflicts with a glaucoma or low-confidence normal prediction. "
            "The disagreement requires manual specialist review."
        )
        uncertainty_reasons.append(
            f"CDR {cdr:.3f} is at or below {LOW_CDR_THRESHOLD:.2f}, but glaucoma probability is {glaucoma_probability:.1%}."
        )
    else:
        risk_level = "Moderate"
        evidence_consistency = "intermediate_evidence"
        reliability_score = round(
            min(90.0, 55.0 + 40.0 * abs(glaucoma_probability - normal_probability)),
            1,
        )
        decision_explanation = (
            "CDR is in the intermediate range; classification confidence alone "
            "does not establish a low or high structural-risk stratum."
        )

    referral_urgency = (
        "urgent"
        if risk_level == "High"
        else "expedited"
        if risk_level == "Moderate" or requires_manual_review
        else "routine"
    )
    return {
        "risk_level": risk_level,
        "reliability_score": reliability_score,
        "trust_level": _trust_label(reliability_score),
        "evidence_consistency": evidence_consistency,
        "decision_status": decision_status,
        "decision_explanation": decision_explanation,
        "requires_manual_review": requires_manual_review,
        "uncertainty_reasons": uncertainty_reasons,
        "classifier_label": classifier_label,
        "referral_urgency": referral_urgency,
    }


def _encode_bgr_image(
    image: np.ndarray,
    image_format: str = ".jpg",
) -> str:
    success, encoded = cv2.imencode(image_format, image)
    if not success:
        raise DiagnosticPipelineError("Unable to encode a visual artifact.")
    mime_type = "image/png" if image_format.lower() == ".png" else "image/jpeg"
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def _resize_mask_for_visualization(
    mask: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if mask.shape == (height, width):
        return mask
    return (
        cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0
    ).astype(np.uint8)


def _create_segmentation_overlay(
    original_bgr: np.ndarray,
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
) -> str:
    height, width = original_bgr.shape[:2]
    resized_disc = _resize_mask_for_visualization(disc_mask, width, height)
    resized_cup = _resize_mask_for_visualization(cup_mask, width, height)

    overlay = original_bgr.astype(np.float32).copy()
    disc_layer = np.zeros_like(overlay)
    disc_layer[resized_disc > 0] = (40, 210, 90)
    cup_layer = np.zeros_like(overlay)
    cup_layer[resized_cup > 0] = (40, 40, 245)
    overlay = np.where(
        (resized_cup > 0)[:, :, None],
        0.62 * overlay + 0.38 * cup_layer,
        overlay,
    )
    overlay = np.where(
        (resized_disc > 0)[:, :, None],
        0.68 * overlay + 0.32 * disc_layer,
        overlay,
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return _encode_bgr_image(overlay, ".jpg")


def _build_recommendations(fusion: dict[str, Any]) -> list[str]:
    recommendations: list[str] = []
    risk_level = str(fusion["risk_level"])
    requires_manual_review = bool(fusion["requires_manual_review"])

    if requires_manual_review:
        recommendations.append(
            "High uncertainty is present. Do not use the automated risk label as a "
            "standalone basis for management; obtain manual review by an eye-care specialist."
        )

    if risk_level == "High":
        recommendations.append(
            "Refer promptly to an ophthalmologist or glaucoma specialist for comprehensive "
            "glaucoma evaluation, including intraocular pressure, optic nerve assessment, "
            "visual-field testing, and OCT when clinically appropriate."
        )
    elif risk_level == "Moderate":
        recommendations.append(
            "Arrange expedited ophthalmology review and repeat fundus imaging if the image "
            "cannot be confirmed clinically."
        )
    else:
        recommendations.append(
            "No urgent referral is recommended from this image alone. Continue routine "
            "glaucoma surveillance and repeat imaging at the interval determined by the clinician."
        )

    recommendations.append(
        "Correlate AI output with symptoms, examination findings, intraocular pressure, "
        "visual fields, and OCT before making a clinical decision."
    )
    return recommendations


def run_diagnostic_pipeline(
    cv2_image: np.ndarray,
    models: ModelBundle,
    patient_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ROI classification, LayerCAM, segmentation, and evidence fusion."""

    del patient_metadata
    _validate_cv2_image(cv2_image)
    preprocessed = preprocess_fundus_image(cv2_image)

    calibrated_segmentation = predict_calibrated_cdr(
        models.disc_segmenter,
        models.cup_segmenter,
        preprocessed.clahe_rgb,
        device=models.device,
    )
    disc_mask = calibrated_segmentation["disc_mask"]
    cup_mask = calibrated_segmentation["cup_mask"]
    disc_probability = calibrated_segmentation["disc_probability"]
    cup_probability = calibrated_segmentation["cup_probability"]
    cdr = calibrated_segmentation["cdr"]
    initial_disc_pixels = int(np.count_nonzero(disc_mask))
    initial_disc_mean_probability = (
        float(disc_probability[disc_mask > 0].mean()) if initial_disc_pixels else 0.0
    )
    total_mask_pixels = SEGMENTATION_INPUT_SIZE * SEGMENTATION_INPUT_SIZE
    disc_area_fraction = initial_disc_pixels / total_mask_pixels
    # Keep a non-empty model mask for CDR even when its area is unusual. The
    # plausibility flag is surfaced for review; discarding it here previously
    # turned valid model output into an artificial zero/N/A CDR.
    disc_segmentation_plausible = (
        MIN_DISC_AREA_FRACTION <= disc_area_fraction <= MAX_DISC_AREA_FRACTION
    )
    quality_flags: list[str] = []

    if initial_disc_pixels == 0:
        quality_flags.append("No valid optic-disc contour was detected.")
    elif not disc_segmentation_plausible:
        quality_flags.append(
            "Optic-disc segmentation has an unusual area; the mask was retained "
            "for CDR but flagged for manual review."
        )

    disc_pixels = int(calibrated_segmentation["disc_pixels"])
    raw_cup_pixels = int(calibrated_segmentation["raw_cup_pixels"])
    cup_pixels = int(calibrated_segmentation["cup_pixels"])

    optic_disc_roi = extract_optic_disc_roi(preprocessed.clahe_rgb, disc_mask)
    classifier_tensor = prepare_classifier_tensor(optic_disc_roi.rgb_image)
    classification = classify_image(models.classifier, classifier_tensor)
    roi_bgr = cv2.cvtColor(optic_disc_roi.rgb_image, cv2.COLOR_RGB2BGR)

    layercam_error: str | None = None
    layercam_heatmap: str | None
    try:
        layercam_heatmap = generate_layercam(
            models.classifier,
            classifier_tensor,
            roi_bgr,
        )
    except LayerCAMGenerationError as exc:
        # Explainability is supporting evidence, not a reason to discard an
        # otherwise valid classifier/segmentation result.
        layercam_heatmap = None
        layercam_error = str(exc)
        quality_flags.append(
            "LayerCAM could not be generated; classifier output remains available."
        )

    fusion = estimate_trust_and_risk(
        cdr,
        glaucoma_probability=classification.glaucoma_probability,
        normal_probability=classification.normal_probability,
    )

    if calibrated_segmentation["cdr_status"] != "available":
        quality_flags.append(
            f"CDR unavailable ({calibrated_segmentation['cdr_status']}); manual segmentation review is required."
        )
    if not optic_disc_roi.used_segmentation:
        quality_flags.append(
            "Classifier ROI fell back to the resized full image because a plausible disc contour was unavailable."
        )
    if raw_cup_pixels == 0:
        quality_flags.append("No valid optic-cup contour was detected.")
    elif cup_pixels == 0:
        quality_flags.append(
            "Detected optic-cup segmentation did not overlap the disc."
        )
    if raw_cup_pixels > cup_pixels:
        quality_flags.append(
            "Cup pixels outside the segmented disc were excluded from CDR calculation."
        )

    recommendations = _build_recommendations(fusion)
    original_bgr = (
        cv2.cvtColor(cv2_image, cv2.COLOR_GRAY2BGR)
        if cv2_image.ndim == 2
        else cv2.cvtColor(cv2_image, cv2.COLOR_BGRA2BGR)
        if cv2_image.shape[2] == 4
        else cv2_image
    )
    artifacts = {
        "original_image": _encode_bgr_image(original_bgr, ".jpg"),
        "segmentation_overlay": _create_segmentation_overlay(
            original_bgr,
            disc_mask,
            cup_mask,
        ),
        "disc_roi_image": _encode_bgr_image(roi_bgr, ".png"),
        "layercam_heatmap_base64": layercam_heatmap,
    }

    diagnosis: dict[str, Any] = {
        "risk_level": fusion["risk_level"],
        "reliability_score": fusion["reliability_score"],
        "trust_level": fusion["trust_level"],
        "requires_manual_review": fusion["requires_manual_review"],
        "cdr": cdr,
        "cdr_status": calibrated_segmentation["cdr_status"],
        "disc_pixels": disc_pixels,
        "cup_pixels": cup_pixels,
        "segmentation": {
            "disc_pixels": disc_pixels,
            "cup_pixels": cup_pixels,
            "raw_cup_pixels": raw_cup_pixels,
            "raw_disc_pixels": initial_disc_pixels,
            "disc_area_fraction": round(disc_area_fraction, 6),
            "disc_segmentation_plausible": disc_segmentation_plausible,
            "cdr": cdr,
            "cdr_status": calibrated_segmentation["cdr_status"],
            "structural_risk_level": calibrated_segmentation["risk_level"],
            "vertical_cdr": calibrated_segmentation["vertical_cdr"],
            "area_cdr": calibrated_segmentation["area_cdr"],
            "disc_height": calibrated_segmentation["disc_height"],
            "cup_height": calibrated_segmentation["cup_height"],
            "disc_diameter": calibrated_segmentation.get("disc_diameter"),
            "cup_diameter": calibrated_segmentation.get("cup_diameter"),
            "disc_threshold": DISC_MASK_THRESHOLD,
            "cup_threshold": CUP_MASK_THRESHOLD,
            "containment_margin_pixels": calibrated_segmentation["containment_margin"],
            "input_size": [SEGMENTATION_INPUT_SIZE, SEGMENTATION_INPUT_SIZE],
            "disc_mean_probability": round(initial_disc_mean_probability, 6),
            "cup_mean_probability": (
                round(float(cup_probability[cup_mask > 0].mean()), 6)
                if cup_pixels > 0
                else None
            ),
            "roi_bounding_box_512": list(optic_disc_roi.bounding_box),
            "roi_used_segmentation": optic_disc_roi.used_segmentation,
            "quality_flags": quality_flags,
        },
        "classification": {
            "label": classification.predicted_label,
            "normal_probability": round(classification.normal_probability, 6),
            "glaucoma_probability": round(classification.glaucoma_probability, 6),
            "confidence": round(classification.confidence, 6),
            "class_index": classification.class_index,
            "input_mode": (
                "segmented_optic_disc_roi"
                if optic_disc_roi.used_segmentation
                else "full_image_fallback"
            ),
            "input_size": [CLASSIFIER_ROI_SIZE, CLASSIFIER_ROI_SIZE],
            "layercam_available": layercam_heatmap is not None,
            "layercam_error": layercam_error,
            "layercam_target": "backbone.conv_head",
        },
        "fusion": {
            **fusion,
            "cdr": cdr,
            "normal_probability": round(classification.normal_probability, 6),
            "glaucoma_probability": round(classification.glaucoma_probability, 6),
        },
    }

    return {
        "diagnosis": diagnosis,
        "artifacts": artifacts,
        "recommendations": recommendations,
        "model_versions": dict(models.model_versions),
    }
