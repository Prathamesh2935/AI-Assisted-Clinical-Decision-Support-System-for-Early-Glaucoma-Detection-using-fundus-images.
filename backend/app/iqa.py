"""Fundus image validation and image quality assessment."""

from __future__ import annotations

import cv2
import numpy as np


def _as_bgr(image_bgr: np.ndarray) -> np.ndarray:
    if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Invalid or unreadable image file.")
    if image_bgr.dtype != np.uint8:
        raise ValueError("Image must use the uint8 pixel format.")
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.ndim != 3:
        raise ValueError("Image must be a 2D or 3D image.")
    if image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    if image_bgr.shape[2] != 3:
        raise ValueError("Image must contain three channels.")
    return image_bgr


def is_fundus_image(image_bgr: np.ndarray) -> tuple[bool, str]:
    """Validate whether an image resembles a retinal fundus photograph.

    The gate checks retinal-region coverage, red/orange color dominance, blue
    suppression, and the red/yellow hue distribution. Full-frame fundus images
    with no black camera border are accepted; the lower coverage bound rejects
    images that are mostly black or otherwise lack a usable retinal field.
    """

    try:
        image_bgr = _as_bgr(image_bgr)
    except ValueError as exc:
        return False, str(exc)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Retinal framing and aperture coverage. A fundus image may fill the frame,
    # so only the lower bound is a hard rejection criterion.
    retina_mask = gray > 15
    retina_pixel_count = int(np.sum(retina_mask))
    total_pixel_count = gray.size
    retina_coverage = retina_pixel_count / float(total_pixel_count)

    if retina_coverage < 0.12:
        return False, "Image lacks standard fundus camera circular framing."

    r_pixels = image_rgb[:, :, 0][retina_mask]
    g_pixels = image_rgb[:, :, 1][retina_mask]
    b_pixels = image_rgb[:, :, 2][retina_mask]

    if len(r_pixels) == 0:
        return False, "No active image content detected."

    channel_std = float(np.mean(image_rgb[retina_mask].std(axis=0)))
    if channel_std < 12.0:
        return False, "Image lacks retinal texture and vascular detail."

    mean_r = float(np.mean(r_pixels))
    mean_g = float(np.mean(g_pixels))
    mean_b = float(np.mean(b_pixels))
    total_rgb = mean_r + mean_g + mean_b + 1e-6

    # Retinal vascular tissue is predominantly red/orange with low blue.
    red_ratio = mean_r / total_rgb
    blue_ratio = mean_b / total_rgb

    if red_ratio < 0.38:
        return False, (
            "Image color profile lacks red-channel dominance typical of retinal tissue."
        )

    if blue_ratio > 0.28:
        return False, "Excessive blue spectrum detected (not a retinal fundus scan)."

    if mean_r <= mean_b:
        return False, "Color spectrum mismatch: blue channel exceeds red channel."

    # OpenCV hue range is 0-180; red/orange/yellow spans [0, 35] U [150, 180].
    hue_channel = image_hsv[:, :, 0][retina_mask]
    fundus_hue_pixels = (hue_channel <= 35) | (hue_channel >= 150)
    fundus_hue_ratio = float(np.sum(fundus_hue_pixels) / len(hue_channel))

    if fundus_hue_ratio < 0.50:
        return False, (
            f"Hue distribution ({fundus_hue_ratio * 100:.1f}% red/yellow) "
            "does not match ocular fundus anatomy."
        )

    return True, "Valid Fundus Image"


def assess_image_quality(image_bgr: np.ndarray) -> tuple[bool, dict, list[str]]:
    """Validate fundus image type and evaluate retinal quality metrics."""

    if image_bgr is None:
        return False, {}, ["Invalid or corrupt image file."]

    is_fundus, fundus_reason = is_fundus_image(image_bgr)
    if not is_fundus:
        return (
            False,
            {},
            [
                f"INVALID IMAGE TYPE: {fundus_reason} Please upload a proper Retinal Fundus Image."
            ],
        )

    try:
        image_bgr = _as_bgr(image_bgr)
    except ValueError as exc:
        return (
            False,
            {},
            [f"INVALID IMAGE TYPE: {exc} Please upload a proper Retinal Fundus Image."],
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    retina_mask = gray > 15
    y_indices, x_indices = np.where(retina_mask)
    if len(y_indices) == 0:
        return False, {}, ["Image contains no detectable fundus region."]

    crop_gray = gray[
        y_indices.min() : y_indices.max(), x_indices.min() : x_indices.max()
    ]
    laplacian_var = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray[retina_mask]))
    rms_contrast = float(np.std(gray[retina_mask]))
    h, w = image_bgr.shape[:2]

    rejection_reasons: list[str] = []

    if laplacian_var < 30.0:
        rejection_reasons.append(
            f"Image is too blurry (Laplacian Score: {laplacian_var:.1f}, "
            "Min Required: 30.0)."
        )

    if mean_brightness < 25.0:
        rejection_reasons.append(
            f"Image is too dark (Brightness: {mean_brightness:.1f}, Min Required: 25.0)."
        )
    elif mean_brightness > 215.0:
        rejection_reasons.append(
            f"Image is over-exposed (Brightness: {mean_brightness:.1f}, Max Allowed: 215.0)."
        )

    if rms_contrast < 12.0:
        rejection_reasons.append(
            f"Image has low contrast (Contrast: {rms_contrast:.1f}, Min Required: 12.0)."
        )

    if h < 300 or w < 300:
        rejection_reasons.append(
            f"Resolution too low ({w}x{h}, Min Required: 300x300)."
        )

    is_good = len(rejection_reasons) == 0
    metrics = {
        "laplacian_variance": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "rms_contrast": round(rms_contrast, 2),
        "resolution": f"{w}x{h}",
    }
    return is_good, metrics, rejection_reasons
