"""Create a transparent, research-only enhanced image subset for smoke testing.

The script never modifies the source dataset. It resizes images to 512x512,
applies mild CLAHE and unsharp masking, and retains only copies that pass the
current IQA policy. These enhanced images must not be used as independent
clinical validation data because preprocessing can change model behavior.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Allow direct execution from the backend/scripts directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.iqa import assess_image_quality

ENHANCEMENT_SIZE = (512, 512)
CLAHE_CLIP_LIMIT = 1.5
CLAHE_TILE_GRID_SIZE = (8, 8)
UNSHARP_SIGMA = 1.0
UNSHARP_AMOUNT = 0.4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enhance_for_evaluation(image_bgr: np.ndarray) -> np.ndarray:
    """Apply documented, deterministic enhancement without changing labels."""

    resized = cv2.resize(
        image_bgr,
        ENHANCEMENT_SIZE,
        interpolation=cv2.INTER_CUBIC,
    )
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE,
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), UNSHARP_SIGMA)
    sharpened = enhanced + UNSHARP_AMOUNT * (enhanced - blurred)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _metrics_for_manifest(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "laplacian_variance": metrics.get("laplacian_variance"),
        "mean_brightness": metrics.get("mean_brightness"),
        "rms_contrast": metrics.get("rms_contrast"),
        "resolution": metrics.get("resolution"),
    }


def prepare(
    source_root: Path, destination_root: Path, limit_per_class: int
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=False)
    manifest_rows: list[dict[str, Any]] = []
    unreadable: list[str] = []

    for label in ("Normal", "Glaucoma"):
        source_dir = source_root / label
        destination_dir = destination_root / label
        destination_dir.mkdir(parents=True, exist_ok=True)
        selected = 0
        for source_path in sorted(source_dir.iterdir()):
            if selected >= limit_per_class:
                break
            if not source_path.is_file() or source_path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".tif",
                ".tiff",
            }:
                continue
            image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if image is None:
                unreadable.append(str(source_path))
                continue
            original_passed, original_metrics, _ = assess_image_quality(image)
            enhanced = enhance_for_evaluation(image)
            enhanced_passed, enhanced_metrics, _ = assess_image_quality(enhanced)
            if not enhanced_passed:
                continue

            output_name = f"{source_path.stem}_enhanced.png"
            output_path = destination_dir / output_name
            if not cv2.imwrite(str(output_path), enhanced):
                raise RuntimeError(f"Could not write enhanced image: {output_path}")
            manifest_rows.append(
                {
                    "label": label,
                    "source_file": source_path.name,
                    "enhanced_file": str(Path(label) / output_name),
                    "original_iqa_passed": original_passed,
                    "enhanced_iqa_passed": enhanced_passed,
                    "original_laplacian_variance": original_metrics.get(
                        "laplacian_variance"
                    ),
                    "original_mean_brightness": original_metrics.get("mean_brightness"),
                    "original_rms_contrast": original_metrics.get("rms_contrast"),
                    "original_resolution": original_metrics.get("resolution"),
                    "enhanced_laplacian_variance": enhanced_metrics.get(
                        "laplacian_variance"
                    ),
                    "enhanced_mean_brightness": enhanced_metrics.get("mean_brightness"),
                    "enhanced_rms_contrast": enhanced_metrics.get("rms_contrast"),
                    "enhanced_resolution": enhanced_metrics.get("resolution"),
                    "enhancement": "512px Lanczos; CLAHE clip=1.5 tile=8; unsharp sigma=1.0 amount=0.4",
                    "enhanced_sha256": sha256(output_path),
                }
            )
            selected += 1

    fieldnames = list(manifest_rows[0].keys()) if manifest_rows else ["label"]
    with (destination_root / "manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "source_root": str(source_root),
        "destination_root": str(destination_root),
        "selected_per_class": limit_per_class,
        "selected_counts": {
            label: sum(row["label"] == label for row in manifest_rows)
            for label in ("Normal", "Glaucoma")
        },
        "unreadable_count": len(unreadable),
        "unreadable_files": unreadable,
        "enhancement_parameters": {
            "size": list(ENHANCEMENT_SIZE),
            "clahe_clip_limit": CLAHE_CLIP_LIMIT,
            "clahe_tile_grid_size": list(CLAHE_TILE_GRID_SIZE),
            "unsharp_sigma": UNSHARP_SIGMA,
            "unsharp_amount": UNSHARP_AMOUNT,
        },
        "warning": (
            "Research/smoke-test copies only. Enhancement can change segmentation, "
            "classification, and CDR outputs; this set is not clinical validation data."
        ),
    }
    (destination_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (destination_root / "README.txt").write_text(
        "Enhanced evaluation copies created from the original balanced_dataset folders.\n"
        "The original images were not modified. Only copies that passed the current IQA policy were retained.\n"
        "See manifest.csv and summary.json for the exact transformation and measurements.\n"
        "WARNING: enhanced images must not be used to claim clinical model performance.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int, default=10)
    args = parser.parse_args()
    if args.limit_per_class < 1:
        raise SystemExit("--limit-per-class must be positive")
    summary = prepare(
        args.source.resolve(), args.destination.resolve(), args.limit_per_class
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
