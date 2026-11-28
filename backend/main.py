"""FastAPI entry point for the Glaucoma CAD clinical decision support system."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.iqa import assess_image_quality
from app.model_loader import dispose_models, load_models, resolve_device
from app.pdf_generator import generate_clinical_pdf
from app.pipeline import run_diagnostic_pipeline

logger = logging.getLogger("glaucoma_cad.api")

MAX_REQUEST_ID_LENGTH = 128
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "TIFF"}
SUPPORTED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/x-tiff",
}
CLINICAL_DISCLAIMER = (
    "Computer-aided decision support only. This result is not a diagnosis and "
    "must be interpreted by a qualified, licensed eye-care professional."
)


class Settings(BaseSettings):
    """Runtime configuration loaded from CAD_* environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CAD_",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Glaucoma-CAD API"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
    weights_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "weights"
    )
    load_models_on_startup: bool = True
    max_upload_bytes: int = Field(
        default=25 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024
    )
    max_image_pixels: int = Field(default=40_000_000, ge=512 * 512, le=100_000_000)

    @field_validator("weights_dir")
    @classmethod
    def resolve_weights_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()


class PatientMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    patient_id: str | None = Field(default=None, max_length=64)
    patient_name: str | None = Field(default=None, max_length=120)
    date_of_birth: str | None = Field(default=None, max_length=10)
    eye: Literal["OD", "OS", "OU", "UNKNOWN"] = "UNKNOWN"
    referring_clinician: str | None = Field(default=None, max_length=120)
    institution: str | None = Field(default=None, max_length=160)


class ImageMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str | None = Field(default=None, max_length=255)
    content_type: str | None = Field(default=None, max_length=100)
    format: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    size_bytes: int = Field(ge=1)


class IQAReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    metrics: dict[str, Any]
    rejection_reasons: list[str] = Field(default_factory=list, max_length=20)


class ReportArtifacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_image: str | None = Field(default=None, max_length=12_000_000)
    segmentation_overlay: str | None = Field(default=None, max_length=12_000_000)
    disc_roi_image: str | None = Field(default=None, max_length=12_000_000)
    layercam_heatmap_base64: str | None = Field(default=None, max_length=12_000_000)
    activation_map: str | None = Field(default=None, max_length=12_000_000)

    @field_validator(
        "original_image",
        "segmentation_overlay",
        "disc_roi_image",
        "layercam_heatmap_base64",
        "activation_map",
    )
    @classmethod
    def validate_image_data_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        header, separator, _ = value.partition(",")
        if (
            not separator
            or not header.startswith("data:image/")
            or ";base64" not in header.lower()
        ):
            raise ValueError("must be a base64-encoded image data URL")
        return value


class DoctorSignoff(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    clinician_name: str | None = Field(default=None, max_length=120)
    credentials: str | None = Field(default=None, max_length=80)
    decision: Literal["agree", "disagree", "further_review"] | None = None
    signed_at: datetime | None = None


class DiagnosticReportRequest(BaseModel):
    """Validated contract accepted by POST /api/generate-pdf."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["completed"] = "completed"
    analysis_id: str = Field(min_length=1, max_length=64)
    created_at: datetime
    patient: PatientMetadata = Field(default_factory=PatientMetadata)
    image: ImageMetadata
    iqa: IQAReport
    diagnosis: dict[str, Any]
    artifacts: ReportArtifacts = Field(default_factory=ReportArtifacts)
    recommendations: list[str] = Field(default_factory=list, max_length=25)
    signoff: DoctorSignoff | None = None
    model_versions: dict[str, str] = Field(default_factory=dict, max_length=20)
    processing_time_ms: float | None = Field(default=None, ge=0)
    disclaimer: str = Field(default=CLINICAL_DISCLAIMER, max_length=1000)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load inference models once per worker and dispose them on shutdown."""

    settings = get_settings()
    application.state.settings = settings
    application.state.inference_lock = asyncio.Lock()
    application.state.models = None
    application.state.device = None

    if settings.load_models_on_startup:
        required_weights = {
            "disc": settings.weights_dir / "robust_attention_unet_disc.pth",
            "cup": settings.weights_dir / "robust_attention_unet_cup.pth",
            "classifier": settings.weights_dir / "best_glaucoma_model.pth",
        }
        missing_weights = [
            str(path) for path in required_weights.values() if not path.is_file()
        ]
        if missing_weights:
            missing = ", ".join(missing_weights)
            raise RuntimeError(f"Required model weights are missing: {missing}")

        try:
            device = await run_in_threadpool(resolve_device)
            models = await run_in_threadpool(
                load_models,
                device=device,
                weights_dir=settings.weights_dir,
            )
        except Exception as exc:
            logger.exception("Model initialization failed")
            raise RuntimeError(
                "Unable to initialize clinical inference models"
            ) from exc

        application.state.device = device
        application.state.models = models
        logger.info("Models initialized on device %s", device)

    try:
        yield
    finally:
        models = getattr(application.state, "models", None)
        application.state.models = None
        if models is not None:
            try:
                await run_in_threadpool(dispose_models, models)
            except Exception:
                logger.exception("Model cleanup failed")


@asynccontextmanager
async def _null_lifespan(application: FastAPI):
    """Small lifespan used only when model startup loading is disabled in tests."""
    application.state.settings = get_settings()
    application.state.inference_lock = asyncio.Lock()
    application.state.models = None
    application.state.device = None
    yield


settings = get_settings()
active_lifespan = lifespan if settings.load_models_on_startup else _null_lifespan

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Clinical decision support API for image quality assessment, optic-disc "
        "and cup segmentation, glaucoma classification, and evidence fusion."
    ),
    docs_url="/docs" if settings.environment != "production" else None,
    redoc_url="/redoc" if settings.environment != "production" else None,
    lifespan=active_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", "").strip()[:MAX_REQUEST_ID_LENGTH]
    request.state.request_id = request_id or str(uuid4())
    request.state.started_at = time.perf_counter()

    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-Ms"] = (
        f"{(time.perf_counter() - request.state.started_at) * 1000:.2f}"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "validation_error",
                "message": "The request payload is invalid.",
                "details": jsonable_encoder(exc.errors()),
                "request_id": getattr(request.state, "request_id", None),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    logger.exception("Unhandled API error request_id=%s", request_id, exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": "internal_error",
                "message": "An unexpected server error occurred.",
                "request_id": request_id,
            }
        },
    )


@app.get("/api/health", tags=["System"])
async def health_check(request: Request) -> dict[str, Any]:
    models_loaded = getattr(request.app.state, "models", None) is not None
    return {
        "status": "ok" if models_loaded else "degraded",
        "version": settings.app_version,
        "models_loaded": models_loaded,
        "device": str(getattr(request.app.state, "device", None)),
    }


async def _read_limited_upload(upload: UploadFile, max_bytes: int) -> bytes:
    payload = bytearray()
    chunk_size = 1024 * 1024

    while chunk := await upload.read(chunk_size):
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "code": "upload_too_large",
                    "message": f"Image exceeds the {max_bytes // (1024 * 1024)} MB limit.",
                },
            )

    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "empty_upload", "message": "The uploaded image is empty."},
        )
    return bytes(payload)


def _decode_image(
    payload: bytes,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> tuple[np.ndarray, ImageMetadata]:
    if content_type and content_type.lower() not in SUPPORTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail={
                "code": "unsupported_media_type",
                "message": "Supported image formats are JPEG, PNG, and TIFF.",
            },
        )

    try:
        with Image.open(BytesIO(payload)) as pil_image:
            image_format = pil_image.format
            width, height = pil_image.size

            if image_format not in SUPPORTED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail={
                        "code": "unsupported_image_format",
                        "message": "The file content is not a supported fundus image.",
                    },
                )
            if width * height > settings.max_image_pixels:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail={
                        "code": "image_dimensions_too_large",
                        "message": (
                            f"Image exceeds the {settings.max_image_pixels:,}-pixel limit."
                        ),
                    },
                )

            pil_image.load()
            rgb_image = np.asarray(pil_image.convert("RGB"), dtype=np.uint8).copy()
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "invalid_image",
                "message": "The uploaded file is not a valid or readable image.",
            },
        ) from exc

    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    safe_filename = Path(filename or "fundus_image").name[:255]
    metadata = ImageMetadata(
        filename=safe_filename,
        content_type=content_type,
        format=image_format.lower(),
        width=width,
        height=height,
        size_bytes=len(payload),
    )
    return bgr_image, metadata


def _base_envelope(
    analysis_id: str,
    patient: PatientMetadata,
    image_metadata: ImageMetadata,
) -> dict[str, Any]:
    return {
        "analysis_id": analysis_id,
        "created_at": datetime.now(timezone.utc),
        "patient": patient,
        "image": image_metadata,
    }


@app.post("/api/analyze", tags=["Clinical Analysis"])
async def analyze_image(
    request: Request,
    image: Annotated[UploadFile, File(description="Fundus image (JPEG, PNG, or TIFF)")],
    patient_id: Annotated[str | None, Form(max_length=64)] = None,
    patient_name: Annotated[str | None, Form(max_length=120)] = None,
    date_of_birth: Annotated[str | None, Form(max_length=10)] = None,
    eye: Annotated[
        Literal["OD", "OS", "OU", "UNKNOWN"],
        Form(),
    ] = "UNKNOWN",
    referring_clinician: Annotated[str | None, Form(max_length=120)] = None,
    institution: Annotated[str | None, Form(max_length=160)] = None,
) -> dict[str, Any]:
    """Run IQA, segmentation, classification, and multi-evidence fusion."""

    started_at = time.perf_counter()
    runtime_settings: Settings = request.app.state.settings
    patient_metadata = PatientMetadata(
        patient_id=patient_id,
        patient_name=patient_name,
        date_of_birth=date_of_birth,
        eye=eye,
        referring_clinician=referring_clinician,
        institution=institution,
    )

    payload = await _read_limited_upload(image, runtime_settings.max_upload_bytes)
    cv2_image, image_metadata = await run_in_threadpool(
        _decode_image,
        payload,
        image.filename,
        image.content_type,
        runtime_settings,
    )

    analysis_id = str(uuid4())
    envelope = _base_envelope(analysis_id, patient_metadata, image_metadata)

    is_good, metrics, rejection_reasons = await run_in_threadpool(
        assess_image_quality,
        cv2_image,
    )
    iqa_report = IQAReport(
        passed=is_good,
        metrics=metrics,
        rejection_reasons=rejection_reasons,
    )

    if not is_good:
        return {
            **envelope,
            "status": "rejected",
            "iqa": iqa_report,
            "diagnosis": None,
            "artifacts": {},
            "recommendations": [],
            "processing_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "disclaimer": CLINICAL_DISCLAIMER,
        }

    if request.app.state.models is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "models_unavailable",
                "message": "Inference models are not loaded.",
            },
        )

    try:
        async with request.app.state.inference_lock:
            diagnostic = await run_in_threadpool(
                run_diagnostic_pipeline,
                cv2_image,
                request.app.state.models,
                patient_metadata.model_dump(mode="json", exclude_none=True),
            )
    except Exception as exc:
        logger.exception("Inference failed analysis_id=%s", analysis_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "inference_failed",
                "message": "The image could not be analyzed.",
                "analysis_id": analysis_id,
            },
        ) from exc

    return {
        **envelope,
        "status": "completed",
        "iqa": iqa_report,
        "diagnosis": diagnostic.get("diagnosis", {}),
        "artifacts": diagnostic.get("artifacts", {}),
        "recommendations": diagnostic.get("recommendations", []),
        "model_versions": diagnostic.get("model_versions", {}),
        "processing_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
        "disclaimer": CLINICAL_DISCLAIMER,
    }


@app.post("/api/generate-pdf", tags=["Clinical Reports"])
async def generate_pdf_report(report: DiagnosticReportRequest) -> Response:
    """Validate a diagnostic result and return a printable PDF report."""

    if not report.iqa.passed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "rejected_image_report",
                "message": "A clinical report cannot be generated for a rejected image.",
            },
        )

    try:
        pdf_bytes = await run_in_threadpool(
            generate_clinical_pdf,
            report.model_dump(mode="json"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "invalid_report_data",
                "message": "The diagnostic report data is incomplete or invalid.",
            },
        ) from exc

    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        raise RuntimeError("PDF generator returned an invalid document")

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", report.analysis_id)[:64] or "analysis"
    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="glaucoma-report-{safe_id}.pdf"',
            "Content-Length": str(len(pdf_bytes)),
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
