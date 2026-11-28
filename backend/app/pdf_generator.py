"""Clinical PDF report generation for Glaucoma CAD analysis results."""

from __future__ import annotations

import base64
import binascii
import io
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from PIL import UnidentifiedImageError
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    CondPageBreak,
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

MAX_EMBEDDED_IMAGE_BYTES = 12 * 1024 * 1024
MAX_EMBEDDED_IMAGE_PIXELS = 40_000_000
SUPPORTED_EMBEDDED_FORMATS = {"JPEG", "PNG"}

NAVY = colors.HexColor("#102A43")
BLUE = colors.HexColor("#2563EB")
TEAL = colors.HexColor("#0F766E")
SLATE = colors.HexColor("#486581")
LIGHT_SLATE = colors.HexColor("#F0F4F8")
BORDER = colors.HexColor("#D9E2EC")
WHITE = colors.white
LOW_RISK = colors.HexColor("#15803D")
MODERATE_RISK = colors.HexColor("#B45309")
HIGH_RISK = colors.HexColor("#B91C1C")
INDETERMINATE_RISK = colors.HexColor("#6D28D9")
MUTED = colors.HexColor("#627D98")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return default


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _safe_int(value: Any) -> int | None:
    result = _safe_float(value)
    if result is None:
        return None
    return round(result)


def _text(value: Any, default: str = "Not provided", max_length: int = 240) -> str:
    if value is None or str(value).strip() == "":
        return default
    sanitized = escape(str(value).strip()[:max_length])
    return (
        sanitized.replace("\r\n", "<br/>").replace("\n", "<br/>").replace("\r", "<br/>")
    )


def _percentage(value: Any, digits: int = 1) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "Not available"
    if numeric > 1.0:
        numeric /= 100.0
    numeric = min(max(numeric, 0.0), 1.0)
    return f"{numeric * 100:.{digits}f}%"


def _decimal(value: Any, digits: int = 3) -> str:
    numeric = _safe_float(value)
    return "Not available" if numeric is None else f"{numeric:.{digits}f}"


def _format_datetime(value: Any) -> str:
    if value is None:
        return "Not provided"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return _text(value, max_length=80)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _risk_level(diagnosis: Mapping[str, Any]) -> str:
    fusion = _mapping(_first(diagnosis, ("fusion", "decision_support", "trust"), {}))
    raw_value = str(
        _first(
            diagnosis,
            ("risk_level", "risk", "glaucoma_risk", "risk_stratum"),
            _first(fusion, ("risk_level", "risk", "glaucoma_risk"), "Indeterminate"),
        )
    ).strip()
    normalized = raw_value.lower()
    if normalized in {"low", "low risk", "low glaucoma risk"}:
        return "Low"
    if normalized in {"moderate", "moderate risk", "moderate glaucoma risk"}:
        return "Moderate"
    if normalized in {"high", "high risk", "high glaucoma risk"}:
        return "High"
    return "Indeterminate"


def _risk_color(risk_level: str) -> colors.Color:
    return {
        "Low": LOW_RISK,
        "Moderate": MODERATE_RISK,
        "High": HIGH_RISK,
        "Indeterminate": INDETERMINATE_RISK,
    }.get(risk_level, INDETERMINATE_RISK)


def _score_bar(score: float | None, width: float, risk_color: colors.Color) -> Drawing:
    height = 18.0
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=BORDER, strokeColor=None))
    if score is not None:
        bounded_score = min(max(score, 0.0), 100.0)
        drawing.add(
            Rect(
                0,
                0,
                width * bounded_score / 100.0,
                height,
                fillColor=risk_color,
                strokeColor=None,
            )
        )
    drawing.add(
        String(
            6,
            5,
            "Not available" if score is None else f"{score:.0f}%",
            fontName="Helvetica-Bold",
            fontSize=8,
            fillColor=WHITE if score is not None and score >= 25 else NAVY,
        )
    )
    return drawing


def _decode_data_url(data_url: Any) -> bytes:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("Visual artifact is not an image data URL")

    header, separator, encoded = data_url.partition(",")
    if not separator or ";base64" not in header.lower():
        raise ValueError("Visual artifact must use base64 encoding")

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Visual artifact contains invalid base64 data") from exc

    if not image_bytes or len(image_bytes) > MAX_EMBEDDED_IMAGE_BYTES:
        raise ValueError("Visual artifact has an invalid encoded size")
    return image_bytes


def _thumbnail(
    data_url: Any,
    max_width: float,
    max_height: float,
    placeholder_style: ParagraphStyle,
) -> Image | Paragraph:
    try:
        image_bytes = _decode_data_url(data_url)
        with PILImage.open(io.BytesIO(image_bytes)) as image:
            image_format = image.format
            width, height = image.size
            if width * height > MAX_EMBEDDED_IMAGE_PIXELS:
                raise ValueError("Visual artifact has too many pixels")
            image.verify()

        if image_format not in SUPPORTED_EMBEDDED_FORMATS:
            raise ValueError("Visual artifact must be JPEG or PNG")

        scale = min(max_width / width, max_height / height)
        rendered_width = max(1.0, width * scale)
        rendered_height = max(1.0, height * scale)
        return Image(
            io.BytesIO(image_bytes),
            width=rendered_width,
            height=rendered_height,
            kind="proportional",
        )
    except (UnidentifiedImageError, OSError, ValueError):
        return Paragraph("Visual evidence unavailable", placeholder_style)


def _visual_panel(
    title: str,
    data_url: Any,
    panel_width: float,
    styles: dict[str, ParagraphStyle],
) -> Table:
    inner_content: list[Any] = [
        Paragraph(_text(title, max_length=80), styles["PanelTitle"]),
        _thumbnail(data_url, panel_width - 10, 100, styles["Placeholder"]),
    ]
    panel = Table([[inner_content]], colWidths=[panel_width])
    panel.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return panel


def _metadata_table(
    report: Mapping[str, Any], styles: dict[str, ParagraphStyle]
) -> Table:
    patient = _mapping(report.get("patient"))
    image = _mapping(report.get("image"))
    width = _safe_int(image.get("width"))
    height = _safe_int(image.get("height"))
    dimensions = f"{width} x {height} px" if width and height else "Not available"

    rows = [
        ("Analysis ID", report.get("analysis_id")),
        ("Created", report.get("created_at")),
        ("Patient ID", patient.get("patient_id")),
        ("Patient name", patient.get("patient_name")),
        ("Date of birth", patient.get("date_of_birth")),
        ("Eye", patient.get("eye")),
        ("Institution", patient.get("institution")),
        ("Referring clinician", patient.get("referring_clinician")),
        ("Image file", image.get("filename")),
        (
            "Image details",
            f"{_text(image.get('format'), max_length=10)} | {dimensions}",
        ),
    ]
    data = [
        [
            Paragraph(_text(label, max_length=80), styles["TableLabel"]),
            Paragraph(_text(value, max_length=220), styles["TableValue"]),
        ]
        for label, value in rows
    ]
    table = Table(data, colWidths=[42 * mm, 131 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_SLATE),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _summary_panel(
    diagnosis: Mapping[str, Any],
    iqa: Mapping[str, Any],
    styles: dict[str, ParagraphStyle],
    content_width: float,
) -> Table:
    risk_level = _risk_level(diagnosis)
    risk_color = _risk_color(risk_level)
    fusion = _mapping(_first(diagnosis, ("fusion", "decision_support", "trust"), {}))
    reliability = _safe_float(
        _first(
            diagnosis,
            ("reliability_score", "trust_score", "reliability"),
            _first(fusion, ("reliability_score", "trust_score", "reliability")),
        )
    )
    if reliability is not None and 0.0 <= reliability <= 1.0:
        reliability *= 100.0
    reliability = min(max(reliability, 0.0), 100.0) if reliability is not None else None

    trust_level = str(
        _first(
            diagnosis,
            ("trust_level", "trust"),
            _first(fusion, ("trust_level", "trust"), "Not reported"),
        )
    )
    requires_review = bool(
        _first(
            diagnosis,
            ("requires_manual_review", "manual_review_required"),
            _first(fusion, ("requires_manual_review", "manual_review_required"), False),
        )
    )
    iqa_passed = bool(iqa.get("passed", False))
    iqa_label = "PASS" if iqa_passed else "REJECT"
    iqa_color = LOW_RISK if iqa_passed else HIGH_RISK

    risk_paragraph = Paragraph(
        f'<font size="8" color="#486581">GLAUCOMA RISK</font><br/>'
        f'<font name="Helvetica-Bold" size="18" color="{risk_color.hexval()}">'
        f"{_text(risk_level, max_length=30)}</font>",
        styles["SummaryValue"],
    )
    reliability_paragraph = Paragraph(
        '<font size="8" color="#486581">TRUST &amp; RELIABILITY</font><br/>'
        f'<font name="Helvetica-Bold" size="18" color="{NAVY.hexval()}">'
        f"{'Not available' if reliability is None else f'{reliability:.0f}%'}</font>",
        styles["SummaryValue"],
    )
    status_content: list[Any] = [
        Paragraph(
            f'<font color="{iqa_color.hexval()}"><b>IQA: {_text(iqa_label, max_length=10)}</b></font>'
            f"<br/>Trust: {_text(trust_level, max_length=40)}",
            styles["SummaryStatus"],
        )
    ]
    if reliability is not None:
        status_content.append(
            _score_bar(reliability, content_width / 2 - 12, risk_color)
        )
    status_content.append(
        Paragraph(
            "Manual specialist review required"
            if requires_review
            else "No fusion-level manual-review flag reported",
            styles["SummaryStatusNote"],
        )
    )
    status_paragraph = Table([[status_content]], colWidths=[content_width / 2 - 12])
    status_paragraph.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )

    table = Table(
        [[risk_paragraph, reliability_paragraph, status_paragraph]],
        colWidths=[content_width / 3, content_width / 3, content_width / 3],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F7FF")),
                ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _metrics_table(
    diagnosis: Mapping[str, Any],
    iqa: Mapping[str, Any],
    styles: dict[str, ParagraphStyle],
) -> Table:
    segmentation = _mapping(
        _first(diagnosis, ("segmentation", "anatomy", "anatomical"), {})
    )
    classification = _mapping(_first(diagnosis, ("classification", "classifier"), {}))
    fusion = _mapping(_first(diagnosis, ("fusion", "decision_support", "trust"), {}))

    disc_pixels = _first(
        diagnosis,
        ("disc_pixels", "disc_area_pixels"),
        _first(segmentation, ("disc_pixels", "disc_area_pixels", "area_pixels")),
    )
    cup_pixels = _first(
        diagnosis,
        ("cup_pixels", "cup_area_pixels"),
        _first(segmentation, ("cup_pixels", "cup_area_pixels", "area_pixels")),
    )
    cdr = _first(
        diagnosis,
        ("cdr", "cup_to_disc_ratio"),
        _first(
            segmentation,
            ("cdr", "cup_to_disc_ratio"),
            _first(fusion, ("cdr", "cup_to_disc_ratio")),
        ),
    )
    vertical_cdr = _first(segmentation, ("vertical_cdr",), None)
    area_cdr = _first(segmentation, ("area_cdr",), None)
    glaucoma_probability = _first(
        classification,
        ("glaucoma_probability", "glaucoma_prob", "probability"),
        _first(diagnosis, ("glaucoma_probability", "glaucoma_prob")),
    )
    normal_probability = _first(
        classification,
        ("normal_probability", "normal_prob"),
        _first(diagnosis, ("normal_probability", "normal_prob")),
    )
    confidence = _first(
        classification,
        ("confidence", "max_probability", "classification_confidence"),
        _first(diagnosis, ("confidence", "classification_confidence")),
    )
    predicted_label = _first(
        classification,
        ("label", "prediction", "class_name"),
        _first(diagnosis, ("prediction", "classification_label")),
    )
    iqa_metrics = _mapping(iqa.get("metrics"))
    blur_context = "Minimum required: 30.0"

    cdr_numeric = _safe_float(cdr)
    if cdr_numeric is None:
        cdr_interpretation = "Not available"
    elif cdr_numeric > 0.6:
        cdr_interpretation = "Above pipeline high-CDR threshold"
    elif cdr_numeric <= 0.3:
        cdr_interpretation = "At or below pipeline low-CDR threshold"
    else:
        cdr_interpretation = "Intermediate pipeline range"

    metrics = [
        (
            "Optic disc area",
            f"{_safe_int(disc_pixels):,} px"
            if _safe_int(disc_pixels) is not None
            else "Not available",
            "Largest connected segmented disc region",
        ),
        (
            "Optic cup area",
            f"{_safe_int(cup_pixels):,} px"
            if _safe_int(cup_pixels) is not None
            else "Not available",
            "Largest connected segmented cup region",
        ),
        ("Cup-to-disc ratio (CDR)", _decimal(cdr), cdr_interpretation),
        (
            "Vertical CDR",
            _decimal(vertical_cdr),
            "Cup height / disc height",
        ),
        (
            "Area CDR",
            _decimal(area_cdr),
            "sqrt(cup area / disc area)",
        ),
        (
            "EfficientNet prediction",
            _text(predicted_label, max_length=50),
            "Model output; not a standalone diagnosis",
        ),
        (
            "EfficientNet confidence",
            _percentage(confidence),
            "Maximum softmax probability",
        ),
        (
            "Glaucoma probability",
            _percentage(glaucoma_probability),
            "Classifier probability output",
        ),
        (
            "Normal probability",
            _percentage(normal_probability),
            "Classifier probability output",
        ),
        (
            "IQA Laplacian variance",
            _decimal(iqa_metrics.get("laplacian_variance"), 2),
            blur_context,
        ),
        (
            "IQA brightness mean",
            _decimal(iqa_metrics.get("mean_brightness"), 2),
            "Accepted range: 25-215",
        ),
        (
            "IQA RMS contrast",
            _decimal(iqa_metrics.get("rms_contrast"), 2),
            "Minimum required: 12",
        ),
        (
            "IQA resolution",
            _text(iqa_metrics.get("resolution"), max_length=30),
            "Minimum required: 300x300",
        ),
    ]
    data = [
        [
            Paragraph("Metric", styles["TableHeader"]),
            Paragraph("Value", styles["TableHeader"]),
            Paragraph("Context", styles["TableHeader"]),
        ]
    ]
    data.extend(
        [
            Paragraph(_text(label, max_length=80), styles["TableLabel"]),
            Paragraph(_text(value, max_length=100), styles["TableValue"]),
            Paragraph(_text(context, max_length=140), styles["TableMuted"]),
        ]
        for label, value, context in metrics
    )
    table = Table(
        data, colWidths=[52 * mm, 38 * mm, 83 * mm], repeatRows=1, hAlign="LEFT"
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [WHITE, colors.HexColor("#F8FAFC")],
                ),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _recommendations(
    report: Mapping[str, Any], styles: dict[str, ParagraphStyle]
) -> list[Any]:
    raw_recommendations = report.get("recommendations", [])
    if isinstance(raw_recommendations, str):
        recommendations = [raw_recommendations]
    elif isinstance(raw_recommendations, Sequence):
        recommendations = [item for item in raw_recommendations if item is not None]
    else:
        recommendations = []

    if not recommendations:
        recommendations = [
            "No automated recommendation was supplied; clinician review is required."
        ]

    story: list[Any] = [Paragraph("Clinical Recommendations", styles["SectionTitle"])]
    for index, recommendation in enumerate(recommendations[:25], start=1):
        story.append(
            Paragraph(
                f'<font color="#2563EB"><b>{index}.</b></font> '
                f"{_text(recommendation, max_length=1000)}",
                styles["Body"],
            )
        )
        story.append(Spacer(1, 2.5 * mm))
    return story


def _signoff_panel(
    report: Mapping[str, Any], styles: dict[str, ParagraphStyle]
) -> Table:
    signoff = _mapping(report.get("signoff"))
    decision = _text(signoff.get("decision"), max_length=40).replace("_", " ").title()
    signed_at = (
        _format_datetime(signoff.get("signed_at"))
        if signoff.get("signed_at")
        else "________________"
    )
    clinician = _text(signoff.get("clinician_name"), max_length=120)
    credentials = _text(signoff.get("credentials"), max_length=80)
    review_decision = (
        "[ ] Agree&nbsp;&nbsp;&nbsp;[ ] Disagree&nbsp;&nbsp;&nbsp;[ ] Further review"
        if not signoff.get("decision")
        else _text(decision, max_length=80)
    )

    data = [
        [
            Paragraph("Reviewing clinician", styles["TableLabel"]),
            Paragraph(clinician, styles["TableValue"]),
            Paragraph("Date / time", styles["TableLabel"]),
            Paragraph(_text(signed_at, max_length=80), styles["TableValue"]),
        ],
        [
            Paragraph("Credentials", styles["TableLabel"]),
            Paragraph(credentials, styles["TableValue"]),
            Paragraph("Decision", styles["TableLabel"]),
            Paragraph(review_decision, styles["TableValue"]),
        ],
        [
            Paragraph("Clinician signature", styles["TableLabel"]),
            Paragraph("________________________________________", styles["Signature"]),
            Paragraph("Supervising clinician", styles["TableLabel"]),
            Paragraph("________________________________________", styles["Signature"]),
        ],
    ]
    table = Table(data, colWidths=[32 * mm, 58 * mm, 32 * mm, 51 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_SLATE),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_SLATE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def _build_styles() -> dict[str, ParagraphStyle]:
    sample = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle(
            "ReportTitle",
            parent=sample["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=2 * mm,
        ),
        "Subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=SLATE,
            spaceAfter=4 * mm,
        ),
        "SectionTitle": ParagraphStyle(
            "SectionTitle",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=NAVY,
            spaceBefore=5 * mm,
            spaceAfter=2.5 * mm,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=8.7,
            leading=12,
            textColor=colors.HexColor("#243B53"),
            spaceAfter=1.5 * mm,
        ),
        "Small": ParagraphStyle(
            "Small",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9,
            textColor=SLATE,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=WHITE,
        ),
        "TableLabel": ParagraphStyle(
            "TableLabel",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9.5,
            textColor=NAVY,
        ),
        "TableValue": ParagraphStyle(
            "TableValue",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#243B53"),
        ),
        "TableMuted": ParagraphStyle(
            "TableMuted",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.5,
            textColor=SLATE,
        ),
        "SummaryValue": ParagraphStyle(
            "SummaryValue",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=21,
            alignment=TA_CENTER,
        ),
        "SummaryStatus": ParagraphStyle(
            "SummaryStatus",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=11,
            alignment=TA_CENTER,
        ),
        "SummaryStatusNote": ParagraphStyle(
            "SummaryStatusNote",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9,
            textColor=SLATE,
            alignment=TA_CENTER,
        ),
        "PanelTitle": ParagraphStyle(
            "PanelTitle",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=3 * mm,
        ),
        "Placeholder": ParagraphStyle(
            "Placeholder",
            parent=sample["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "Signature": ParagraphStyle(
            "Signature",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=14,
            textColor=colors.HexColor("#243B53"),
        ),
        "Disclaimer": ParagraphStyle(
            "Disclaimer",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9.5,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "RightSmall": ParagraphStyle(
            "RightSmall",
            parent=sample["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=HIGH_RISK,
            alignment=TA_RIGHT,
        ),
    }


def _page_decoration(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setTitle("Glaucoma CAD Clinical Decision Support Report")
    canvas.setAuthor("Glaucoma-CAD Multi-Evidence AI Clinical Support")
    canvas.setSubject("AI-assisted glaucoma image analysis for clinician review")

    width, height = A4
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(
        document.leftMargin,
        height - 13 * mm,
        width - document.rightMargin,
        height - 13 * mm,
    )
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        document.leftMargin, 9 * mm, "CONFIDENTIAL - FOR QUALIFIED CLINICIAN REVIEW"
    )
    canvas.drawRightString(
        width - document.rightMargin,
        9 * mm,
        f"Page {canvas.getPageNumber()}",
    )
    canvas.restoreState()


def generate_clinical_pdf(report: dict[str, Any]) -> bytes:
    """Build a styled clinical PDF from a validated diagnostic payload.

    The function accepts the JSON-compatible dictionary produced by the
    analysis endpoint. Missing optional evidence is represented explicitly in
    the report rather than causing generation to fail.

    Args:
        report: Diagnostic analysis payload.

    Returns:
        Complete PDF document bytes.

    Raises:
        ValueError: If ``report`` is not a mapping/object.
    """

    if not isinstance(report, Mapping):
        raise TypeError("Report payload must be a JSON object")

    diagnosis = _mapping(report.get("diagnosis"))
    iqa = _mapping(report.get("iqa"))
    artifacts = _mapping(report.get("artifacts"))
    styles = _build_styles()
    content_width = A4[0] - 28 * mm

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=18 * mm,
        bottomMargin=16 * mm,
        title="Glaucoma CAD Clinical Decision Support Report",
        author="Glaucoma-CAD Multi-Evidence AI Clinical Support",
    )

    story: list[Any] = [
        Table(
            [
                [
                    Paragraph(
                        "Glaucoma-CAD Clinical Decision Support Report", styles["Title"]
                    ),
                    Paragraph("DRAFT<br/>FOR CLINICIAN REVIEW", styles["RightSmall"]),
                ]
            ],
            colWidths=[content_width - 35 * mm, 35 * mm],
        ),
        Paragraph(
            "Multi-evidence AI analysis: image quality, optic-disc/cup segmentation, "
            "EfficientNet classification, and trust-aware decision fusion.",
            styles["Subtitle"],
        ),
        HRFlowable(width="100%", thickness=1.2, color=BLUE, spaceAfter=4 * mm),
        _metadata_table(report, styles),
        Spacer(1, 5 * mm),
        _summary_panel(diagnosis, iqa, styles, content_width),
        Paragraph("Visual Evidence", styles["SectionTitle"]),
    ]

    panel_gap = 3 * mm
    panel_width = (content_width - 2 * panel_gap) / 3
    visual_row = [
        _visual_panel(
            "Original Fundus", artifacts.get("original_image"), panel_width, styles
        ),
        _visual_panel(
            "Disc / Cup Segmentation",
            artifacts.get("segmentation_overlay"),
            panel_width,
            styles,
        ),
        _visual_panel(
            "Explainable AI",
            artifacts.get("layercam_heatmap_base64") or artifacts.get("activation_map"),
            panel_width,
            styles,
        ),
    ]
    visual_table = Table(
        [visual_row], colWidths=[panel_width, panel_width, panel_width], hAlign="LEFT"
    )
    visual_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (0, -1), 0),
                ("RIGHTPADDING", (-1, 0), (-1, -1), 0),
                ("LEFTPADDING", (1, 0), (1, -1), panel_gap / 2),
                ("RIGHTPADDING", (1, 0), (1, -1), panel_gap / 2),
            ]
        )
    )
    visual_caption = Table(
        [
            [
                "",
                "",
                Paragraph("LayerCAM Feature Activation Map", styles["PanelTitle"]),
            ]
        ],
        colWidths=[panel_width, panel_width, panel_width],
        hAlign="LEFT",
    )
    visual_caption.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 2 * mm),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.extend(
        [
            visual_table,
            visual_caption,
            Spacer(1, 3 * mm),
            Paragraph("Diagnostic Metrics", styles["SectionTitle"]),
            _metrics_table(diagnosis, iqa, styles),
            CondPageBreak(65 * mm),
            Paragraph("Decision Support and Clinical Review", styles["Title"]),
            HRFlowable(width="100%", thickness=1.2, color=BLUE, spaceAfter=5 * mm),
        ]
    )
    story.extend(_recommendations(report, styles))

    fusion = _mapping(_first(diagnosis, ("fusion", "decision_support", "trust"), {}))
    explanation = _first(
        diagnosis,
        ("decision_explanation", "fusion_explanation", "clinical_rationale"),
        _first(fusion, ("decision_explanation", "explanation", "clinical_rationale")),
    )
    uncertainty_reasons = _first(
        diagnosis,
        ("uncertainty_reasons", "warning_reasons"),
        _first(fusion, ("uncertainty_reasons", "warning_reasons")),
    )
    if explanation is not None:
        story.extend(
            [
                Paragraph("Fusion Rationale", styles["SectionTitle"]),
                Paragraph(_text(explanation, max_length=2000), styles["Body"]),
            ]
        )
    if uncertainty_reasons:
        reasons = (
            uncertainty_reasons
            if isinstance(uncertainty_reasons, Sequence)
            and not isinstance(uncertainty_reasons, str)
            else [uncertainty_reasons]
        )
        story.append(Paragraph("Uncertainty Flags", styles["SectionTitle"]))
        for reason in list(reasons)[:20]:
            story.append(
                Paragraph(f"• {_text(reason, max_length=500)}", styles["Body"])
            )

    iqa_reasons = iqa.get("rejection_reasons", [])
    if iqa_reasons and not iqa.get("passed", False):
        story.append(Paragraph("IQA Rejection Reasons", styles["SectionTitle"]))
        for reason in list(iqa_reasons)[:20]:
            story.append(
                Paragraph(f"• {_text(reason, max_length=500)}", styles["Body"])
            )

    story.extend(
        [
            Spacer(1, 3 * mm),
            KeepTogether(
                [
                    Paragraph("Model Traceability", styles["SectionTitle"]),
                    Paragraph(
                        " &nbsp; ".join(
                            f"<b>{_text(key, max_length=50)}:</b> {_text(value, max_length=120)}"
                            for key, value in _mapping(
                                report.get("model_versions")
                            ).items()
                        )
                        or "Model version metadata was not supplied.",
                        styles["Small"],
                    ),
                ]
            ),
            Paragraph("Clinician Sign-off", styles["SectionTitle"]),
            _signoff_panel(report, styles),
            Spacer(1, 5 * mm),
            Table(
                [
                    [
                        Paragraph("Important Clinical Notice", styles["TableLabel"]),
                        Paragraph(
                            _text(report.get("disclaimer"), max_length=1000),
                            styles["Disclaimer"],
                        ),
                    ]
                ],
                colWidths=[42 * mm, content_width - 42 * mm],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
                        ("BOX", (0, 0), (-1, -1), 0.7, MODERATE_RISK),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                ),
            ),
        ]
    )

    document.build(story, onFirstPage=_page_decoration, onLaterPages=_page_decoration)
    return output.getvalue()
