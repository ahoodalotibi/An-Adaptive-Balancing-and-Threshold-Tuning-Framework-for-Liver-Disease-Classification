"""PDF report for one assessment (reportlab). Supports Arabic names/notes (shaping + bidi)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.charts import gauge_png, shap_png
from core.constants import DISPLAY_NAMES, ORIGINAL_FEATURES, UNITS

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT, FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"
if FONT not in pdfmetrics.getRegisteredFontNames():
    pdfmetrics.registerFont(TTFont(FONT, str(_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(_FONT_DIR / "DejaVuSans-Bold.ttf")))

_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def rtl(text) -> str:
    """Shape Arabic letters and reorder for display; other text is returned unchanged."""
    s = "" if text is None else str(text)
    if not _ARABIC.search(s):
        return s
    import arabic_reshaper
    from bidi.algorithm import get_display

    return get_display(arabic_reshaper.reshape(s))


def _p(text, style) -> Paragraph:
    return Paragraph(escape(rtl(text)).replace("\n", "<br/>"), style)


def build_pdf(*, patient: dict, assessment: dict, contributions: list[dict], words: list[str], card: dict,
              disclaimer: str, low_label: str, high_label: str) -> bytes:
    """All arguments are plain dicts/lists prepared by the UI from the stored assessment."""
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName=FONT, fontSize=9, leading=12, alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", parent=body, fontName=FONT_BOLD, fontSize=15, leading=19, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=body, fontName=FONT_BOLD, fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=1)
    warn = ParagraphStyle("warn", parent=body, fontName=FONT_BOLD, textColor=colors.HexColor("#8a1c1c"))

    def table(rows, widths, header=True):
        t = Table([[c if isinstance(c, Paragraph) else _p(c, body) for c in r] for r in rows], colWidths=widths)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")))
        t.setStyle(TableStyle(style))
        return t

    story = [
        _p("Liver Disease Screening – Assessment Report", h1),
        Table([[_p(disclaimer, warn)]], colWidths=[180 * mm],
              style=TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#8a1c1c")),
                                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf1f1")),
                                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])),
        Spacer(1, 6),
        _p("Patient", h2),
        table([
            ["Full name", patient["full_name"], "Record number", patient["record_number"]],
            ["Date of birth / age", patient["dob_or_age"], "Gender", patient["gender"]],
            ["Phone", patient.get("phone") or "—", "Patient notes", patient.get("notes") or "—"],
        ], [32 * mm, 58 * mm, 32 * mm, 58 * mm], header=False),
        _p("Assessment", h2),
        table([
            ["Assessment ID", str(assessment["id"]), "Date (UTC)", assessment["created_at"]],
            ["Doctor", assessment["doctor"], "Model version", assessment["model_version"]],
        ], [32 * mm, 58 * mm, 32 * mm, 58 * mm], header=False),
    ]

    ranges = card.get("training_ranges", {})
    required = set(card.get("required_inputs", []))
    lab_rows = [["Test", "Value", "Unit", "Used by model", "Training range"]]
    for col in ORIGINAL_FEATURES:
        if col == "Gender":
            continue
        v = assessment["inputs"].get(col)
        if v is None:
            continue
        r = ranges.get(col)
        lab_rows.append([DISPLAY_NAMES.get(col, col), f"{v:,.4g}", UNITS.get(col, ""), "yes" if col in required else "no (stored only)",
                         f"{r['min']:,.4g} – {r['max']:,.4g}" if r else "—"])
    story += [_p("Laboratory results", h2), table(lab_rows, [52 * mm, 24 * mm, 18 * mm, 36 * mm, 50 * mm])]

    score, thr = assessment["risk_score"], assessment["threshold"]
    story += [
        _p("Result", h2),
        table([
            ["Model risk score", f"{score:.1%}", "Decision threshold", f"{thr:.2f}"],
            ["Classification", assessment["predicted_class"], "Risk level", assessment["risk_level"]],
        ], [36 * mm, 54 * mm, 36 * mm, 54 * mm], header=False),
        Spacer(1, 4),
        Image(io.BytesIO(gauge_png(score, thr, low_label, high_label)), width=180 * mm, height=180 * mm * 1.35 / 7.2),
        _p(card.get("score_note", ""), small),
        _p("Explanation (SHAP)", h2),
        Image(io.BytesIO(shap_png(contributions, assessment["shap_base_value"], score)),
              width=170 * mm, height=170 * mm * (0.55 * len(contributions) + 1.3) / 7.2),
    ]
    story += [_p("• " + w, body) for w in words]
    story.append(_p("Contributions are SHAP values on the risk-score scale, relative to the average score of a reference "
                    "sample of the training data; they add up to the difference between this patient's score and that average.", small))

    if assessment.get("warnings"):
        story += [_p("Input warnings", h2)] + [_p("• " + w, body) for w in assessment["warnings"]]
    if assessment.get("clinical_notes"):
        story += [_p("Clinical notes", h2), _p(assessment["clinical_notes"], body)]

    tm = card.get("test_metrics", {})
    if tm:
        ds = card.get("dataset", {})
        story += [_p("About the model", h2), _p(
            f"{card.get('display_name', card.get('model_version'))}. Features: {', '.join(card.get('selected_features', []))}. "
            f"Balancing: {card.get('balancing_method')}. Threshold {card.get('threshold', 0):.2f} ({card.get('threshold_rule')}). "
            f"Held-out test set ({ds.get('test_rows', '?')} patients): recall {tm['Recall']:.3f}, specificity {tm['Specificity']:.3f}, "
            f"accuracy {tm['Accuracy']:.3f}, MCC {tm['MCC']:.3f}, ROC-AUC {tm['ROC_AUC']:.3f}.", small)]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title="Liver screening assessment", author="Liver Screening Decision Support")

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setFont(FONT, 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(15 * mm, 8 * mm, rtl(disclaimer))
        canvas.drawRightString(195 * mm, 8 * mm, f"Page {_doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
