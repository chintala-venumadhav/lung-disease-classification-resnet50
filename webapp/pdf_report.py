"""
pdf_report.py
-------------
Generate downloadable PDF reports for chest X-ray predictions using ReportLab.
"""

import io
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_prediction_pdf(record, upload_path=None, gradcam_path=None):
    """
    Build a PDF report in memory for a prediction record dict.
    Returns bytes of the generated PDF.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"Chest X-Ray Report #{record['id']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=12,
        spaceAfter=6,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        leading=12,
    )

    story = []
    story.append(Paragraph("Lung Disease Classification — Chest X-Ray Report", title_style))
    story.append(Paragraph("Educational &amp; Research Analysis Summary (ResNet50)", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Metadata Table
    meta_rows = [
        ["Report ID", f"#{record['id']}", "Timestamp", record["created_at"]],
        ["Source File", record["original_filename"], "Model", record["model_name"]],
        [
            "Predicted Class",
            record["predicted_class"].replace("_", " "),
            "Confidence",
            f"{record['confidence']:.2f}%",
        ],
        [
            "Image Quality",
            f"{record['quality_status'].upper()} ({record['quality_score']}/100)",
            "Modality",
            "Chest X-Ray",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[3.3 * cm, 5.4 * cm, 3.0 * cm, 5.4 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)

    # Images side-by-side
    img_cells = []
    img_labels = []
    if upload_path and os.path.exists(upload_path):
        img_labels.append("Uploaded Chest X-Ray")
        img_cells.append(RLImage(upload_path, width=7.2 * cm, height=7.2 * cm, kind="proportional"))
    if gradcam_path and os.path.exists(gradcam_path):
        img_labels.append("Grad-CAM Attention Heatmap")
        img_cells.append(RLImage(gradcam_path, width=7.2 * cm, height=7.2 * cm, kind="proportional"))

    if img_cells:
        story.append(Paragraph("Visual Inspection &amp; Grad-CAM", section_style))
        img_table = Table([img_labels, img_cells], colWidths=[8.5 * cm] * len(img_cells))
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(img_table)

    # Class Probabilities Table
    story.append(Paragraph("All 4 Class Prediction Scores", section_style))
    prob_rows = [["Class", "Probability (%)"]]
    for cls_name, prob in record.get("probabilities", {}).items():
        prob_rows.append([cls_name.replace("_", " "), f"{float(prob):.2f}%"])

    prob_table = Table(prob_rows, colWidths=[10.0 * cm, 7.1 * cm])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(prob_table)

    # Quality Warnings if present
    warnings = record.get("quality_warnings") or []
    if warnings:
        story.append(Paragraph("Image Quality Advisories", section_style))
        for w in warnings:
            story.append(Paragraph(f"&bull; {w}", styles["Normal"]))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report is generated by an educational deep-learning model "
            "(ResNet50 trained on chest X-ray images). It is NOT a certified medical diagnosis "
            "and must not be used for clinical decision-making. Always consult a qualified "
            "radiologist or physician for medical evaluation.",
            disclaimer_style,
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
