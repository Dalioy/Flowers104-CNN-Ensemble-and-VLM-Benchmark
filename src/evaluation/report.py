"""Comprehensive technical PDF report builder using ReportLab."""
from pathlib import Path
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak,
)


def _fmt(value, digits=4):
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _styled_table(rows, col_widths=None, header_color="#1f3552"):
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b8c2cc")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    report_path,
    comparison,
    registry=None,
    inspection=None,
    qwen_status=None,
    figures_dir=None,
    predictions_dir=None,
    class_names=None,
):
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3552"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2c4a6e"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=6)
    small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#4a5568"))

    story = []

    # Title Page / Header
    story.append(Paragraph("Flower Classification — Final Technical Report", styles["Title"]))
    story.append(Paragraph("Petals to the Metal (104 Numeric Flower Classes) | PyTorch &amp; Qwen2.5-VL-3B", h2))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "This report is generated programmatically from persisted experiment artifacts (registry, metrics, "
            "confusion matrices, and figures). Incomplete or unexecuted runs are explicitly labeled as such "
            "rather than imputed or fabricated.",
            small,
        )
    )
    story.append(Spacer(1, 10))

    # 1. Executive Summary & Test Comparison
    story.append(Paragraph("1. Final Test Performance Summary", h1))
    test_rows = [["Approach", "Status", "Accuracy", "Macro F1", "Macro Prec.", "Macro Rec.", "Inference (s)"]]
    order = ["custom_cnn", "vgg16", "resnet50", "googlenet", "cnn_ensemble", "qwen_vl"]
    for name in order:
        item = (comparison or {}).get(name)
        if item and item.get("accuracy") is not None:
            test_rows.append(
                [
                    name,
                    "Evaluated",
                    _fmt(item.get("accuracy")),
                    _fmt(item.get("macro_f1")),
                    _fmt(item.get("macro_precision")),
                    _fmt(item.get("macro_recall")),
                    _fmt(item.get("inference_seconds"), 2),
                ]
            )
        else:
            status = item.get("status", "Incomplete") if isinstance(item, dict) else "Incomplete"
            test_rows.append([name, status, "—", "—", "—", "—", "—"])
    story.append(_styled_table(test_rows))
    story.append(Spacer(1, 10))

    # 2. Methodology & Dataset
    story.append(Paragraph("2. Methodology, Dataset &amp; Preprocessing", h1))
    if inspection and "splits" in inspection:
        ds_rows = [["Split", "Readable Images", "Corrupt Excluded", "Numeric Labels"]]
        for sp, info in inspection["splits"].items():
            ds_rows.append(
                [
                    sp,
                    str(info.get("readable_images", "—")),
                    str(info.get("corrupt_images", "—")),
                    "Yes" if info.get("has_labels", True) else "No",
                ]
            )
        story.append(_styled_table(ds_rows))
        story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Splitting &amp; Leakage Prevention:</b> The training folder is split 80/20 using stratified sampling "
            "(fixed seed=42) and persisted in <i>logs/split_indices.json</i>. All checkpoints, learning-rate decisions, "
            "prompt selection, and ensemble composition use the validation split only. Data augmentation "
            "(RandomHorizontalFlip, RandomRotation(15°), ColorJitter) is applied exclusively to training batches. "
            "Custom CNN uses (0.5, 0.5, 0.5) normalization; ImageNet-pretrained models (VGG16, ResNet50, GoogLeNet) "
            "use ImageNet mean/std both during training and during standalone/ensemble evaluation.",
            body,
        )
    )

    # 3. Architectures & Trainable Layers
    story.append(Paragraph("3. Architectures &amp; Selective Fine-Tuning Strategy", h1))
    arch_rows = [
        ["Model", "Type", "Normalization", "Stage 1 (Frozen)", "Stage 2 (Fine-Tune)", "Why These Layers?"],
        [
            "Custom CNN",
            "From scratch (4 ConvBlocks + GAP)",
            "Mean/Std 0.5",
            "All layers trainable",
            "N/A",
            "Learns flower color/petal features end-to-end as a baseline.",
        ],
        [
            "VGG16",
            "Pretrained ImageNet",
            "ImageNet",
            "classifier only (dropout tunable)",
            "features[24:] + classifier",
            "Final conv block encodes high-level petal/shape semantics; earlier blocks stay generic.",
        ],
        [
            "ResNet50",
            "Pretrained ImageNet",
            "ImageNet",
            "fc head (dropout + Linear)",
            "layer4 + fc",
            "layer4 captures task-specific spatial structures while preserving residual low-level filters.",
        ],
        [
            "GoogLeNet",
            "Pretrained ImageNet",
            "ImageNet + transform_input=True",
            "fc (+ aux heads if present)",
            "inception5a, inception5b + fc",
            "Top inception modules specialize multi-scale flower features before classification.",
        ],
        [
            "Qwen2.5-VL-3B",
            "Zero-shot VLM",
            "Processor internal",
            "No training (zero-shot)",
            "Prompt selection on val subset",
            "Benchmarks general vision-language reasoning without gradient updates.",
        ],
    ]
    story.append(_styled_table(arch_rows, col_widths=[2.3 * cm, 2.9 * cm, 2.5 * cm, 2.9 * cm, 3.0 * cm, 4.0 * cm]))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Two-Stage Transfer Learning &amp; BatchNorm Stability:</b> Pretrained models first train the "
            "randomly initialized classification head with a frozen backbone (LR 1e-3 or 3e-4). Fine-tuning then "
            "loads the best frozen checkpoint and unfreezes only the top semantic block(s) at a lower learning rate "
            "(1e-4 or 3e-5) to prevent catastrophic forgetting. During training, frozen BatchNorm layers are kept "
            "in <i>eval()</i> mode so ImageNet running mean/variance statistics do not drift.",
            body,
        )
    )

    # 4. Complete Experiment Comparison Table
    story.append(Paragraph("4. Experiment Ablation Table (Isolated Hyperparameters)", h1))
    if registry:
        exp_rows = [["Model", "Stage", "Aug", "LR", "Drop", "BS", "Best Val Acc", "Status"]]
        for eid, item in sorted(registry.items(), key=lambda kv: (kv[1].get("model", ""), kv[1].get("updated_at", ""))):
            cfg = item.get("config", {})
            stage = "N/A" if cfg.get("model") == "custom_cnn" else ("fine_tune" if cfg.get("fine_tune") else "frozen")
            exp_rows.append(
                [
                    str(cfg.get("model", item.get("model", "—"))),
                    stage,
                    str(cfg.get("augmentation", "—")),
                    str(cfg.get("lr", "—")),
                    str(cfg.get("dropout", "—")),
                    str(cfg.get("batch_size", "—")),
                    _fmt(item.get("best_val_accuracy")),
                    str(item.get("status", "—")),
                ]
            )
        story.append(_styled_table(exp_rows))
    else:
        story.append(Paragraph("No completed experiments found in <i>logs/experiment_registry.json</i> yet.", body))

    # 5. Qwen2.5-VL Prompt Strategy & Resources
    story.append(Paragraph("5. Qwen2.5-VL-3B Prompting &amp; Resource Requirements", h1))
    if qwen_status and qwen_status.get("status") == "Validation Completed":
        q_rows = [["Strategy", "Sample Size", "Accuracy", "Macro F1", "Invalid Outputs", "Invalid Rate", "Time (s)"]]
        for strat, met in qwen_status.get("validation", {}).items():
            q_rows.append(
                [
                    strat,
                    str(met.get("images", "—")),
                    _fmt(met.get("accuracy")),
                    _fmt(met.get("macro_f1")),
                    str(met.get("invalid_outputs", "—")),
                    _fmt(met.get("invalid_output_rate")),
                    _fmt(met.get("total_inference_seconds"), 1),
                ]
            )
        story.append(_styled_table(q_rows))
        story.append(
            Paragraph(
                f"<b>Selected Prompt (on validation):</b> {qwen_status.get('selected_prompt', '—')}. "
                "The parser accepts both numeric class IDs (0–103) and exact/contained class names to ensure "
                "a fair comparison between basic and constrained prompts.",
                body,
            )
        )
    else:
        story.append(
            Paragraph(
                "Qwen2.5-VL-3B validation has not completed yet. It requires a modern Transformers installation, "
                "accelerate, qwen-vl-utils, and a GPU with sufficient VRAM (~6–8 GB in FP16 for 3B parameters). "
                "Because autoregressive VLM decoding is much slower than CNN forward passes, prompt selection uses "
                "a reproducible stratified validation subset (default 500 images) before evaluating on test.",
                body,
            )
        )

    # 6. Error Analysis & Figures
    story.append(Paragraph("6. Error Analysis &amp; Most Confused Classes", h1))
    any_pred = False
    if predictions_dir and Path(predictions_dir).exists():
        for model_key in ["custom_cnn", "vgg16", "resnet50", "googlenet", "cnn_ensemble", "qwen_vl"]:
            pf = Path(predictions_dir) / f"{model_key}_test.json"
            if not pf.exists():
                continue
            data = json.loads(pf.read_text(encoding="utf-8"))
            pairs = data.get("most_confused_pairs", [])[:5]
            if pairs:
                any_pred = True
                story.append(Paragraph(f"Top confused pairs — {model_key}", h2))
                p_rows = [["Count", "Actual", "Predicted"]]
                for p in pairs:
                    a_name = p.get("actual_name") or (class_names[p["actual"]] if class_names and 0 <= p["actual"] < len(class_names) else str(p["actual"]))
                    pr_name = p.get("predicted_name") or (class_names[p["predicted"]] if class_names and 0 <= p["predicted"] < len(class_names) else str(p["predicted"]))
                    p_rows.append([str(p["count"]), f"{p['actual']}: {a_name}", f"{p['predicted']}: {pr_name}"])
                story.append(_styled_table(p_rows))
                story.append(Spacer(1, 6))
    if not any_pred:
        story.append(
            Paragraph(
                "Most confused class pairs will populate automatically after test evaluation JSON files are written "
                "to <i>results/predictions/</i>.",
                body,
            )
        )

    # Embed comparison chart if present
    if figures_dir and Path(figures_dir).exists():
        comp_fig = Path(figures_dir) / "test_accuracy_comparison.png"
        if comp_fig.exists():
            story.append(Spacer(1, 6))
            story.append(RLImage(str(comp_fig), width=14 * cm, height=6.5 * cm, kind="proportional"))

    # 7. Limitations
    story.append(PageBreak())
    story.append(Paragraph("7. Limitations &amp; Reproducibility Notes", h1))
    story.append(
        Paragraph(
            "• <b>Labeled Test Requirement:</b> Quantitative test evaluation requires class-labeled folders "
            "<i>data/test/0..103</i>. If an unlabeled Kaggle test folder is supplied, predictions can still be "
            "generated for inspection, but accuracy/F1 cannot be computed.<br/>"
            "• <b>Compute &amp; Runtime:</b> Training 4 CNN families with multiple isolated ablations plus running "
            "Qwen2.5-VL-3B requires a GPU runtime (e.g., Colab T4/A100). Epoch-level checkpoints (<i>latest.pt</i>) "
            "enable recovery if a session disconnects.<br/>"
            "• <b>Pretrained Weights Access:</b> First-time execution downloads ImageNet weights from torchvision "
            "and Qwen2.5-VL-3B weights from Hugging Face.<br/>"
            "• <b>Single-Seed Runs:</b> Experiments use fixed seed=42 for reproducibility; multi-seed variance "
            "intervals are left for future work.",
            body,
        )
    )

    SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    ).build(story)
    return str(report_path)
