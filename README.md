# Flower Classification — Petals to the Metal (104 classes)

A Colab-first, Drive-persisted PyTorch project comparing a custom CNN, ImageNet-pretrained VGG16/ResNet50/GoogLeNet (two-stage: frozen head first, then selective fine-tuning from the best frozen checkpoint), Qwen2.5-VL-3B zero-shot classification, and probability-averaging CNN ensembles.

## 1. Dataset placement

Upload the original dataset without renaming or modifying it:

```text
Flower-Classification/
└── data/
    ├── train/0/ ... train/103/
    └── test/0/  ... test/103/
```

Folder names must be numeric IDs `0` through `103` for labeled evaluation. If an unlabeled Kaggle test folder is supplied instead, the loader detects it automatically, warns clearly, and skips labeled test metrics.

`logs/class_mapping.json` is generated from `logs/class_names.json`; the numeric IDs `0..103` remain canonical and are never inferred from alphabetical sorting. Corrupt images are reported and excluded from readable-image datasets/splits.

**Drive I/O speedup:** Set `COPY_DATA_TO_LOCAL = True` in Section 1 of `main.ipynb` to copy the dataset once to `/content/flower_data_local` for faster training and evaluation.

## 2. Google Drive and Colab

1. Upload the complete `Flower-Classification` folder to `MyDrive`.
2. Upload your dataset into its `data/train` and `data/test` folders.
3. Open `main.ipynb` with Google Colab (for training, evaluation, and PDF report generation).
4. Open `inference.ipynb` with Google Colab to run single-image predictions using any saved CNN checkpoint, the frozen ensemble, or Qwen2.5-VL.

## 3. Execution order

Recommended order: setup → optional local copy → dataset inspection → split/preprocessing → Custom CNN → VGG16 → ResNet50 → GoogLeNet → Qwen2.5-VL → CNN Ensemble → final test evaluation (metrics + confusion matrices + error analysis for all 5 models & ensemble) → comparison table/charts → PDF technical report.

## 4. Reproducible splits and isolated ablations

- Stratified 80/20 split (`seed=42`) saved in `logs/split_indices.json`.
- **Custom CNN ablations (one factor at a time):**
  1. Augmentation (`False` vs `True`) at fixed `lr=1e-3, dropout=0.35`.
  2. Learning rate (`3e-4` vs `1e-3`) at fixed `aug=True, dropout=0.35`.
  3. Dropout (`0.25` vs `0.45`) at fixed `aug=True, lr=1e-3`.
- **Pretrained CNNs (two-stage transfer learning, isolated LR):**
  1. Stage 1 — Frozen backbone (`lr=1e-3` vs `lr=3e-4`, fixed batch size and dropout).
  2. Stage 2 — Selective fine-tuning starting from the **best frozen checkpoint** (`lr=1e-4` vs `lr=3e-5`, fixed batch size and dropout).
  - Frozen `BatchNorm` layers remain in `eval()` mode during training so pretrained running statistics do not drift.
  - GoogLeNet checkpoints explicitly preserve `transform_input=True` and `aux_logits` state so `load_state_dict` never mismatches.
  - Custom CNN uses `(0.5, 0.5, 0.5)` normalization everywhere (including inside the ensemble); pretrained CNNs use ImageNet normalization.

## 5. Qwen2.5-VL Zero-Shot

Default model: `Qwen/Qwen2.5-VL-3B-Instruct`.
- Prompt selection (`basic` vs `constrained`) runs on a reproducible stratified validation subset (`qwen_val_sample_size=500` by default; set to `0` for full validation) to keep Colab runtime practical.
- The parser accepts **both numeric class IDs (0–103) and class names** (case-insensitive, longest match first) so prompt comparisons are fair while still tracking `invalid_outputs` and `invalid_output_rate`.
- Full evaluation saves metrics, inference time, confusion matrix, most confused pairs, and correct/incorrect example grids.

## 6. Outputs

- Checkpoints: `checkpoints/<model>/<experiment_id>/{best.pt, latest.pt, history.json}` {https://drive.google.com/drive/folders/12OUdwK07eaS_zxegptoC_3mlLC7m_gVS?usp=sharing}
- Registry, split, class mapping, logs: `logs/`
- Metrics and prediction records: `results/metrics/`, `results/predictions/`
- Figures (curves, confusion matrices, example grids): `results/figures/`
- Comprehensive PDF report: `results/reports/final_technical_report.pdf`
- Single-image inference: `src/inference.py` and `inference.ipynb`
