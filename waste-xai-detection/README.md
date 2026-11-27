# Multi-Object Waste Detection & Explainable Classification

Upload one image → **detect** each waste item (YOLO) → **count** them → **classify** each item (CNN) → **explain** with Grad-CAM.

## Status

- Phase 1 YOLO training: **done** (~0.91 mAP50) ✅
- CNN V3: test_acc **0.901** (see `IMPROVEMENT_REPORT.md`)
- Paper draft: `paper/main.tex` (course draft due **1 Dec 2026**)

## Project layout

```
waste-xai-detection/
  app.py
  src/          # detect, classify, explain, train, eval
  notebooks/    # Kaggle notebooks (upload these)
  paper/        # IEEE LaTeX draft
```

## Kaggle notebooks

| Notebook | Use |
|----------|-----|
| `Waste_XAI_All_In_One_Kaggle.ipynb` | Full pipeline (detect → count → CNN → Grad-CAM) |
| `IMPROVE_CNN_V3_Kaggle.ipynb` | Retrain / improve CNN + Grad-CAM scores |
| `JOURNAL_XAI_REALWASTE_Kaggle.ipynb` | Journal eval + RealWaste cross-dataset |

### Improve CNN (V3)
1. Upload **`notebooks/IMPROVE_CNN_V3_Kaggle.ipynb`**
2. Attach: `alexcsl/trashnet-dataset` + `waliullahkhanroky/yolo-waste-best`
3. GPU T4 → Run All → download `efficientnet_b0_v3_best.pt` + `CNN_V3_REPORT.json`

### Journal / RealWaste
1. Upload **`notebooks/JOURNAL_XAI_REALWASTE_Kaggle.ipynb`**
2. Attach: trashnet + yolo-waste-best + V3 CNN weights + RealWaste
3. GPU T4 → Run All → paste `JOURNAL_PAPER_NUMBERS.json` into the paper

## Local evaluation (after downloading weights)

```bash
# Counting MAE / exact accuracy
python -m src.evaluate_counting --weights models/yolo_waste_best.pt --data-root data/trashnet-dataset --split valid

# Grad-CAM scores on crops
python -m src.evaluate_gradcam --classifier models/efficientnet_b0_best.pt --data-dir data/crops --max-images 80

# XAI on detections
python -m src.evaluate_xai_on_detections --detector models/yolo_waste_best.pt --classifier models/efficientnet_b0_best.pt --image-dir data/scenes

# Cross-dataset (RealWaste folders)
python -m src.cross_dataset_eval --classifier models/efficientnet_b0_best.pt --data-dir data/RealWaste
```

## Demo

```bash
streamlit run app.py
```

## Models

| Stage | Model |
|-------|--------|
| Detect + count | YOLOv8n (trained) |
| Classify crops | EfficientNet-B0 |
| Explain | Grad-CAM |
