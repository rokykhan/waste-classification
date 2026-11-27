# Datasets

## Primary Kaggle dataset (recommended)
**alexcsl/trashnet-dataset** — YOLO/Roboflow format (good for detect + count)

Attach in Kaggle notebook:
- Dataset: https://www.kaggle.com/datasets/alexcsl/trashnet-dataset
- Path usually: `/kaggle/input/trashnet-dataset`
- Sometimes: `/kaggle/input/datasets/alexcsl/trashnet-dataset`

Contains:
```
train/
valid/
test/
data.yaml
```

Use `notebooks/Waste_XAI_All_In_One_Kaggle.ipynb` or `IMPROVE_CNN_V3_Kaggle.ipynb` — they auto-find this dataset.

## Optional classic classification folders
```
TrashNet/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  trash/
```
