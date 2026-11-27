# Improvement Report — CNN + Grad-CAM (Journal track)

**Date:** 25 Nov 2026  
**Goal:** Raise classifier accuracy and Grad-CAM explanation scores for top-journal readiness.

---

## 1. What was wrong before

| Component | Old result | Issue |
|-----------|------------|-------|
| YOLO detector (30 ep) | mAP50 **0.906** | Strong — keep |
| Counting | MAE ~0.17, exact ~83–86% | Strong — keep; best conf **0.35** |
| CNN EfficientNet-B0 | test_acc **~62%** | Too weak for paper claim |
| Grad-CAM scores | pointing **0.55**, energy **0.51** | Only moderate |
| RealWaste | skipped | Needed for journal |

---

## 2. Code changes made

### `src/classify.py`
- Stronger augmentation: RandomResizedCrop, rotation, vertical flip, stronger ColorJitter, RandomErasing

### `src/train_classifier.py`
- Class-weighted loss (helps rare `trash`)
- WeightedRandomSampler
- Label smoothing (0.05)
- **2-stage fine-tuning**: freeze backbone → unfreeze all
- Cosine LR schedule
- Default 25 epochs (8 + 17)
- Saves full metrics JSON + history

### `app.py`
- Default detection confidence changed **0.25 → 0.35** (best counting threshold)

### Kaggle notebook
- `notebooks/IMPROVE_CNN_V3_Kaggle.ipynb`
  - Uses trained YOLO `best.pt`
  - Exports padded crops
  - Trains improved CNN (V3)
  - Recomputes Grad-CAM pointing/energy
  - Writes `CNN_V3_REPORT.json`

### Models synced
- `models/yolo_waste_best.pt` (YOLO detector weights)

---

## 3. What you must run on Kaggle

1. Upload `notebooks/IMPROVE_CNN_V3_Kaggle.ipynb` + enable GPU  
2. Add `alexcsl/trashnet-dataset`  
3. Add `waliullahkhanroky/yolo-waste-best` (has `best.pt`)  
4. Run All  
5. Download:
   - `efficientnet_b0_v3_best.pt`
   - `CNN_V3_REPORT.json`
   - sample Grad-CAM images

---

## 4. Success targets (after retrain)

| Metric | Before | Target |
|--------|--------|--------|
| CNN test_acc | 0.62 | **≥ 0.85** |
| Grad-CAM pointing | 0.55 | **≥ 0.70** |
| Grad-CAM energy | 0.51 | **≥ 0.65** |

If targets are met → update paper tables.  
If not → next levers: EfficientNet-B2 / longer stage2 / more trash oversampling.

---

## 5. Publish opinion (updated)

| Venue | Status |
|-------|--------|
| CSE 498 course paper | **Ready** with current YOLO + counting + Grad-CAM demo |
| Top journal | **Not yet** — need better CNN/XAI + RealWaste |

**Lead claim for paper:** multi-object detect + count + explain (YOLO-first)  
**Do not use** the failed “improved” CNN (52%) as a paper result.

### Code policy update (done)
- Pipeline/app now use **YOLO labels by default**
- CNN is **optional**, mainly for Grad-CAM
- Default confidence = **0.35**

---

## 6. After improved results come back

Paste `IMPROVED_CNN_XAI_REPORT.json` here — I will:
1. Judge pass/fail vs targets  
2. Update `paper/main.tex` numbers  
3. Advise if RealWaste is the next required step for journal submission

---

## 7. CNN V1 failed → V2 overfit → use V3

V1 heavy class-weight run: **test_acc 0.52** (worse than simple 0.62).  
V2 overfit (see §8). **Use V3 notebook:** `notebooks/IMPROVE_CNN_V3_Kaggle.ipynb`

### System code policy (unchanged)
- Demo/paper labels = **YOLO-first**
- CNN = Grad-CAM support until CNN beats ~0.85

---

## 8. CNN V2 results (Nov 26) — overfit, not journal-ready

| Metric | V2 |
|--------|----|
| best_val | **0.604** |
| train (ep22) | **~0.91** |
| Early stop | epoch 22 |

**Verdict:** Better than V1 (0.52), **≈ same as old simple (0.62)**. Huge train/val gap = overfit. **Do not use for paper accuracy claims.**

---

## 9. CNN V3 results (Nov 26) — accuracy target HIT

| Metric | V3 | Target | Status |
|--------|-----|--------|--------|
| test_acc (official test crops, n=263) | **0.901** | ≥0.85 | **PASS** |
| best_val (n=500) | **0.910** | — | — |
| Grad-CAM pointing | **0.515** | ≥0.70 | FAIL |
| Grad-CAM energy | **0.556** | ≥0.65 | FAIL |

Split used: official folders `train/valid/test` → 15820 / 500 / 263 crops.

### Opinion
- **CSE 498 course paper:** use V3 CNN **90.1%** + YOLO **0.91 mAP50** + counting. Strong enough.
- **Top journal:** accuracy OK on TrashNet official test, but (1) test set is small (263), (2) Grad-CAM scores still weak, (3) RealWaste still missing.
- Keep demo **YOLO-first** for boxes/count; use V3 CNN for Grad-CAM + optional crop labels.
- Do **not** claim “improved 60%→90%” without noting V2 used a different random split.

### Download from Kaggle
- `/kaggle/working/models/efficientnet_b0_v3_best.pt`
- `/kaggle/working/outputs/CNN_V3_REPORT.json`
- Grad-CAM jpgs under `/kaggle/working/outputs/`

---

## 10. Journal track: evaluation notebook v2 (Nov 27)

`notebooks/FINAL_PAPER_EVAL_Kaggle.ipynb` is now **v2** (journal). The v1 notebook that produced the CSE 498
numbers in `Final/` is archived unchanged as `notebooks/FINAL_PAPER_EVAL_v1_CSE498_Kaggle.ipynb` (same SHA-256).

| Gap (literature review / audit) | v2 experiment |
|---|---|
| One classifier, unseeded (cf. Paper 11 criticism) | EfficientNet-B0, ResNet-50, MobileNetV2 x seeds 0/1/2, V3 recipe, McNemar + Holm |
| No ablations | no MixUp / no class weights / single stage / weak augmentation, x 3 seeds |
| Test images hold one object ("multi-object" unproven) | synthetic composites with 2-4 test objects; k=1 paste control |
| Grad-CAM only, qualitative in most papers (6, 7) | 6 CAM methods; grounding (G1-G3), distractors, class-discriminativeness (G4-G5), deletion/insertion faithfulness, randomization Spearman |
| No second dataset (Papers 2, 4, 9, 11) | RealWaste zero-shot, full image vs detect-then-classify |
| No efficiency numbers (Papers 3, 9, 10) | params, GFLOPs, GPU/CPU latency |
| Leakage candidates | de-duplicated test result reported for every experiment |

Pre-run audit (Nov 27) fixed: composite CIs now resample source test images (objects are reused across composites);
one neutral composite background (was seamless for k=1 only, a confound); `k1_small` control separates object scale from
object count; composites use de-duplicated test objects only; composite/val scratch files moved to /tmp (Kaggle output-file
limit could lose trained runs); training hard-stop moved to 10.5 h so a session always saves; primary hypotheses H1/H2 and
the shared-recipe fairness caveat recorded in the protocol.

Verified offline: all cells compile, no undefined/out-of-order names, 50 helper unit tests + composite-statistics tests pass.
Not yet executed on Kaggle: run `PROFILE = 'smoke'` first.
