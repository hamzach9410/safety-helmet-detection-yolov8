# Safety Helmet Detection Using YOLOv8 — Final Report

**Author:** Ali Hamza | **Program:** AIRI Team PITB — AI Internship Task 1 | **Mentor:** Omar Farooq

## 1. Problem Selection (Phase 1)
1. **Objects Detected:** `person`, `helmet`, `no_helmet`.
2. **Why Useful:** Automated PPE compliance monitoring reduces workplace head-injury risk on construction sites and industrial floors, and road-safety risk for motorcyclists.
3. **Applications:** Construction site entry gates, factory CCTV monitoring, traffic safety cameras.
4. **Target Classes:** `0: person`, `1: helmet`, `2: no_helmet`.
5. **Final Output:** Annotated images/video with tight bounding boxes, class labels, and confidence scores (`conf >= 0.35`).

## 2. Data Collection & Sources (Phase 2)
- **Total Images:** `[Fill exact count, target 300–450+]`
- **Sources:** `[List exact Roboflow Universe / Kaggle / open-image / self-captured sources]`
- **Cleaning Rules Applied:** Removed duplicate images (`scripts/verify_dataset.py`), avoided consecutive video frames, balanced small/large/occluded/low-light cases.

## 3. Data Annotation & Splits (Phase 3–5)
- **Annotation Tool:** `[Roboflow Annotate / CVAT / LabelImg]`
- **Manually Annotated:** `[Fill exact count >= 100]`
- **Splits:** Train `70%` (`[N]`), Validation `20%` (`[N]`), Test `10%` (`[N]`).
- **`data.yaml`:** Configures `path`, `train`, `val`, `test`, and `names` (`0: person`, `1: helmet`, `2: no_helmet`).

## 4. Training Configuration (Phase 6–7)
- **Platform:** Google Colab (`[GPU name from !nvidia-smi, e.g., Tesla T4 15GB]`)
- **Model:** `yolov8n.pt` (pretrained)
- **Hyperparameters:** `epochs=50`, `imgsz=640`, `batch=16`
- **Training Time:** `[Fill exact minutes]`
- **Checkpoint Saved:** `models/best.pt`

## 5. Model Evaluation & Metric Definitions (Phase 8)
- **Precision:** Fraction of predicted boxes that are actually correct (`TP / (TP + FP)`). High precision means few false alarms.
- **Recall:** Fraction of actual ground-truth objects detected by the model (`TP / (TP + FN)`). High recall means few missed objects.
- **mAP@0.5 / mAP@0.5:0.95:** Mean Average Precision across classes at IoU threshold `0.50`, and averaged across IoU thresholds `0.50` to `0.95` (stricter localization quality).
- **Results Table:**
  - Overall Precision: `[ ]` | Recall: `[ ]` | mAP@0.5: `[ ]` | mAP@0.5:0.95: `[ ]`
  - Best-performing class: `[ ]` | Weakest class: `[ ]` | Reason: `[ ]`

## 6. Inference & Error Analysis (Phase 9–10)
- Submitted `[>= 15]` unseen test prediction images in `outputs/predictions/test_predictions/` (`conf=0.35`).

| Image | Actual Object | Model Prediction | Error Type | Possible Reason |
| :--- | :--- | :--- | :--- | :--- |
| `img_01.jpg` | `helmet` | Not detected | False negative | Small distant object |
| `img_02.jpg` | `no_helmet` | `helmet` | Wrong class | Hood/cap resembles helmet |
| `...` | `...` | `...` | `...` | `...` |

*(Fill at least 10 rows from `outputs/predictions/error_analysis_candidates.csv`.)*

### Planned Improvements (`>= 3`)
1. Add more hard/small-object and low-light examples for the weakest class.
2. Balance class counts across `helmet` and `no_helmet`.
3. Train `yolov8s.pt` with mosaic/scale augmentation and compare against `yolov8n.pt`.

## 7. LinkedIn Portfolio Summary (Section 18)
> Today, I completed an end-to-end Computer Vision project as part of the AIRI Team PITB AI Internship Task 1.
> I built a Safety Helmet Detection System using YOLOv8 (`person`, `helmet`, `no_helmet`).
> The project covered the complete AI workflow: problem selection, data collection, image annotation, YOLO-format dataset preparation, model training on Google Colab, model evaluation, inference on unseen images, error analysis, and final documentation.
> Tools used: Python, Google Colab, YOLOv8, Ultralytics, OpenCV, and [Annotation Tool Name].
> Key learning: A good AI model depends not only on the algorithm, but also on clean data, correct labels, proper evaluation, and continuous improvement.
> #ComputerVision #DeepLearning #YOLOv8 #ArtificialIntelligence #MachineLearning #Python #AIRI #PITB #AIInternship
