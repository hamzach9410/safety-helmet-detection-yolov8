# Safety Helmet Detection System Using YOLOv8

**AIRI Team PITB — AI Internship Task 1** (Submitted to: Omar Farooq, Associate AI/ML Engineer)  
**Author:** Ali Hamza | **Colab Notebook:** https://colab.research.google.com/drive/1M0aycV4z2VLXHLQ4D8lQ59M-Z6FuGdwO

## 1. Project Overview
End-to-end Computer Vision object-detection pipeline using **YOLOv8n** (`Ultralytics`) to detect safety compliance across two classes: `helmet` (`0`) and `no_helmet` (`1`). Covers problem definition, dataset deduplication (`400` images from `DeBoniz/helmet-detection-dataset`, CC BY 4.0), `70/20/10` splitting (`280` train / `80` val / `40` test), Tesla T4 GPU training (`50` epochs, `imgsz=640`, `5.28` min), evaluation, error analysis, final PDF report, and Streamlit/FastAPI inference demos.

## 2. Test Evaluation Results (`40` Unseen Images, `57` Instances)
| Class | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | 40 | 57 | **0.9202** | **0.7162** | **0.8427** | **0.6203** |
| `helmet` | 39 | 45 | 0.840 | 0.933 | 0.941 | 0.812 |
| `no_helmet` | 4 | 12 | 1.000 | 0.499 | 0.744 | 0.429 |

## 3. Repository Structure
```text
cv_project/
├── dataset/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── notebooks/
│   └── training_notebook.ipynb
├── outputs/
│   ├── training_results/
│   ├── predictions/
│   └── demo_results/
├── models/
│   └── best.pt
├── demo/
│   ├── app_streamlit.py
│   └── app_fastapi.py
├── scripts/
│   ├── split_dataset.py
│   └── verify_dataset.py
├── report/
│   ├── final_report.pdf
│   ├── final_report.html
│   └── final_report_template.md
├── README.md
└── requirements.txt
```

## 4. Quickstart
1. Run `notebooks/training_notebook.ipynb` on Google Colab (T4 GPU) to mount Google Drive, prepare the 400-image `70/20/10` dataset, train `YOLOv8n`, evaluate, and save `models/best.pt` + `outputs/`.
2. Local validation & demo:
   ```bash
   python3 scripts/verify_dataset.py
   streamlit run demo/app_streamlit.py
   # or
   uvicorn demo.app_fastapi:app --reload
   ```
