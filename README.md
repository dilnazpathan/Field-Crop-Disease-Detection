# 🌿 Field Crop Disease Advisor

An AI-powered crop disease detection application using **EfficientNet-B0** and transfer learning. The system analyzes leaf images and can reject uncertain or blurry images by responding with **"Not Sure"** instead of making an unreliable prediction.

## 📌 Project Overview

Models trained on clean laboratory leaf images may struggle with real-world field photographs. This project explores crop disease classification using the PlantDoc dataset, confidence calibration, and a rejection mechanism for uncertain predictions.

## 🎯 Objectives

- Classify crop leaf diseases from uploaded images.
- Use EfficientNet-B0 with transfer learning.
- Apply temperature scaling for confidence calibration.
- Reject blurry images and low-confidence predictions.
- Provide a simple Streamlit web application.

## 🗂️ Dataset

- **Dataset:** PlantDoc
- **Source:** [PlantDoc Dataset – GitHub](https://github.com/pratikkayal/PlantDoc-Dataset)
- **License:** CC BY 4.0
- **Classes used:** 27 common classes

## 🧠 Model Details

| Component | Details |
|---|---|
| Architecture | EfficientNet-B0 |
| Framework | PyTorch |
| Input size | 224 × 224 |
| Transfer learning | ImageNet pretrained |
| Calibration | Temperature Scaling |
| Rejection | Confidence threshold and blur detection |

## 📊 Model Evaluation

| Metric | Result |
|---|---:|
| Test Accuracy | 55.51% |
| Macro F1 Score | 0.5362 |
| Test Coverage | 75.00% |
| Accepted Images | 177 |
| Rejected Images | 59 |
| Accuracy on Accepted Images | 66.67% |

**Note:** The proposed target of 80% accuracy on accepted images was not achieved. Results are reported honestly using the current test evaluation.

## 🖥️ Application Features

- Image upload for crop disease detection.
- Disease prediction with confidence.
- "Not Sure" response for uncertain or blurry images.
- Dashboard with model evaluation metrics.
- Recent scan history during the current session.
- Crop and disease information sections.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B0
- OpenCV
- Streamlit
- NumPy
- Pillow

## 📁 Project Structure

```text
Field-Crop-Disease-Detection/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── class_names.txt
├── efficientnet_b0_plantdoc.pth
├── evaluation_report.txt
├── model_card.txt
├── model_settings.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dilnazpathan/Field-Crop-Disease-Detection.git
cd Field-Crop-Disease-Detection
```

### 2. Install dependencies

```bash
pip install streamlit torch torchvision opencv-python pillow numpy
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## ⚠️ Limitations

- PlantDoc contains noisy labels and real-world image variations.
- Model performance is limited by the available training data.
- Predictions are not a substitute for expert agricultural diagnosis.
- The application should not be used as the sole basis for crop treatment decisions.

## 👩‍💻 Author

**Dilnaz Pathan**

GitHub: [@dilnazpathan](https://github.com/dilnazpathan)

## 📄 License

The PlantDoc dataset is distributed under CC BY 4.0. Refer to the original dataset repository for its licensing terms. 
