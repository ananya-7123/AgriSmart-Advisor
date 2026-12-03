# 🌾 AgriSmart Advisor

### Multimodal Ensemble Framework for Crop Suitability and Disease Risk Assessment

> A full-stack AI-powered agricultural decision-support system integrating Machine Learning, Natural Language Processing, and Deep Learning to provide comprehensive crop recommendations and disease risk assessment.

## 🌐 Live Demo

- **Web App (Vercel):** https://agri-smart-advisor.vercel.app
- **API Health Check (Render):** https://agrismart-advisor-1.onrender.com/health

> **Note:** The backend runs on Render's free tier and spins down after ~15 minutes of inactivity. The first request after idle may take 30–50 seconds to wake up.

---

## 📸 Screenshots

### Homepage — Overview
![Homepage](assets/screenshot_homepage.png)

### ML Results
![ML Results](assets/screenshot_ml.png)

### NLP Results
![NLP Results](assets/screenshot_nlp.png)

### CNN Results
![CNN Results](assets/screenshot_cnn.png)

### ARI Full Report
![ARI Report](assets/screenshot_ari.png)

---

## 📌 Table of Contents

- [Live Demo](#-live-demo)
- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Deployment](#deployment)
- [API Documentation](#api-documentation)
- [Data Sources](#data-sources)
- [How It Works](#how-it-works)

---

## Overview

AgriSmart Advisor is a trimodal intelligent agricultural system that takes three types of inputs simultaneously — **structured soil/climate data**, **farmer text reports**, and **crop leaf images** — and produces a unified **Agricultural Risk Index (ARI)** along with actionable farming advice.

The system is built around three core pipelines fused into one output:

- **ML Pipeline** — Crop suitability prediction across 22 crops using Random Forest (99.55% test accuracy)
- **NLP Pipeline** — Binary disease risk estimation from farmer symptom descriptions using TF-IDF + Logistic Regression (96.10% test accuracy)
- **CNN Pipeline** — Plant disease classification across 42 leaf classes using MobileNetV2 transfer learning (97.40% top-1 test accuracy), exported to TFLite for fast, low-memory inference
- **Fusion Engine** — Combines all three outputs into a single risk score using the ARI formula

---

## Features

- Crop recommendation with confidence score and top-3 crop suggestions
- Disease detection from farmer text descriptions using TF-IDF + Logistic Regression
- Leaf image disease classification across 42 classes using MobileNetV2 (TFLite via `ai-edge-litert`)
- Agricultural Risk Index (ARI) fusion across all three modalities
- Risk categorization (`LOW` / `MODERATE` / `HIGH`) with remediation advisory
- User authentication and assessment history tracking via Supabase
- Dark mode support and responsive UI

---

## System Architecture

```
React Frontend (Vercel / localhost:5173)
        │
        │ HTTP / Axios
        ▼
Flask + Gunicorn API (Render / localhost:5000)
        │
        ▼
  ARI Fusion Engine (backend/app.py)
   ARI = α(1 − C) + β × D_ensemble
   /          |          \
  ▼           ▼           ▼
ML Pipeline  NLP Pipeline  CNN Pipeline
(rf .pkl)    (tfidf .pkl)  (MobileNetV2 .tflite)
```

**ARI Formula:**

```
D_ensemble = W_TEXT × D_text + W_IMAGE × D_image
ARI        = α(1 − C) + β × D_ensemble

where:
  C       = Crop suitability confidence (from ML pipeline)
  D_text  = Disease probability from farmer text report (NLP)
  D_image = Disease probability from leaf image (CNN)
  α, β    = 0.5, 0.5
  W_TEXT  = 0.4, W_IMAGE = 0.6
```

**Risk Levels:**
| ARI Score | Risk Level |
|-----------|------------|
| `< 0.35` | `LOW` |
| `0.35 – 0.65` | `MODERATE` |
| `≥ 0.65` | `HIGH` |

---

## Tech Stack

**Frontend**

- React 19 + Vite 7
- React Router DOM 7, Axios, Framer Motion, React Dropzone, Lucide React
- Supabase (`@supabase/supabase-js` for Auth & Assessment History)

**Backend**

- Python 3.11 + Flask + Flask-CORS + Gunicorn
- `ai-edge-litert` (LiteRT / TFLite runtime for lightweight CNN inference)
- Scikit-learn, NumPy, Joblib, Pillow

**Model Training Pipelines**

- Scikit-learn (Random Forest, SVM, Gaussian Naive Bayes; TF-IDF + Logistic Regression)
- TensorFlow / Keras — MobileNetV2 two-phase transfer learning + TFLite conversion

**Hosting**

- Frontend: Vercel ([frontend/vercel.json](frontend/vercel.json))
- Backend: Render ([render.yaml](render.yaml))
- Database & Auth: Supabase

---

## Project Structure

```
AgriSmart-Advisor/
├── backend/
│   ├── app.py                        # Flask API server + ARI fusion
│   ├── fusion.py                     # Standalone fusion reference script
│   ├── requirements.txt              # Lightweight production dependencies (LiteRT)
│   ├── .python-version               # Python 3.11.11 pin for Render
│   └── test_api.py                   # API endpoint test script
│
├── ml-pipeline-crop/
│   ├── 01_preprocessing.py
│   ├── 02_train_models.py
│   ├── 03_evaluate_models.py
│   └── models/                       # rf_model.pkl, svm_model.pkl, nb_model.pkl
│
├── nlp-pipeline-disease/
│   ├── 01_preprocessing.py
│   ├── 02_train_model.py
│   ├── 03_evaluate_model.py
│   └── models/                       # nlp_model.pkl, tfidf_vectorizer.pkl
│
├── cnn-pipeline-disease/
│   ├── 01_preprocessing.py
│   ├── 02_train_model.py
│   ├── 03_evaluate_model.py
│   ├── data/keras_class_indices.json # 42-class label mapping
│   └── models/
│       ├── best_model_phase2.tflite  # Production TFLite model (9.85 MB)
│       └── best_model_phase2.keras   # Trained Keras model (Git LFS)
│
├── models/
│   ├── label_encoder.pkl             # Shared crop label encoder
│   └── scaler.pkl                    # Shared StandardScaler for soil features
│
├── frontend/
│   ├── src/
│   │   ├── components/               # Forms, ResultCard, ARIBadge, Navbar, etc.
│   │   ├── pages/                    # Home, History, Help, Auth
│   │   ├── services/                 # api.js, supabase.js
│   │   ├── context/                  # AuthContext.jsx
│   │   └── hooks/
│   ├── vercel.json                   # SPA routing rewrite for Vercel
│   └── vite.config.js                # Local /api -> localhost:5000 proxy
│
├── docs/
│   ├── deployment-render-vercel.md
│   ├── dataset-report.md
│   └── setup-guide.md
│
├── render.yaml                       # Render Web Service blueprint
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+ (3.11 recommended)
- Node.js 18+
- Git

### 1. Clone the repository

```bash
git clone https://github.com/ananya-7123/AgriSmart-Advisor.git
cd AgriSmart-Advisor
```

### 2. Set up and start the backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Backend runs at `http://localhost:5000` (uses `PORT` env var in production).

*(Note: On Windows where `ai-edge-litert` may not have a prebuilt wheel, `backend/app.py` automatically falls back to `tflite_runtime` or `tensorflow.lite.Interpreter` if TensorFlow is installed in your local venv.)*

### 3. Set up and start the frontend

Create `frontend/.env` using `frontend/.env.example`:

```env
VITE_SUPABASE_URL=your_supabase_project_url
VITE_SUPABASE_ANON_KEY=your_supabase_anon_key
VITE_API_BASE_URL=http://localhost:5000
```

Then install and run:

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`.

---

## Deployment

See [docs/deployment-render-vercel.md](docs/deployment-render-vercel.md) for full Render (backend) + Vercel (frontend) deployment instructions.

---

## API Documentation

### Base URL

- Local: `http://localhost:5000`
- Production: `https://agrismart-advisor-1.onrender.com`

### Endpoints

#### `GET /health`

Returns server status and loaded model info (`cnn_loaded`, `cnn_runtime`, `models`).

#### `POST /predict/ml`

Crop suitability prediction from soil and climate parameters.

**Request body (`application/json`):**

```json
{
  "n": 90,
  "p": 42,
  "k": 43,
  "temperature": 20.8,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202
}
```

**Response:**

```json
{
  "success": true,
  "recommended_crop": "rice",
  "confidence": 0.8868,
  "top3_crops": [
    { "crop": "rice", "confidence": 0.8868 },
    { "crop": "jute", "confidence": 0.0993 },
    { "crop": "papaya", "confidence": 0.0139 }
  ]
}
```

---

#### `POST /predict/nlp`

Disease risk estimation from farmer symptom text.

**Request body (`application/json`):**

```json
{
  "text": "Leaves are turning yellow with brown spots and wilting"
}
```

**Response:**

```json
{
  "success": true,
  "prediction": "Diseased",
  "disease_probability": 0.8664
}
```

---

#### `POST /predict/cnn`

Plant disease classification from a leaf image.

**Request:** `multipart/form-data` with field `image` (`.jpg` / `.jpeg` / `.png`)

**Response:**

```json
{
  "success": true,
  "predicted_class": "Tomato___Early_blight",
  "disease_probability": 0.9989
}
```

---

#### `POST /predict`

Full trimodal ARI assessment (soil + text + leaf image combined).

**Request:** `multipart/form-data` with fields:

- `n`, `p`, `k`, `temperature`, `humidity`, `ph`, `rainfall` (soil parameters)
- `text` (farmer symptom description)
- `image` (leaf image file)

**Response:**

```json
{
  "success": true,
  "ml": {
    "recommended_crop": "rice",
    "confidence": 0.8868,
    "top3_crops": [
      { "crop": "rice", "confidence": 0.8868 },
      { "crop": "jute", "confidence": 0.0993 },
      { "crop": "papaya", "confidence": 0.0139 }
    ]
  },
  "nlp": {
    "prediction": "Diseased",
    "disease_probability": 0.8
  },
  "cnn": {
    "predicted_class": "Tomato___Early_blight",
    "disease_probability": 0.9989
  },
  "fusion": {
    "C": 0.8868,
    "D_text": 0.8,
    "D_image": 0.9989,
    "D_ensemble": 0.9194,
    "ARI": 0.5163,
    "risk_level": "MODERATE",
    "advisory": "Crop 'rice' shows moderate disease risk (Tomato___Early_blight). Apply preventive treatment and monitor closely."
  }
}
```

---

## Data Sources

| Dataset | Source | Usage |
|---|---|---|
| Crop Recommendation Dataset (2,200 rows, 22 crops) | [Kaggle – Atharva Ingle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) | ML crop suitability pipeline |
| Plant Leaf Disease Images (37,908 images, 42 classes) | [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) + curated crop leaf classes | CNN disease classification |
| Agricultural Text Reports (384 curated samples) | Synthetic / curated (`nlp-pipeline-disease/data/text_reports.csv`) | NLP disease risk pipeline |

---

## How It Works

### 1. Crop Suitability (ML Pipeline)

Soil and climate parameters (`N, P, K, temperature, humidity, pH, rainfall`) are standardized using `StandardScaler` and passed to a Random Forest classifier trained on 2,200 labeled samples across 22 crops, producing the recommended crop, confidence `C`, and top-3 crop suggestions.

### 2. Disease Risk from Text (NLP Pipeline)

Farmer symptom descriptions are lowercased, stripped of punctuation, vectorized with TF-IDF (unigrams + bigrams, up to 5,000 features), and classified by Logistic Regression into `Healthy` or `Diseased`, returning disease probability `D_text`.

### 3. Disease Classification from Image (CNN Pipeline)

Leaf images are resized to `224×224`, normalized to `[-1, 1]`, and classified by a two-phase fine-tuned MobileNetV2 model across 42 classes (converted to TFLite for lightweight production inference). If the predicted class is healthy, `D_image = 1 - confidence`; otherwise `D_image = confidence`.

### 4. ARI Fusion

Crop suitability confidence `C` and weighted disease probability `D_ensemble = 0.4 × D_text + 0.6 × D_image` are combined into:

```
ARI = 0.5(1 − C) + 0.5 × D_ensemble
```

A higher ARI indicates low crop suitability and/or high disease probability, triggering `MODERATE` or `HIGH` risk advisories.

---

## Notes

- `frontend/.env` is not committed to Git; configure environment variables in Vercel and Render dashboards for production.
- Temporary image uploads in `backend/uploads/` are automatically deleted in a `finally` block immediately after each prediction.
