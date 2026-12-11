# MediCrop – Plant Health Detection System

MediCrop is a deep learning-based plant disease detection web application that runs **ResNet50 inference directly in the user's browser using TensorFlow.js**. This enables **$0 free Static Site hosting on Render** with zero server-side Python, Flask, or TensorFlow memory usage.

> **Note on Training Data & Model Weights:** The complete training dataset (`plants/` and `pests/`) is maintained locally and is **not** included in this GitHub repository. The converted TensorFlow.js model (`tfjs_model/`, ~94 MB across 24 shards) is hosted publicly on Hugging Face Hub at [`Neel92654/medicrop-model`](https://huggingface.co/Neel92654/medicrop-model) and downloaded directly by the user's browser.

---

## 1. Features

- **100% Browser-Side AI Inference:** TensorFlow.js (`@tensorflow/tfjs@4.11.0`) downloads and runs the converted ResNet50 model locally in the browser—no backend API required for predictions.
- **38-Class Plant Disease Classification:** Maps model output to 38 plant disease and healthy classes using [`frontend/class_indices.json`](frontend/class_indices.json).
- **Confidence-Based Severity Estimation:** Categorizes predictions into `Mild/Minor` (`>= 0.8`), `Moderate` (`0.5 - 0.8`), and `Severe/Uncertain` (`< 0.5`).
- **Actionable Recommendations & History:** Displays severity-aware care recommendations and stores scan history in `localStorage`.
- **Memory-Safe Tensor Handling:** Uses `tf.tidy()` and explicit tensor disposal after every prediction to prevent browser memory leaks.

---

## 2. Architecture

```
Browser
 ├── frontend/index.html -> first.html -> second.html -> last.html
 ├── frontend/model_config.js   (points to Hugging Face tfjs_model/model.json)
 ├── frontend/tfjs_inference.js (224×224 RGB, 1/255 rescale, tf.loadLayersModel)
 └── frontend/class_indices.json (38-class label mapping)
        │
        ▼  Direct HTTPS + CORS download (no server proxy)
Hugging Face Hub (Neel92654/medicrop-model/resolve/main/tfjs_model/)
```

---

## 3. Project Folder Structure

```
plant_health_detection/
├── frontend/                  # Render Static Site publish directory
│   ├── index.html             # Root redirect to first.html
│   ├── first.html             # Landing page
│   ├── second.html            # Image upload & browser TF.js analysis page
│   ├── last.html              # Diagnosis results & recommendations page
│   ├── load_results.js        # Results page renderer
│   ├── model_config.js        # Hugging Face TFJS_MODEL_URL & CLASS_INDICES_URL
│   ├── tfjs_inference.js      # Browser-side TensorFlow.js preprocessing & inference
│   ├── class_indices.json     # 38-class index mapping
│   └── leaf-disease.jpg       # Static UI image asset
├── render-static.yaml         # Render Static Site blueprint ($0 / Free)
├── render.yaml                # Legacy Flask Web Service rollback configuration
├── app.py                     # Legacy Flask API (kept for local/rollback use)
├── config.py                  # Training & legacy API configuration
├── model.py                   # ResNet50 architecture & severity estimation
├── preprocessing.py           # Image preprocessing & training generators
├── data_loader.py             # Local dataset validation & class mapping
├── train.py / train_resume.py # Local model training scripts
├── inference.py               # Local CLI inference script
├── utils.py                   # Model save/load & evaluation utilities
├── requirements.txt           # Local training dependencies
├── requirements-api.txt       # Legacy Flask API dependencies
├── .gitignore                 # Excludes datasets, .h5/.keras, tfjs_model/, .env
└── GITHUB_READINESS.md        # Repository audit & deployment report
```

---

## 4. Model URL Configuration & Hugging Face Hosting

The converted TensorFlow.js model (`model.json` + 24 binary shards `group1-shard1of24.bin`..`group1-shard24of24.bin`) is hosted on Hugging Face Hub:

- **Repository:** `https://huggingface.co/Neel92654/medicrop-model`
- **Model Config (`frontend/model_config.js`):**
  ```js
  window.MEDICROP_CONFIG = {
      TFJS_MODEL_URL: 'https://huggingface.co/Neel92654/medicrop-model/resolve/main/tfjs_model/model.json',
      CLASS_INDICES_URL: 'class_indices.json'
  };
  ```

TensorFlow.js automatically resolves all 24 `.bin` shard files relative to `model.json` over HTTPS with CORS enabled—no Hugging Face token is required or exposed in the browser.

---

## 5. Render Static Site Deployment ($0 / Free)

1. Push this repository to GitHub (`neel92654/MediCrop`, branch `main`).
2. In the **Render Dashboard**, click **New +** → **Static Site** (or deploy via [`render-static.yaml`](render-static.yaml)):
   - **Repository:** `neel92654/MediCrop`
   - **Branch:** `main`
   - **Build Command:** *(leave empty)*
   - **Publish Directory:** `frontend`
3. Deploy. No Python runtime, Gunicorn, or TensorFlow server installation is needed.

*(The previous Flask Web Service configuration is preserved in [`render.yaml`](render.yaml) as a rollback option.)*

---

## 6. Local Development

### Run the Static Frontend Locally

```bash
python3 -m http.server 8000 --directory frontend
```

Open `http://localhost:8000/first.html` in your browser. It will load the TensorFlow.js model from Hugging Face Hub (or you can temporarily set `TFJS_MODEL_URL: 'tfjs_model/model.json'` in `frontend/model_config.js` with `models/tfjs_model/` served locally).

### Local Model Training (Requires Local Dataset)

The training dataset (`plants/` and `pests/`) is stored locally outside GitHub. To retrain locally:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data_loader.py
python train.py
```

---

## 7. Known Limitations & Troubleshooting

- **First-Load Model Download (~94 MB):** The first prediction in a browser session downloads 24 shards (~94 MB) from Hugging Face Hub; subsequent predictions in the same session reuse the cached in-memory model.
- **Network / CORS Errors:** If Hugging Face Hub is unreachable or `model.json` fails to download, the UI displays a clear error toast and never generates fake predictions.
- **Static Recommendations:** Because inference runs purely in the browser without exposing `GROQ_API_KEY`, recommendations use built-in agricultural fallback guidance.
