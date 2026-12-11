# MediCrop – Plant Health Detection System

MediCrop is a deep learning-based agricultural health detection web application and REST API. It classifies plant leaf diseases from uploaded images using a ResNet50 transfer learning model, estimates severity from prediction confidence, and optionally provides AI-powered treatment recommendations via Groq.

> **Note on Training Data & Model Weights:** The complete training dataset (`plants/` and `pests/`) is maintained locally and is **not** included in this GitHub repository. The trained model (`plant_health_model.h5`, ~102.5 MiB) exceeds GitHub's 100 MiB file limit and is hosted externally (e.g., on Hugging Face Hub) and downloaded at runtime via `MODEL_URL`.

---

## 1. Features

- **Plant Disease Classification:** 38-class ResNet50 transfer learning model (`models/class_indices.json`) with 224×224 RGB input.
- **Confidence-Based Severity Estimation:** Categorizes predictions into `Mild/Minor` (`>= 0.8`), `Moderate` (`0.5 - 0.8`), and `Severe/Uncertain` (`< 0.5`).
- **AI Treatment Recommendations:** Integrates with Groq (`llama-3.3-70b-versatile`) when `GROQ_API_KEY` is set, with automatic static fallback recommendations when unset.
- **Unified Web UI & REST API:** Flask serves both the Tailwind-based frontend (`frontend/`) and JSON API endpoints from a single service.
- **Cloud-Ready Model Loading:** Supports external model hosting via `MODEL_URL` with streaming download, atomic file replacement, and HTTP `503` responses (never fake predictions) if the model is unavailable.

---

## 2. Technologies Used

- **Deep Learning & Preprocessing:** TensorFlow 2.x (`tensorflow-cpu` in production), Keras, ResNet50, NumPy, Pillow
- **Backend & Deployment:** Flask, Flask-CORS, Gunicorn, python-dotenv, Requests
- **AI Recommendations:** Groq Python SDK
- **Frontend:** HTML5, Tailwind CSS (CDN), Vanilla JavaScript (`localStorage` + `fetch`)
- **Training & Evaluation (Local):** pandas, OpenCV, Matplotlib, Seaborn, scikit-learn

---

## 3. Application Architecture

```
Browser (frontend/first.html -> second.html -> last.html)
        │
        │  POST /predict (multipart/form-data)
        ▼
Flask + Gunicorn (app.py)
        ├── Preprocessing (preprocessing.py: 224×224 RGB, 1/255 rescale)
        ├── ResNet50 Inference (MODEL_PATH / downloaded via MODEL_URL)
        ├── Class Mapping (models/class_indices.json)
        ├── Severity Estimation (model.py)
        └── Treatment Recommendations (Groq API or static fallback)
```

---

## 4. Project Folder Structure

```
plant_health_detection/
├── app.py                   # Flask API + static frontend server + MODEL_URL loader
├── config.py                # Hyperparameters and environment-configurable paths
├── model.py                 # ResNet50 architecture & severity estimation
├── preprocessing.py         # Image preprocessing and training data generators
├── inference.py             # CLI single-image inference script
├── data_loader.py           # Local dataset validation & class mapping generator
├── train.py                 # Model training script
├── train_resume.py          # Training script with --resume checkpoint support
├── utils.py                 # Model save/load, plotting, and evaluation helpers
├── frontend/
│   ├── first.html           # Landing page
│   ├── second.html          # Image upload & analysis page
│   ├── last.html            # Diagnosis results & recommendations page
│   ├── load_results.js      # Results page renderer
│   └── leaf-disease.jpg     # Static UI asset
├── models/
│   ├── .gitkeep
│   ├── class_indices.json   # 38-class index mapping (matches trained model)
│   ├── class_mapping.json   # 50-class combined plant + pest mapping
│   ├── training_history.csv # Training metrics log
│   └── training_history.png # Training accuracy/loss plot
├── uploads/
│   └── .gitkeep             # Temporary upload folder (images cleaned up after inference)
├── requirements.txt         # Full dependencies (local training + API)
├── requirements-api.txt     # Production inference dependencies (Render / Linux CPU)
├── render.yaml              # Render Web Service configuration
├── .python-version          # Python 3.11.6
├── .env.example             # Environment variable template
├── .gitignore               # Excludes datasets, model binaries, .env, caches, uploads
├── GITHUB_READINESS.md      # Repository audit and deployment readiness report
└── README.md                # Project documentation
```

---

## 5. Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/neel92654/MediCrop.git
   cd MediCrop
   ```

2. **Create and activate a Python 3.11 virtual environment:**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   - For **API / inference only**:
     ```bash
     pip install -r requirements-api.txt
     ```
   - For **local model training + API**:
     ```bash
     pip install -r requirements.txt
     ```

---

## 6. Environment Variable Setup

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `MODEL_PATH` | No | `models/plant_health_model.h5` | Local path where the model is loaded from (or downloaded to) |
| `MODEL_URL` | Required on Render | `""` | Direct HTTP(S) download URL for `plant_health_model.h5` |
| `GROQ_API_KEY` | Optional | `""` | Groq API key for AI treatment recommendations (falls back to static advice if unset) |
| `PORT` | No | `5000` | Port for Flask development server (automatically set by Render) |
| `MEDICROP_DATA_DIR` | Local training only | Parent directory | Base directory containing local `plants/` and `pests/` datasets |

---

## 7. Local Execution

### Run the Web App & API

```bash
python app.py
```

Open `http://localhost:5000` in your browser (or `http://localhost:5000/first.html`).

### CLI Inference

```bash
python inference.py path/to/leaf_image.jpg
```

### Local Model Training (Requires Local Dataset)

Place your local `plants/` and `pests/` datasets in `MEDICROP_DATA_DIR` (defaults to the parent directory of this repo), then run:

```bash
python data_loader.py
python train.py
# Or resume from checkpoint:
python train_resume.py --resume
```

---

## 8. Hugging Face Model Download Configuration

Because `models/plant_health_model.h5` (~102.5 MiB) exceeds GitHub's 100 MiB file limit, it is hosted externally (e.g., on Hugging Face Hub):

1. Upload `plant_health_model.h5` to your Hugging Face model repository.
2. Copy the **direct file download URL** (the `/resolve/main/plant_health_model.h5` URL from your Hugging Face repo).
3. Set `MODEL_URL` in your Render environment variables (or `.env`).

On startup, `app.py` checks `MODEL_PATH`. If the file is missing and `MODEL_URL` is configured, it streams the model to a temporary `.tmp` file with timeouts and atomically renames it to `MODEL_PATH`. If the download fails or no model is available, `/predict` returns HTTP `503` without generating fake predictions.

---

## 9. Render Deployment Instructions

This repository includes [`render.yaml`](render.yaml) and [`.python-version`](.python-version) (`3.11.6`):

1. Push this repository to GitHub.
2. In the **Render Dashboard**, create a new **Web Service** (or **Blueprint**) connected to your GitHub repository.
3. Verify the service settings:
   - **Build Command:** `pip install -r requirements-api.txt`
   - **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180 app:app`
   - **Health Check Path:** `/health`
4. Add environment variables in Render:
   - `MODEL_PATH` = `models/plant_health_model.h5`
   - `MODEL_URL` = `<your-huggingface-direct-download-url>`
   - `GROQ_API_KEY` = `<your-groq-api-key>` *(optional)*
5. Deploy and verify `/health` returns `{"model_loaded": true, "status": "healthy"}`.

> **Memory Note:** TensorFlow + ResNet50 requires ~1 GB RAM. Use a Render **Starter** instance or higher (the 512 MB free tier may run out of memory during model loading).

---

## 10. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `frontend/first.html` for browsers (`Accept: text/html`) or API status JSON for API clients |
| `GET` | `/health` | Health check returning `status`, `model_loaded`, and `timestamp` |
| `GET` | `/classes` | Returns `total_classes` and the list of supported class names |
| `GET` | `/info` | Returns model metadata (`ResNet50`, input size `224x224`, severity thresholds) |
| `POST` | `/predict` | Accepts `multipart/form-data` with key `image`; returns top prediction, confidence, severity, top-5 predictions, and recommendations |

Example API request:
```bash
curl -X POST -F "image=@path/to/leaf.jpg" http://localhost:5000/predict
```

---

## 11. Known Limitations & Troubleshooting

- **Ephemeral Disk on Render:** Render restarts/redeploys clear local disk, so `MODEL_URL` will be re-downloaded on startup unless persistent disk is attached.
- **`503 Model not loaded`:** Confirm `MODEL_URL` is a direct binary download link (not an HTML webpage) and check Render logs for download or memory errors.
- **Out-of-Memory (OOM) on Render:** Ensure `--workers 1` is kept in the Gunicorn command and use an instance with at least 1–2 GB RAM.
- **Static Recommendations Returned:** If `GROQ_API_KEY` is missing or the Groq API call fails, MediCrop automatically falls back to safe static agricultural recommendations.
