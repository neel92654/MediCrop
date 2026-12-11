# MediCrop – GitHub Readiness & Render Deployment Report

**Repository root:** `/Users/neelpatel/Documents/IIT gandhinagar/plant_health_detection`  
**Remote:** `https://github.com/neel92654/MediCrop.git` (`main`)

---

## A. Files to Upload

### Backend & Training Pipeline
| File | Purpose |
| :--- | :--- |
| `app.py` | Flask REST API & unified static frontend server (`/`, `/health`, `/classes`, `/info`, `/predict`), model loader (`MODEL_PATH` / `MODEL_URL`), Groq AI recommendations |
| `config.py` | Centralized hyperparameters and environment-configurable paths (`MEDICROP_DATA_DIR`, `PLANTS_DATASET_PATH`, `PESTS_DATASET_PATH`, `MODEL_PATH`, `MODEL_URL`) |
| `model.py` | ResNet50 transfer learning architecture, fine-tuning helpers, and confidence-based severity estimation |
| `preprocessing.py` | Image preprocessing (`preprocess_single_image`) and Keras `ImageDataGenerator` setup for training |
| `inference.py` | CLI inference script for single-image local testing |
| `data_loader.py` | Dataset validation, pest train/val split helper, and unified class mapping generator (training-only) |
| `train.py` | Main training script |
| `train_resume.py` | Training script with `--resume` checkpoint support |
| `utils.py` | Model save/load helpers, training curve plotting, confusion matrix, and classification report utilities |

### Frontend
| File | Purpose |
| :--- | :--- |
| `frontend/first.html` | Landing page |
| `frontend/second.html` | Image upload & analysis page (auto-detects same-origin `/predict` on Render or `http://localhost:5000/predict` when served separately) |
| `frontend/last.html` | Diagnosis results & treatment recommendations page |
| `frontend/load_results.js` | Populates `last.html` from `localStorage` |
| `frontend/leaf-disease.jpg` | Static UI image asset (164 KB) |

### Model Metadata & Lightweight Artifacts
| File | Purpose |
| :--- | :--- |
| `models/.gitkeep` | Preserves `models/` directory |
| `models/class_indices.json` | 38-class plant disease index mapping matching `plant_health_model.h5` output shape `(None, 38)` |
| `models/class_mapping.json` | 50-class combined plant + pest index mapping |
| `models/training_history.csv` | Lightweight training metrics log (8.8 KB) |
| `models/training_history.png` | Training accuracy/loss plot (277 KB) |
| `uploads/.gitkeep` | Preserves `uploads/` directory without tracking user images |

### Configuration & Documentation
| File | Purpose |
| :--- | :--- |
| `requirements.txt` | Full dependencies for local MacBook/Linux training + API |
| `requirements-api.txt` | Lightweight CPU-only production dependencies for Render (`flask`, `flask-cors`, `gunicorn`, `tensorflow-cpu`, `numpy`, `Pillow`, `python-dotenv`, `groq`, `requests`) |
| `render.yaml` | Render Web Service blueprint (`gunicorn app:app`) |
| `.python-version` | Pins Python `3.11.6` |
| `.gitignore` | Excludes datasets, `.env`, large model binaries, uploads, caches, and TensorBoard logs |
| `.env.example` | Template for `GROQ_API_KEY`, `MODEL_PATH`, `MODEL_URL`, and `PORT` |
| `README.md` | Project documentation |
| `GITHUB_READINESS.md` | This audit and deployment readiness report |

---

## B. Files Excluded (Not Uploaded to GitHub)

| Path / Pattern | Size | Reason Excluded |
| :--- | :--- | :--- |
| `../plants/` (`New Plant Diseases Dataset(Augmented)/`, `test/`) | 1.5 GB | Training/validation/test image dataset (kept locally outside repo; also ignored in `.gitignore`) |
| `../pests/` (12 pest class folders) | 113 MB | Pest image dataset (kept locally outside repo; also ignored in `.gitignore`) |
| `../.venv/` | 1.5 GB | Local Python virtual environment |
| `../MediCropFin.pptx`, `../MediCropFin.pdf`, `../frontend/`, `../fronend IIT/`, `../grapes*.jpeg`, `../leaf*` | ~18 MB | Parent-directory presentation files, legacy frontend drafts, and local test images outside the Git repository |
| `models/plant_health_model.h5` | 103 MB (`107,534,888` bytes) | Exceeds GitHub's 100 MB file size limit; must be hosted externally |
| `models/tensorboard_logs/` | — | Generated TensorBoard training logs |
| `uploads/*` (15 local test images, `.DS_Store`) | 3.4 MB | Temporary user-uploaded images (`uploads/.gitkeep` remains tracked) |
| `.env` | 71 B | Contains local `GROQ_API_KEY` secret |
| `__pycache__/`, `.DS_Store` | — | Python bytecode cache and macOS metadata |

---

## C. Files That Need Attention

1. **Class Mapping vs. Model Output Dimension (`38` vs `50` classes):**
   - `models/plant_health_model.h5` has output shape `(None, 38)` (trained on the 38 plant disease classes in `PLANTS_TRAIN_PATH`), which matches `models/class_indices.json` (38 classes).
   - `models/class_mapping.json` contains 50 classes (the 38 plant classes at indices `0..37` plus 12 `pest_*` classes at `38..49`).
   - `app.py` has been updated to automatically select `class_indices.json` when `model.output_shape[-1]` matches its length, so `/classes`, `/info`, and `/predict` accurately report 38 classes.
2. **Local macOS Startup Scripts (`start_app.sh`, `start_backend.sh`, `start_frontend.sh`):**
   - These untracked scripts contain hardcoded `/Users/neelpatel/Documents/IIT gandhinagar/...` paths and `osascript`. Keep them untracked or parameterize them before committing if you want them in GitHub.
3. **Dataset Path Configuration:**
   - `config.py` defaults `DATA_DIR` to `os.path.dirname(BASE_DIR)` so local MacBook training continues to use `../plants` and `../pests` unchanged, while also supporting `MEDICROP_DATA_DIR`, `PLANTS_DATASET_PATH`, and `PESTS_DATASET_PATH` environment variables.

---

## D. Model Storage

- **Local Model File:** `models/plant_health_model.h5`
- **Exact Size:** `107,534,888` bytes (~102.55 MB / `103M` on disk)
- **Input / Output Shape:** `(None, 224, 224, 3)` → `(None, 38)`
- **Why not in GitHub:** GitHub enforces a strict 100 MB per-file limit, so pushing `plant_health_model.h5` directly will be rejected.
- **Recommended Hosting Approach:**
  1. Upload `models/plant_health_model.h5` to **Hugging Face Hub** (e.g., a model repository) or **cloud object storage** (AWS S3, Cloudflare R2, or Google Cloud Storage) with a direct download URL.
  2. Set the `MODEL_URL` environment variable in Render to that direct download URL (and `MODEL_PATH=models/plant_health_model.h5`).
  3. On startup, `app.py` downloads the model to `MODEL_PATH` if it is not already present. If neither `MODEL_PATH` exists nor `MODEL_URL` is provided, `/predict` returns HTTP `503` and never fabricates predictions.

---

## E. Deployment Requirements (Render)

- **Root Directory (if deploying from monorepo):** `.` (the `plant_health_detection` repository root)
- **Python Version:** `3.11.6` (configured in `.python-version` and `render.yaml`)
- **Build Command:** `pip install -r requirements-api.txt`
- **Start Command:** `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180 app:app`
- **Health Check Path:** `/health`
- **Required Environment Variables on Render:**
  - `MODEL_PATH` = `models/plant_health_model.h5`
  - `MODEL_URL` = `<direct-download-url-to-plant_health_model.h5>` *(must be provided by you after uploading the model)*
  - `GROQ_API_KEY` = `<your-groq-api-key>` *(optional; falls back to static recommendations if unset)*
- **Memory & Ephemeral Disk Note:** Render's default filesystem is ephemeral, so `MODEL_URL` is re-downloaded on service restarts/redeploys if `MODEL_PATH` is not present. TensorFlow + ResNet50 inference requires at least ~1 GB RAM; Render's free tier (512 MB RAM) may OOM during model loading—use a Starter (or higher) instance.

---

## F. Verification Results

| Check | Result | Details |
| :--- | :--- | :--- |
| Class ordering validation (`class_indices.json` vs `train/` & `valid/`) | **Passed** | Exact 1-to-1 match with `sorted(train_dirs)` and `sorted(valid_dirs)` (38 classes, indices `0..37`); `app.class_names == train_dirs` |
| Preprocessing & model input/output verification | **Passed** | `IMG_SIZE=(224, 224)`, `IMG_CHANNELS=3`, `NORMALIZATION='rescale'` (`1./255`), model input `(None, 224, 224, 3)` → output `(None, 38)` |
| Labelled validation image predictions (6-image sample) | **Passed (Verified)** | `2/6` matched (`Tomato___healthy` 93.44%, `Corn_(maize)___Common_rust_` 37.23%); reflects the current model's ~36.4% validation accuracy in `training_history.csv`, not a class-index bug |
| External `MODEL_URL` download & failure cleanup | **Passed** | Verified `stream=True`, `timeout=(15, 300)`, atomic `.tmp` → target rename on success, and `.tmp` cleanup with no corrupt file left on failure |
| Python syntax check (`py_compile` on `*.py`) | **Passed** | All Python modules compiled cleanly |
| Git history scan (`git rev-list` > 1 MB & `.env`/`*.h5`/`plants`/`pests`) | **Passed** | 0 large blobs and 0 secrets/datasets in commit history |
| `git check-ignore -v` & `git ls-files` safety checks | **Passed** | `.env`, `*.h5`, `tensorboard_logs/`, `uploads/*`, and all dataset dirs excluded; `models/plant_health_model.h5` and datasets are not tracked |
| App startup without dataset (`MEDICROP_DATA_DIR=/tmp/nonexistent_dataset`) | **Passed** | `/health` → `200`, `model_loaded: true`, `total_classes: 38` |
| Frontend asset serving (`/`, `/first.html`, `/second.html`, `/last.html`, `/load_results.js`, `/leaf-disease.jpg`) | **Passed** | All returned HTTP `200` |
| Inference & upload cleanup (`POST /predict` with `grapes.jpeg`) | **Passed** | HTTP `200`, valid prediction returned, temporary upload removed |
| Missing model handling (`MODEL_PATH=/tmp/nonexistent_model.h5`) | **Passed** | `/health` → `model_loaded: false`; `POST /predict` → HTTP `503` (no fake predictions) |

### Remaining Deployment Blockers (Post-Push)
1. **External Model Hosting:** Upload `models/plant_health_model.h5` (102.55 MiB) to Hugging Face Hub or cloud object storage to obtain a direct download URL.
2. **Render Environment Variables:** Set `MODEL_URL` (and optionally `GROQ_API_KEY`) in the Render service dashboard.
3. **Live Linux Verification:** Verify `MODEL_URL` download, `tensorflow-cpu` model loading, and `/predict` on the live Render Linux container.
