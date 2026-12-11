# MediCrop Model Card

## 1. Model Overview
- **Model Name:** `plant_health_resnet50`
- **Architecture:** ResNet50 (ImageNet-pretrained base, frozen) + `GlobalAveragePooling2D` + `Dense(512, ReLU)` + `Dropout(0.5)` + `Dense(38, Softmax)`
- **Frameworks:** TensorFlow / Keras (`2.13.0` for training); TensorFlow.js (`@tensorflow/tfjs@4.11.0`, unquantized `float32` LayersModel) for browser inference
- **Input Format:** `224 × 224 × 3` RGB images normalized by `1/255` (`[0, 1]` rescaling)
- **Output:** 38-class softmax probability vector mapped via `models/class_indices.json`

## 2. Training Details & History
Metrics verified directly from `models/training_history.csv`, `train.py`, `train_resume.py`, and `config.py`:

- **Total Completed Epochs:** `72` (epochs `0` through `71`, monotonic)
- **Training Resumed:** Yes (`train_resume.py` with `CSVLogger(..., append=(initial_epoch > 0))` across multiple sessions)
- **Callbacks Used:**
  - `ModelCheckpoint` (`monitor='val_accuracy'`, `mode='max'`, `save_best_only=True`)
  - `EarlyStopping` (`monitor='val_loss'`, `patience=10`, `restore_best_weights=True`)
  - `ReduceLROnPlateau` (`monitor='val_loss'`, `factor=0.5`, `patience=5`, `min_lr=1e-7`) — LR stepped from `1e-4` → `5e-5` at epoch 50, and `5e-5` → `2.5e-5` at epoch 56
- **Final Epoch Metrics (Epoch 71):**
  - Training Accuracy: `42.09%` (`0.420926`)
  - Training Loss: `2.0240` (`2.023968`)
  - Training Top-5 Accuracy: `77.96%` (`0.779572`)
  - Validation Accuracy: `41.53%` (`0.415263`)
  - Validation Loss: `2.0564` (`2.056373`)
  - Validation Top-5 Accuracy: `78.10%` (`0.781015`)
- **Best Validation Accuracy:** `42.03%` (`0.420328`) at **Epoch 70** (71st epoch)
- **Best Validation Top-5 Accuracy:** `78.10%` (`0.781015`) at **Epoch 71** (72nd epoch)

## 3. Dataset & Class Information
- **Dataset:** Local plant disease dataset (`plants/New Plant Diseases Dataset(Augmented)/`, excluded from GitHub)
- **Training Images:** `70,295`
- **Validation Images:** `17,572`
- **Test Folder (`plants/test/`):** `33` unlabelled/sample images (not a formal class-balanced held-out test set)
- **Output Classes:** `38` classes (`models/class_indices.json`) spanning **14 unique crops**:
  - **26** disease classes and **12** healthy classes across Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.
- **Note on Pest Classes:** `models/class_mapping.json` lists 50 classes (including 12 `pest_*` classes), but the trained model (`plant_health_model.h5` and `tfjs_model`) was trained strictly on the 38 plant classes in `PLANTS_TRAIN_PATH` and outputs 38 classes.

## 4. Evaluation Methodology & Equivalence
- **Validation Metrics:** Computed on the 17,572-image validation split at the end of each epoch.
- **Independent Held-Out Test Accuracy:** **Not formally evaluated** (no large, labelled, class-balanced held-out test set is present).
- **TF.js Conversion Equivalence:** Verified on 4 sample images comparing Keras `.h5` vs. unquantized `float32` TensorFlow.js: 4/4 top-class matches with `maxProbDiff <= 9.63e-6`. (`uint8` and `float16` quantizations were rejected due to numerical degradation/overflow.)

## 5. Known Limitations
1. **Top-1 Validation Accuracy (~42%):** Because `ResNet50(weights='imagenet')` was kept frozen and trained with `[0, 1]` rescaling (`1/255`) rather than ImageNet BGR mean-subtraction, top-1 validation accuracy plateaued around `42.03%` (while top-5 validation accuracy reached `78.10%`).
2. **Prediction Confidence ≠ Model Accuracy:** A high single-image softmax score (e.g., `90%`) reflects model confidence on that input, not overall model accuracy.
3. **Screening Aid Only:** MediCrop is intended for preliminary plant disease screening and educational use—not as a replacement for expert agricultural or plant pathology diagnosis.
