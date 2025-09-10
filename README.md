# Human Activity / Gesture Recognition with Dual-Input LSTM (TensorFlow + PySpark)

A production-oriented research notebook for classifying human gestures / activities (boxing, clapping, running, sitting, standing, walking) from multi-sensor time‑series data. The system combines:

- Robust Excel ingestion (multi-row headers, body-part + sensor/axis inference)
- Dynamic feature selection & cleaning (null pruning, variance checks, clipping, imputation)
- Windowing & optional longer static windows rebuild
- Rich engineered feature stack (statistical, energy, posture ratios, temporal stability)
- Sequence + engineered dual-input deep architecture (Conv1D + stacked LSTMs + Dense fusion)
- Class imbalance mitigation (oversampling + focal loss + class weights + selective thresholding)
- Rolling checkpoint ensemble (last 3 epochs) for stable evaluation
- Calibration + post-hoc threshold adjustment targeting low-recall static class ("sitting")

> Everything is currently orchestrated inside the notebook `Gesture Recogination.ipynb` to keep experimentation transparent and reproducible.

---
## 1. Key Features
| Category | Capability |
|----------|------------|
| Ingestion | Auto-detects multi-level Excel headers (3-level -> 2 -> 1), infers activity labels from filenames, coerces numerics safely |
| Cleaning | Drops high-null columns, imputes, clips extreme outliers, removes all-NaN windows |
| Windowing | Fixed-length overlapping windows (configurable seconds & stride); optional rebuild for longer static windows |
| Engineered Stats | mean, std, energy, SMA, magnitude variance per sensor group |
| Posture Features | Leg/Arm accel ratios (mean & variance), Neck/Leg ratio, Gyro variance ratios |
| Stability Features | Overall magnitude std + segment (quarter-window) std range |
| Augmentation | Jitter + time‑warp oversampling (target class only) |
| Loss Functions | Standard categorical crossentropy (initial) → focal loss (gamma=2, alpha weighting) |
| Model | Dual-branch: Conv1D + LSTM sequence branch + engineered Dense branch (L2 + Dropout) fused via concatenation |
| Regularization | Dropout, recurrent dropout, L2 weight decay, early stopping, LR reduction, gradient clipping |
| Ensembling | Rolling last 3 checkpoint probability averaging |
| Calibration | Temperature scaling + class-specific prediction margin flipping (delta threshold) |
| Evaluation | Curves (loss/accuracy), confusion matrix, classification report, PR curves, reliability diagram, Cohen’s kappa |

---
## 2. Data Assumptions & Layout
- Source files: Excel (.xlsx) grouped by subject & activity or with activity tokens in filenames.
- Columns contain sensor readings for body parts (e.g. ARM, LEG, NECK) with Acc/Gyro axes.
- Headers may be multi-row; parser collapses or normalizes names into canonical form: `PART_SensorAxis` (e.g. `ARM_AccX`).
- A subject identifier is derived (e.g., from directory or a column) and stored per window for subject-split option.

If your raw structure differs, adjust the ingestion cell (search for `excel_files` / header parsing logic) before proceeding.

---
## 3. Processing Pipeline (High-Level)
```
Excel Files → Parse Headers → Clean/Coerce Numerics → Drop High-Null Features
	→ Generate Sliding Windows → Impute/Clip → Engineer Core Stats
	→ Add Posture Ratios → Add Stability Features → (Optional) Longer Static Windows
	→ Train/Val/Test Split (subject-aware or stratified)
	→ Oversample Target Class (sitting) → Scale (seq + engineered)
	→ Build Dual-Input Model → Train (focal loss + callbacks)
	→ Rolling Checkpoints → Ensemble → Calibrate + Threshold Tune
	→ Evaluate & Persist Artifacts
```

---
## 4. Engineered Feature Groups
| Group | Description | Examples |
|-------|-------------|----------|
| Statistical | Per-window mean & std | `ARM_AccX_mean`, `LEG_GyroZ_std` |
| Energy | Sum of squared signal or RMS variants | `ARM_Acc_energy` |
| SMA | Signal magnitude area across axes | `NECK_Acc_sma` |
| Magnitude Variance | Variance of vector magnitude | `ARM_Acc_varmag` |
| Posture Ratios | Between-part comparisons | `ratio_mean_leg_arm_acc`, `ratio_var_leg_arm_acc`, `ratio_var_leg_arm_gyro`, `ratio_mean_neck_leg_acc` |
| Temporal Stability | Magnitude std + segment std spread | `mag_overall_std`, `mag_seg_std_range` |

Add new engineered features by appending arrays to `X_engineered` **before** the train/validation split cell.

---
## 5. Imbalance & Sitting Recall Strategy
1. Mild oversampling (≤2×) with realistic perturbations (jitter + small time warp).
2. Focal loss emphasizing hard & under-represented examples (alpha boost to sitting).
3. Post-hoc threshold delta: if sitting is second-best and top-minus-sitting prob < δ, flip to sitting (improves recall with controllable macro-F1 tradeoff).
4. Potential next enhancements (not all integrated yet):
	 - Static vs dynamic auxiliary head
	 - Transition window augmentation (pre/post movement boundaries)
	 - Low-frequency spectral energy features

---
## 6. Model Architecture
```
Sequence Input (T × F_seq)
	→ Conv1D(32, k=5, ReLU) → BN → Dropout
	→ LSTM(48, return_seq) → LSTM(32)
	→ LayerNormalization → seq_embedding

Engineered Input (F_eng)
	→ Dense(64, ReLU) → Dropout → Dense(32, ReLU)
	→ LayerNormalization → eng_embedding

Concat(seq_embedding, eng_embedding)
	→ Dense(64, ReLU) → Dropout → Dense(32, ReLU)
	→ Softmax(num_classes)
```
Regularization: Dropout (0.25), recurrent_dropout (0.2), L2(2e-4), gradient clipnorm=5. Ensemble: mean of last 3 checkpoints.

---
## 7. Configuration Knobs (Notebook Variables)
| Variable | Purpose | Notes |
|----------|---------|-------|
| `WINDOW_SECONDS`, `STRIDE_SECONDS` | Base window length & step | Adjust resolution vs sample count |
| `ENABLE_LONG_STATIC_WINDOWS` / `REBUILD_LONGER_WINDOWS` | Optional longer windows for static classes | Increases variance discrimination |
| `OVERSAMPLE_MULT` | Sitting oversample multiplier (≤2) | Keep low to avoid overfitting noise |
| `TARGET_LABEL` | Underperforming class focus (currently `sitting`) | Threshold tuning & alpha weighting |
| `VAL_FRACTION` | Validation split fraction | Impacts early stopping reliability |
| `USE_SUBJECT_SPLIT` | Subject-level separation vs random stratification | Use for generalization testing |
| `SAMPLING_RATE` | Hz of raw data | Affects window size (samples = rate × seconds) |
| `EPOCHS` | Upper training epoch bound | Early stopping typically halts earlier |
| `alpha_vec` within focal loss | Class weighting | Increase sitting alpha cautiously |

---
## 8. Environment & Requirements
Tested on: Windows 10/11, Python 3.10 (Anaconda), CUDA optional (GPU speeds training).

### Core Python Packages
```
tensorflow>=2.13
pyspark>=3.4
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
openpyxl>=3.1
```
(Optional) for richer experimentation:
```
ipywidgets
notebook
``` 

### Create Conda Environment (PowerShell)
```powershell
conda create -n gesture-env python=3.10 -y
conda activate gesture-env
pip install --upgrade pip
pip install tensorflow pyspark pandas numpy scikit-learn matplotlib seaborn joblib openpyxl
```
> If you have an NVIDIA GPU, install the matching CUDA/CuDNN stack per the TensorFlow install guide, or use `pip install tensorflow==<gpu-matched-version>`.

### Verify Spark & Java
```powershell
where java
python -c "import pyspark;print(pyspark.__version__)"
```

---
## 9. Running the Project
1. Open the notebook `Gesture Recogination.ipynb`.
2. (Optional) Clear outputs & restart kernel for reproducibility.
3. Execute cells sequentially until feature engineering completes (look for confirmation logs about posture & stability features).
4. Run the **Training & Oversampling Pipeline** cell.
5. Run **Performance Visualization**, **Summary**, and **Post-Training Evaluation** cells.
6. Apply threshold tuning results (delta printed) when deploying inference.

### Quick Integrity Checks
- Confirm engineered feature dimension remains stable between runs (`artifacts/eng_dim.txt`).
- If you add/remove engineered features → delete old `artifacts/ckpt_epoch*.keras` or let the guard clean them.

---
## 10. Applying Threshold Adjustment at Inference
Given a predicted probability vector `p`:
1. Identify top class and second-best.
2. If sitting is second and (top_prob - sitting_prob) < `delta` (e.g., 0.18), choose sitting instead.
This logic is implemented in the evaluation utilities cell.

---
## 11. Persisted Artifacts
| Artifact | Purpose |
|----------|---------|
| `artifacts/ckpt_epoch*.keras` | Rolling model checkpoints |
| `artifacts/ensemble_members.txt` | Checkpoint filenames used for ensemble |
| `artifacts/seq_scaler.joblib` | StandardScaler for sequence channels |
| `artifacts/eng_scaler.joblib` | StandardScaler for engineered features |
| `artifacts/label_map.joblib` | Mapping label → index |
| `artifacts/eng_dim.txt` | Engineered feature dimension recorded at training |

---
## 12. Sample Current Performance (Representative)
| Metric | Value |
|--------|-------|
| Validation Accuracy | ~0.825 |
| Test Accuracy | ~0.798 |
| Macro F1 (pre-threshold) | ~0.796 |
| Sitting Recall (pre-threshold) | ~0.18 |
| Sitting Recall (post delta=0.18) | ~0.58 (val) |
| Cohen's Kappa | ~0.76 |

> Numbers will vary slightly with random seed, oversampling noise, and any new engineered features.

---
## 13. Troubleshooting
| Symptom | Likely Cause | Remedy |
|---------|--------------|--------|
| Feature dimension mismatch loading checkpoint | Added/removed engineered features post-training | Re-run from feature generation; old checkpoints auto-purged |
| Sitting recall stagnates | Static variance features insufficient | Add jerk / low-frequency energy / auxiliary static head |
| Validation loss oscillates early | LR too high or insufficient patience | Reduce LR or increase patience slightly |
| NaNs during training | Unclean raw data or scaling after oversample inconsistency | Re-run cleaning cells; ensure scaling only after final train set is fixed |
| Overfitting high-motion classes | Excess capacity | Reduce LSTM units or raise L2 |

---
## 14. Extending the System
- **Auxiliary Head**: Add a binary sitting-vs-other classifier sharing the backbone; weight auxiliary loss (0.2–0.3).
- **Spectral Features**: FFT-based low-band energy ratios for static vs dynamic separation.
- **Temporal Consistency Post-Filter**: Majority vote across adjacent windows in real-time deployment.
- **ONNX Export**: Convert best checkpoint for edge deployment (`tf2onnx.convert`).

---
## 15. Reproducibility Tips
- Set a global `SEED` (already used) and call `tf.keras.utils.set_random_seed(SEED)` (add if missing).
- Pin package versions in a `requirements.txt` or `environment.yml` (example below).

### Example `requirements.txt`
```
tensorflow==2.13.0
pyspark==3.4.1
pandas==2.0.3
numpy==1.24.4
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
joblib==1.3.2
openpyxl==3.1.2
```

---
## 16. Minimal Inference Snippet (Standalone)
```python
import joblib, numpy as np, tensorflow as tf
from tensorflow import keras

# Load artifacts
seq_scaler = joblib.load('artifacts/seq_scaler.joblib')
eng_scaler = joblib.load('artifacts/eng_scaler.joblib')
label_map = joblib.load('artifacts/label_map.joblib')
inv_map = {v:k for k,v in label_map.items()}
model = keras.models.load_model('artifacts/ckpt_epoch20_valloss0.1866.keras')  # choose best or ensemble externally

# X_seq_window: shape (T, F_seq); X_eng_row: shape (F_eng,)
X_seq_scaled = seq_scaler.transform(X_seq_window).reshape(1, *X_seq_window.shape)
X_eng_scaled = eng_scaler.transform(X_eng_row.reshape(1, -1))
probs = model.predict([X_seq_scaled, X_eng_scaled])[0]
label = inv_map[int(np.argmax(probs))]
print(label, probs.max())
```
Add threshold logic if applying sitting delta flip.

---
## 17. License
Specify your license (e.g., MIT, Apache 2.0) here.

---
## 18. Acknowledgments
- TensorFlow / Keras for model framework
- PySpark for scalable preprocessing potential
- scikit-learn for metrics & utilities

---
**Next Suggested Experiment Roadmap**
1. Add jerk & low-frequency spectral features.
2. Introduce auxiliary static/dynamic head.
3. Evaluate transition augmentations.
4. Export ONNX & build lightweight inference wrapper.

---
*Maintained within a single notebook for transparency; modularization into a package can be performed once feature set stabilizes.*

