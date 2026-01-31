# Image Forgery Detection — README 🔧

## Project Overview 💡
This project provides a simple GUI application (`image_for.py`) for experimenting with image forgery detection using a fusion of lightweight deep learning models and classical SIFT+SVM features. The GUI helps you load datasets, preprocess images, generate fused deep features from pretrained networks, train an SVM classifier on fused features, test single images, and compare performance via plots and confusion matrices.

---

## Files
- `image_for.py` — Main script that launches a Tkinter GUI and contains all functionality (dataset loading, preprocessing, model feature extraction, SVM training/testing, visualization).

---

## High-level Workflow
1. Upload dataset folders (two folders: `Au` and `Tp`) via the **Upload Dataset** button. The code expects folder names to end with `Au` (Authentic) and `Tp` (Tampered).
2. Click **Preprocess Dataset** to load, resize (224×224) and preprocess images using MobileNetV2's `preprocess_input`.
3. Click **Generate Fusion Model** to:
   - Split dataset into train/test (80/20).
   - Load 3 pretrained models (MobileNetV2, EfficientNetB0, and another MobileNetV2), compute prediction-based metrics for each (accuracy, precision, recall, F1) on the test split, and extract penultimate-layer features from each model.
   - Concatenate (horizontally) extracted features to create fused feature vectors.
4. Click **Fusion SVM** to train an RBF SVM on the fused features from the training split and evaluate on test split (metrics + confusion matrix).
5. Use **Upload Test Image** to classify a single image using the trained Fusion SVM.
6. Click **SIFT + SVM** to run a baseline classical pipeline: detect SIFT descriptors, flatten and pad to length 500, train an SVM, and report metrics.
7. **Comparison Graph** displays a bar chart comparing Accuracy/Precision/Recall/F1 for all used methods.

---

## GUI Buttons (detailed) 🔳
- **Upload Dataset** — Choose a folder. The script checks the selected folder name: if it ends with `Au`, it stores as Authentic path; if it ends with `Tp`, it stores as Tampered path. You must select both folders (two separate operations).
- **Preprocess Dataset** — Reads images from loaded `Au` and `Tp` folders, resizes to 224×224, applies MobileNetV2 preprocessing, and stores in memory for later steps.
- **Generate Fusion Model** — Splits data (80/20), loads pretrained models (MobileNetV2, EfficientNetB0, MobileNetV2), calculates per-model classification metrics using the ImageNet predicted class index (mapped to 0 or 1 by >0), and extracts penultimate-layer features for fusion.
- **Fusion SVM** — Trains an RBF-kernel SVM on fused features and displays metrics + confusion matrix.
- **Upload Test Image** — Lets you choose one image, extracts features using the same models and pipeline and then uses the trained Fusion SVM to predict `Authentic` or `Forged`.
- **SIFT + SVM** — Uses OpenCV SIFT to compute descriptors, flattens and pads to a fixed vector length of 500 per image, trains an SVM and reports metrics.
- **Comparison Graph** — Shows a bar chart comparing metrics across models and methods.
- **Exit** — Closes GUI.

---

## Key Implementation Notes & Caveats ⚠️
- The code uses `MobileNetV2`'s `preprocess_input` for all images (also used for EfficientNetB0), which is a simplification — different models have different recommended preprocessing.
- Per-model baseline metrics are obtained by applying the pretrained models' ImageNet predictions and mapping predicted class index to binary by checking if the argmax is `> 0`. This is a coarse heuristic and not a class-specific trained mapping — expect these metrics to be meaningless as a real forgery detector; the fusion-based SVM on extracted features is the intended classifier.
- SIFT requires OpenCV built with non-free modules (use `opencv-contrib-python` package). The code uses `cv2.SIFT_create()`.
- Feature sizes: penultimate layer vectors from each model are concatenated into a single fused vector for the SVM.
- `uploadDataset()` checks folder name endings exactly: folder should end with `Au` and `Tp` (case-sensitive). If you name folders differently, the script will ask you to select the correct folders.
- Model weights will be downloaded automatically from the Internet when first used (ensure network access).
- Large memory / compute usage: loading multiple pretrained models and running feature extraction can be heavy. GPU (TensorFlow) helps but is optional.

---

## Dependencies & Recommended Versions 🧰
- Python 3.8–3.11
- Packages (install via pip):
  - tensorflow (2.8+) or a recent 2.x release
  - numpy
  - opencv-contrib-python (for SIFT)
  - scikit-learn
  - matplotlib
  - seaborn
  - pandas
  - tkinter (usually included with Python on Windows)

Example pip install command:

pip install tensorflow numpy opencv-contrib-python scikit-learn matplotlib seaborn pandas

Note: On some environments you may need to install a specific TensorFlow wheel (CPU vs GPU) or use `pip install tensorflow-cpu` depending on GPU availability.

---

## Dataset Structure (expected) 📁
Place your dataset like this:

```
dataset/
  Au/    ← Authentic images (any common image format)
  Tp/    ← Tampered (forged) images
```

When using the GUI, select each folder with **Upload Dataset** and make sure the selected path names end with `Au` / `Tp` respectively.

---

## How to Run ▶️
1. Open a terminal (PowerShell) and navigate to the project folder containing `image_for.py`:

   cd "d:\major-project\New folder"

2. (Optional) Create and activate a virtual environment:

   python -m venv venv
   .\venv\Scripts\Activate

3. Install dependencies (see above).

4. Run the script:

   python image_for.py

5. The GUI window will appear. Use the buttons in the order described above.

---

## Troubleshooting & Tips ✅
- If SIFT fails: ensure you have `opencv-contrib-python` installed rather than `opencv-python`.
- If model weight downloads fail: ensure the environment has internet access and permissions to write to the cache directory used by TensorFlow/Keras.
- If the GUI freezes during model prediction/feature extraction: feature extraction is CPU/GPU intensive and runs in the main thread; expect the GUI to be unresponsive while models run. For a smoother UX, consider running heavy operations in background threads.
- If images aren’t detected: ensure files in `Au`/`Tp` are valid image formats readable by OpenCV.

---

## Potential Improvements ✨
- Train the deep models (or fine-tune) on the specific authentic/forged dataset rather than relying on ImageNet top-layer predictions.
- Replace ad-hoc label mapping (argmax > 0) with a proper retraining step or calibration layer for binary classification.
- Add progress bars and background threads for long-running tasks.
- Persist trained SVM models to disk (pickle) so you can reuse them without retraining.

---

## Contact / License
This README documents `image_for.py`. Use and modify freely; adapt or improve models and pipelines as needed for research or experimentation.

---

If you want, I can also add a short comments section at the top of `image_for.py` describing its flow, or implement model persistence (save/load SVM). Would you like me to do that? ✅
