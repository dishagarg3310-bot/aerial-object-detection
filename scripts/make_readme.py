"""Generate README.md from the real result files in reports/.

Run from the project folder:  python scripts\\make_readme.py
Classification numbers come from reports/*_test.json.
YOLOv8 test metrics are computed here by validating best weights on the detection test split.
"""

import glob
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

MODEL_KEYS = [
    ("Custom CNN", "custom_cnn"),
    ("MobileNetV2", "mobilenetv2"),
    ("ResNet50", "resnet50"),
    ("EfficientNetB0", "efficientnetb0"),
]
N_DRONE, N_BIRD = 94, 121  # test images per class (classification test set)


# ------------------------------------------------------------------ classification numbers
def load_rows():
    rows = []
    for title, key in MODEL_KEYS:
        path = REPORTS / f"{key}_test.json"
        if not path.exists():
            print(f"[warn] missing {path.name}, {title} left out of the tables")
            continue
        d = json.loads(path.read_text())
        tp = d["recall"] * N_DRONE
        d["missed"] = round(N_DRONE - tp)
        d["false_alarms"] = round(tp / d["precision"] - tp) if d["precision"] else 0
        d["title"], d["key"] = title, key
        rows.append(d)
    return rows


# ------------------------------------------------------------------ YOLO test metrics
def find_det_test_dir():
    target = ROOT / "data_det_test"
    if (target / "test" / "labels").exists():
        return target
    for zpath in glob.glob(str(Path.home() / "Downloads" / "test-*.zip")):
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            if any("test/labels/" in n for n in names):
                z.extractall(target)
                return target
    return None


def yolo_test_metrics():
    weights = MODELS / "yolov8s_best.pt"
    test_dir = find_det_test_dir()
    if not weights.exists() or test_dir is None:
        print("[warn] YOLO weights or detection test zip not found, YOLO numbers skipped")
        return None
    try:
        from ultralytics import YOLO

        yaml_path = ROOT / "data_det_test" / "data.yaml"
        yaml_path.write_text(
            f"path: {test_dir.as_posix()}\ntrain: test/images\nval: test/images\n"
            "test: test/images\nnames:\n  0: bird\n  1: drone\n"
        )
        m = YOLO(str(weights)).val(
            data=str(yaml_path), split="test", imgsz=416, device="cpu", workers=0, plots=False,
            verbose=False,
        )
        per_class = dict(zip([int(i) for i in m.box.ap_class_index], [float(x) for x in m.box.ap50]))
        return {
            "map50": float(m.box.map50), "map": float(m.box.map),
            "precision": float(m.box.mp), "recall": float(m.box.mr),
            "bird_ap50": per_class.get(0), "drone_ap50": per_class.get(1),
        }
    except Exception as exc:  # keep README generation alive
        print("[warn] YOLO validation failed:", exc)
        return None


# ------------------------------------------------------------------ README
def img(path, alt, width=None):
    p = REPORTS / path
    if not p.exists():
        return ""
    rel = p.relative_to(ROOT).as_posix()
    if width:
        return f'<img src="{rel}" alt="{alt}" width="{width}">\n'
    return f"![{alt}]({rel})\n"


def build(rows, yolo):
    f4 = lambda x: f"{x:.4f}"
    best = max(rows, key=lambda r: (r["test_accuracy"], r["f1"]))
    near = [r for r in rows if r["test_accuracy"] >= best["test_accuracy"] - 0.02]
    light = min(near, key=lambda r: r["model_size_mb"])
    fastest = min(rows, key=lambda r: r["train_time_min"])
    worst = min(rows, key=lambda r: r["test_accuracy"])

    table = "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed drones | False alarms | Train time (min) | Params (M) | Size (MB) |\n"
    table += "|---|---|---|---|---|---|---|---|---|---|---|\n"
    for r in rows:
        name = f"**{r['title']}**" if r is best else r["title"]
        table += (
            f"| {name} | {f4(r['test_accuracy'])} | {f4(r['precision'])} | {f4(r['recall'])} | "
            f"{f4(r['f1'])} | {f4(r['roc_auc'])} | {r['missed']} | {r['false_alarms']} | "
            f"{r['train_time_min']:.1f} | {r['params'] / 1e6:.2f} | {r['model_size_mb']:.1f} |\n"
        )

    yolo_block = ""
    if yolo:
        yolo_block = (
            "| Metric (test set) | Value |\n|---|---|\n"
            f"| mAP@50 | {yolo['map50']:.3f} |\n| mAP@50-95 | {yolo['map']:.3f} |\n"
            f"| Precision | {yolo['precision']:.3f} |\n| Recall | {yolo['recall']:.3f} |\n"
        )
        if yolo.get("bird_ap50") is not None and yolo.get("drone_ap50") is not None:
            yolo_block += f"| Bird AP@50 | {yolo['bird_ap50']:.3f} |\n| Drone AP@50 | {yolo['drone_ap50']:.3f} |\n"
            weaker = "bird" if yolo["bird_ap50"] < yolo["drone_ap50"] else "drone"
            yolo_block += (
                f"\nThe **{weaker}** class has the lower AP@50. Images often contain several small or "
                "overlapping objects, which makes localisation harder than whole-image classification.\n"
            )
    else:
        yolo_block = "See the training curves and confusion matrix below (YOLO test metrics are in the notebook).\n"

    return f"""# 🛰️ Aerial Object Classification & Detection (Bird vs Drone)

A deep learning project that classifies aerial images as **Bird** or **Drone** and locates them with
bounding boxes. It compares a **Custom CNN** with three **transfer learning** models (MobileNetV2,
ResNet50, EfficientNetB0), adds **YOLOv8** object detection, and serves everything through a
**Streamlit** web app.

**Use cases:** airport bird-strike prevention, drone detection in restricted airspace, wildlife
monitoring and aerial surveillance.

## 🎬 Demo

{img("app_bird.png", "App: bird prediction", 480)}{img("app_drone.png", "App: drone prediction", 480)}
{img("yolo_test_predictions.png", "YOLOv8 predictions on test images")}
## 📦 Dataset

| Task | Train | Validation | Test |
|---|---|---|---|
| Classification: bird / drone images | 1414 / 1248 | 217 / 225 | 121 / 94 |
| Detection: images with YOLO labels | 2728 | 448 | 224 |

* Classification images are RGB `.jpg`; detection labels use the YOLOv8 format `<class_id> <x_center> <y_center> <width> <height>` with `0 = bird`, `1 = drone`.
* The classification training set is only mildly imbalanced (bird:drone is about 1.13:1). It is handled with **class weights**, and results are reported with precision, recall and F1 instead of accuracy alone.
* The detection counts above are the actual number of files in the downloaded dataset.

## 🧪 Approach

1. **Data understanding:** folder structure, class counts, imbalance check and sample images.
2. **Preprocessing:** images resized to 224x224. The Custom CNN rescales pixels to [0, 1]; each pretrained model uses its own `preprocess_input`.
3. **Augmentation (training only):** horizontal flip, rotation, zoom, translation (cropping effect), brightness and contrast.
4. **Models:**
   * **Custom CNN:** 4 convolution blocks (32, 64, 128, 256 filters, two Conv layers each) with Batch Normalization, Max Pooling and Dropout, then Global Average Pooling, Dense(128) and a sigmoid output.
   * **Transfer learning:** MobileNetV2, ResNet50 and EfficientNetB0 pretrained on ImageNet with a new head (GlobalAveragePooling, Dropout 0.3, sigmoid). Phase 1 trains only the head (learning rate 1e-3); phase 2 fine-tunes the last 30 base layers (learning rate 1e-5).
5. **Training:** Adam, binary cross-entropy, class weights, `EarlyStopping`, `ModelCheckpoint` and `ReduceLROnPlateau`. Metrics tracked: accuracy, precision, recall and F1.
6. **Evaluation:** confusion matrix, classification report and accuracy/loss curves on the held-out test set.
7. **Detection:** YOLOv8s fine-tuned from COCO weights, 30 epochs at 416x416, batch 32, seed 42.

## 📊 Results: classification (test set, 215 images)

Precision, recall and F1 are for the **drone** class. "Missed drones" are drones predicted as birds and
"False alarms" are birds predicted as drones (derived from recall and precision).

{table}
{img("model_comparison.png", "Model comparison chart")}
**Findings**

* **Best accuracy: {best['title']}** ({best['test_accuracy']:.2%} accuracy, F1 {best['f1']:.3f}).
* **Lightweight choice: {light['title']}** is within 2 percentage points of the best accuracy at only {light["model_size_mb"]:.1f} MB, which makes it a good choice for lightweight deployment.
* **Fastest to train: {fastest['title']}** ({fastest['train_time_min']:.1f} min).
* **{worst['title']}** is the weakest ({worst['test_accuracy']:.2%} accuracy), which shows the benefit of transfer learning on a small dataset.
* In a security setting a missed drone is more costly than a false alarm, so recall for the drone class is the metric to watch.
* The test set is small (215 images), so a difference of one or two images between the top models is not statistically meaningful.

### Training curves and confusion matrices

{img("custom_cnn_curves.png", "Custom CNN curves")}{img("custom_cnn_confusion.png", "Custom CNN confusion matrix", 380)}
{img("mobilenetv2_curves.png", "MobileNetV2 curves")}{img("mobilenetv2_confusion.png", "MobileNetV2 confusion matrix", 380)}
{img("resnet50_curves.png", "ResNet50 curves")}{img("resnet50_confusion.png", "ResNet50 confusion matrix", 380)}
{img("efficientnetb0_curves.png", "EfficientNetB0 curves")}{img("efficientnetb0_confusion.png", "EfficientNetB0 confusion matrix", 380)}
## 🎯 Results: YOLOv8 detection

{yolo_block}
{img("yolo/results.png", "YOLOv8 training results")}{img("yolo/confusion_matrix.png", "YOLOv8 confusion matrix", 480)}
## 🖥️ Streamlit app

* Upload a `.jpg` or `.png` image.
* Choose the classification model and see **Bird / Drone with a confidence score**.
* Optional **YOLOv8 detection** with bounding boxes, object counts and an adjustable confidence threshold.
* A tab with the model comparison table and an About tab.

```bash
streamlit run app/app.py
```

## 📁 Project structure

```
aerial-object-detection/
├── app/app.py              # Streamlit app
├── models/                 # trained models (ResNet50 not included, see note)
├── notebooks/              # training and evaluation notebook (Google Colab)
├── reports/                # metrics (json/csv), curves, confusion matrices, YOLO plots
├── scripts/make_readme.py  # builds this README from the result files
└── requirements.txt
```

## ▶️ How to run

```bash
git clone https://github.com/dishagarg3310-bot/aerial-object-detection.git
cd aerial-object-detection
python -m venv venv
venv\\Scripts\\activate        # Windows
pip install -r requirements.txt
streamlit run app/app.py
```

**Note on ResNet50:** its weights file is about 210 MB, which is above GitHub's 100 MB file limit, so it is
not stored in the repository. The app automatically lists only the models found in `models/`. To get ResNet50,
re-run the notebook (about 6 minutes on a free Colab T4 GPU) and copy `resnet50.keras` into `models/`.

Training was done in Google Colab on a T4 GPU; the notebook in `notebooks/` contains every step with outputs.

## ⚠️ Limitations and future work

* The test set is small, so small metric differences should be read with care.
* Images with many small or overlapping objects are the hardest case for detection.
* Possible improvements: more training data, stronger augmentation, a larger YOLO model, test-time augmentation, video / real-time inference, and deployment on Streamlit Community Cloud.

## 👩‍💻 Author

**Disha Agrawal**, B.Tech Computer Science (AI), Banasthali Vidyapith
GitHub: [dishagarg3310-bot](https://github.com/dishagarg3310-bot)
"""


def main():
    rows = load_rows()
    if not rows:
        raise SystemExit("No *_test.json files found in reports/. Copy them from the Colab results first.")
    yolo = yolo_test_metrics()
    (ROOT / "README.md").write_text(build(rows, yolo), encoding="utf-8")
    print("README.md written.")
    best = max(rows, key=lambda r: (r["test_accuracy"], r["f1"]))
    print("\n--- numbers for the video ---")
    for r in rows:
        print(f"{r['title']:15s} accuracy {r['test_accuracy']:.2%}  drone recall {r['recall']:.2%}  size {r['model_size_mb']:.0f} MB")
    print("Best model:", best["title"])
    if yolo:
        print(f"YOLOv8 test: mAP50 {yolo['map50']:.3f}, mAP50-95 {yolo['map']:.3f}, "
              f"precision {yolo['precision']:.3f}, recall {yolo['recall']:.3f}")


if __name__ == "__main__":
    main()
