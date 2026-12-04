# 🛰️ Aerial Object Classification & Detection (Bird vs Drone)

A deep learning project that classifies aerial images as **Bird** or **Drone** and locates them with
bounding boxes. It compares a **Custom CNN** with three **transfer learning** models (MobileNetV2,
ResNet50, EfficientNetB0), adds **YOLOv8** object detection, and serves everything through a
**Streamlit** web app.

**Use cases:** airport bird-strike prevention, drone detection in restricted airspace, wildlife
monitoring and aerial surveillance.

## 🎬 Demo


![YOLOv8 predictions on test images](reports/yolo_test_predictions.png)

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

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed drones | False alarms | Train time (min) | Params (M) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| Custom CNN | 0.9163 | 0.9318 | 0.8723 | 0.9011 | 0.9749 | 12 | 6 | 14.6 | 1.21 | 14.7 |
| MobileNetV2 | 0.9767 | 0.9785 | 0.9681 | 0.9733 | 0.9985 | 3 | 2 | 3.8 | 2.26 | 21.9 |
| **ResNet50** | 0.9907 | 1.0000 | 0.9787 | 0.9892 | 0.9997 | 2 | 0 | 6.2 | 23.59 | 210.7 |
| EfficientNetB0 | 0.9860 | 0.9892 | 0.9787 | 0.9840 | 0.9989 | 2 | 1 | 5.0 | 4.05 | 29.1 |


**Findings**

* **Best accuracy: ResNet50** (99.07% accuracy, F1 0.989).
* **Lightweight choice: MobileNetV2** is within 2 percentage points of the best accuracy at only 21.9 MB, which makes it a good choice for lightweight deployment.
* **Fastest to train: MobileNetV2** (3.8 min).
* **Custom CNN** is the weakest (91.63% accuracy), which shows the benefit of transfer learning on a small dataset.
* In a security setting a missed drone is more costly than a false alarm, so recall for the drone class is the metric to watch.
* The test set is small (215 images), so a difference of one or two images between the top models is not statistically meaningful.

### Training curves and confusion matrices

![Custom CNN curves](reports/custom_cnn_curves.png)
<img src="reports/custom_cnn_confusion.png" alt="Custom CNN confusion matrix" width="380">

![MobileNetV2 curves](reports/mobilenetv2_curves.png)
<img src="reports/mobilenetv2_confusion.png" alt="MobileNetV2 confusion matrix" width="380">

![ResNet50 curves](reports/resnet50_curves.png)
<img src="reports/resnet50_confusion.png" alt="ResNet50 confusion matrix" width="380">

![EfficientNetB0 curves](reports/efficientnetb0_curves.png)
<img src="reports/efficientnetb0_confusion.png" alt="EfficientNetB0 confusion matrix" width="380">

## 🎯 Results: YOLOv8 detection

| Metric (test set) | Value |
|---|---|
| mAP@50 | 0.807 |
| mAP@50-95 | 0.539 |
| Precision | 0.867 |
| Recall | 0.758 |
| Bird AP@50 | 0.720 |
| Drone AP@50 | 0.894 |

The **bird** class has the lower AP@50. Images often contain several small or overlapping objects, which makes localisation harder than whole-image classification.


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
venv\Scripts\activate        # Windows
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
