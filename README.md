# Intelligent Driver-View Road Scene Perception System

A modular, multi-stream computer-vision system for real-time understanding of the road environment from a driver's point of view. It processes images and video to detect objects, segment lane markings, recognize Iranian traffic signs, read sign text, classify traffic-light states, and read license plates, all behind a single desktop GUI that does not require a high-end GPU.

> Developed as an **internship project** at **Mehrinformatic** (AI Team) over four months, in the areas of ADAS, smart-city monitoring and machine vision. Submitted to the *Young Thinkers and Scientists Festival* (Idea Makers category).

---

## Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Models](#models)
- [Results and Current Status](#results-and-current-status)
- [Dataset](#dataset)
- [GUI](#gui)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Experiments and Notebooks](#experiments-and-notebooks)
- [Project Journey](#project-journey)
- [Limitations and Roadmap](#limitations-and-roadmap)
- [Acknowledgements and Licenses](#acknowledgements-and-licenses)

---

## Features

| Module | Task | Core technology |
|---|---|---|
| Object detection | Vehicles, pedestrians, motorcycles, bicycles, traffic lights | YOLO-World (open-vocabulary, zero-shot) |
| Lane detection | Solid / dashed lines and road edges | SAM 3 (Segment Anything Model 3) with text prompts |
| Traffic-sign recognition | Detection + fine-grained classification of **226** Iranian sign classes | YOLO-World + EfficientNetV2 |
| Sign text OCR | Persian and English text/digits on signs (e.g. speed limits) | EasyOCR with CLAHE enhancement |
| Traffic-light analysis | Box + color state (red / green / yellow / off) and countdown digits | YOLO (CSPDarknet + PANet), single-stage |
| License-plate recognition (ANPR) | Plate detection, character reading, plate-type classification | Two-stage YOLO |
| GUI | Run any model individually or together on images and video, with live output | Desktop application |

## System Architecture

The AI components are chained as a cascaded, multi-stream pipeline:

1. **Video ingestion**: raw high-resolution frames from a camera or video file.
2. **Primary perception branch**: YOLO-World localizes objects globally while SAM 3 extracts lane masks, in parallel.
3. **Deep classification branch**: regions suspected to be signs or plates are cropped and routed in parallel to the specialized networks (EfficientNet classifier, OCR, plate reader).
4. **Aggregation and UI**: results are merged, confidence scores computed, and the final overlay is drawn on the frame and in side panels without dropping the frame rate.

```
 Frame ──► YOLO-World ─┬─► sign crops  ──► EfficientNetV2 ─┐
   │                   ├─► plate crops ──► YOLO (chars)  ──┼──► Aggregation ──► GUI
   │                   └─► sign crops  ──► OCR ────────────┘
   └────► SAM 3 (lane masks) ───────────────────────────────┘
```

## Models

### Object detection: YOLO-World
A pre-trained vision-language detector. Zero-shot, text-prompted detection lets the system find a wide range of traffic objects (cars, trucks, pedestrians, motorcycles, traffic lights) at real-time speed without heavy retraining. Its output drives the cropping of sign and plate regions.

### Lane detection: SAM 3
Semantic/instance segmentation of solid lines, dashed lines and road edges using text prompts and temporal mask propagation across video frames. It is considerably more robust than classical edge-based methods against asphalt noise, glare, wet roads and faded paint. Earlier experiments with MobileNetV2 and a U-Net with skip connections plus a trapezoidal ROI filter are kept as lightweight alternatives.

### Traffic-sign classification: EfficientNetV2
A two-stage pipeline: YOLO-World finds and crops signs, then EfficientNetV2 classifies the crop. EfficientNet was chosen after benchmarking against a baseline CNN, a deeper CNN with BatchNorm, VGGNet and ResNet, for its balance of speed and accuracy. Training uses two phases (frozen backbone, then partial fine-tuning), class weighting, Focal Loss / Categorical Cross-Entropy and label smoothing.

### Sign text recognition (OCR)
Reads Persian and English words and digits from signs, especially route-guidance signs and speed limits, with CLAHE contrast enhancement and a confidence threshold.

### Traffic-light recognition
An end-to-end YOLO-based model that outputs the light's bounding box, its color state with confidence, and the countdown digits.

### License-plate recognition
Trained on Iranian plates. The pipeline locates the plate, crops and upscales it (4x), reads the characters with a second YOLO model, and maps the Persian letter to a vehicle category (private, taxi, public, government, disabled).

## Results and Current Status

| Model | Dataset | Metric |
|---|---|---|
| EfficientNetV2 sign classifier (226 classes) | Custom Iranian sign dataset | **98.27%** train / **95.79%** validation accuracy |
| Custom CNN (43 classes) | PTSD | 99.8% train / 94.22% test accuracy |
| ResNet two-phase experiment | Early prototype | 99.55% validation accuracy |
| 5-layer CNN traffic-light classifier (4 states) | S2TLD | 97.65% test accuracy |

**Important:** the 226-class sign classifier has **not yet been evaluated on an independent real-world test set**. Building that test set is in progress, so the validation numbers above should not be read as final real-world performance.

## Dataset

A custom Iranian traffic-sign dataset was collected and prepared by the team over about three months:

- **226 classes**, targeting roughly **1,000 images per class**
- Built to fix the class imbalance and limited class count of public datasets used earlier (GTSRB and the Persian Traffic Sign Dataset, PTSD)

Other datasets used during experimentation: GTSRB, PTSD (43 native classes, 14,400+ training images) and S2TLD (traffic lights).

> Dataset availability: *add a download link or a note here, see "Repository Structure".*

## GUI

The desktop GUI lets you run each model separately or together on a chosen image or video and shows results in real time. It is designed to run **without a high-end GPU**. The GUI code is included so you can restyle it or plug in additional models.

## Repository Structure

> Adjust to match your final upload.

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── models/
│   ├── object_detection/        # YOLO-World usage + code
│   ├── lane_detection/          # SAM 3 pipeline
│   ├── sign_classification/     # training / inference code (+ weights, see below)
│   ├── ocr/
│   ├── traffic_light/
│   └── license_plate/
├── gui/                         # GUI source code
├── notebooks/
│   ├── experiments/             # practice implementations
│   └── sign_detection_and_classification.ipynb   # main sign pipeline
├── docs/
│   ├── report.pdf               # full project report (Persian)
│   └── images/                  # screenshots and result figures
└── samples/                     # example images / short result videos
```

## Getting Started

> The commands below are a template. Replace file names with the real ones in your repository.

```bash
# 1. Clone
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Create an environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download model weights (see "Model Weights" below)

# 5. Launch the GUI
python gui/main.py
```

### Model Weights

Model weights are **not stored in this repository** because of their size.

- **SAM 3 (lane detection):** this is Meta's pre-trained model and is not redistributed here. Download it from its official source (e.g. the official SAM 3 page / Hugging Face; you may need to accept its license and request access), then place it in `models/lane_detection/sam3/`.
- **YOLO-World:** pre-trained third-party model, not included. It is downloaded automatically by Ultralytics on first run, or place the weights in `models/object_detection/`.
- **OCR (EasyOCR):** not included. EasyOCR downloads its Persian and English models automatically on first use.
- **Project-trained models** (EfficientNetV2 sign classifier, traffic light, license plate, etc.): included in this repository or available from *<add link: Releases / Hugging Face / Google Drive>*; place each file in its module folder under `models/`.

Expected layout after downloading:

```
models/
├── lane_detection/sam3/
├── object_detection/
├── sign_classification/
├── traffic_light/
└── license_plate/
```

**Main dependencies:** Python, PyTorch, TensorFlow/Keras, Ultralytics (YOLO / YOLO-World), SAM 3, EasyOCR, OpenCV, NumPy.

**Retraining:** each model folder contains its training code next to its weights. If a model underperforms on your data, retrain it with that code. The practice notebooks document what was tried and the pitfalls found, which can save time.

## Experiments and Notebooks

| Notebook | Summary |
|---|---|
| `multi sign classifier.ipynb` | First two-stage prototype: HSV color masking (red/blue/yellow) + morphology for detection, GrabCut background removal, CLAHE, two-phase ResNet fine-tuning. |
| `persian-traffic-sign-cnn.ipynb` | Organizing and loading the PTSD dataset (43 classes, 224x224) as a benchmark for CNN and VGG16. |
| `traffic_sign.ipynb` | Reducing false positives in classical detection with CLAHE on the LAB lightness channel, erosion, and an aspect-ratio filter (0.5 to 1.5). |
| `traffic_sign2.ipynb` | Adds a "background" class (class 43) built from random/noisy crops so wrong crops are not classified as signs. |
| `traffic-signs.ipynb` | Data cleaning by brightness/variance thresholds and a lightweight 3-block CNN with augmentation. |
| `traffic light.ipynb` | S2TLD XML parsing, 64x64 crops, CLAHE, 5-layer CNN for red / green / yellow / off. |
| `last_one.ipynb` | PTSD with CLAHE preprocessing and augmentation, plus bilingual EasyOCR validation of sign contents. |
| `sign_detection_and_classification.ipynb` | **Main module.** 80/20 split, two-phase EfficientNetV2 training, YOLO-World localization with text prompts, and video processing with frame skipping (detection every 3rd frame). |

## Project Journey

The sign-detection strategy evolved from classical color segmentation and contours, to a supervised YOLOv8 detector, and finally to YOLO-World with the text prompt "traffic sign" and adaptive padding to preserve the sign's aspect ratio. Classification was benchmarked across several architectures before settling on EfficientNetV2. Early training on GTSRB and PTSD exposed class imbalance and a small number of classes, which motivated building the 226-class dataset.

## Limitations and Roadmap

- [ ] Build a real-world test set for the 226-class sign classifier and re-evaluate (in progress)
- [ ] Improve models based on test-set findings
- [ ] Add more models or restyle the GUI
- [ ] Quantitative evaluation of lane, plate and traffic-light modules

## Acknowledgements and Licenses

- Built with YOLO-World / Ultralytics, SAM 3, EfficientNet, EasyOCR, PyTorch, TensorFlow and OpenCV.
- Datasets: GTSRB, PTSD, S2TLD, plus the team's custom dataset.
- Please check the licenses of the third-party models and datasets above (for example, Ultralytics YOLO is AGPL-3.0 licensed) before commercial use.

This project is released under the **<choose a license>** license. See [LICENSE](LICENSE).

## Author and Contributions

I designed and implemented the entire project during my internship, including:

- Collection and preparation of the 226-class Iranian traffic-sign dataset
- All models: object detection, lane detection, sign classification, OCR, traffic-light recognition and license-plate recognition
- The cascaded pipeline that connects the modules
- The desktop GUI
- All experiments and practice notebooks, and the project report

## Contact

Created during an internship at Mehrinformatic (AI Team). *Add your name / GitHub / email here*
