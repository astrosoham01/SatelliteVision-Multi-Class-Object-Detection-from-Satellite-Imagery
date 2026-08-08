<p align="center">
  <img src="docs/images/airport_detection.jpg" alt="SatelliteVision — Airport Detection" width="100%"/>
</p>

<h1 align="center">🛰️ SatelliteVision</h1>
<h3 align="center">Multi-Class Object Detection from Satellite Imagery</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=white" alt="YOLOv8"/>
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
</p>

<p align="center">
  A real-time defense intelligence dashboard that detects <strong>20+ classes of objects</strong> in satellite and aerial imagery — from airports and ships to tanks and military vehicles — powered by dual YOLOv8 models with a premium visualization pipeline and live rocket launch monitoring.
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Detection Samples](#-detection-samples)
- [Features](#-features)
- [Architecture](#-architecture)
- [Models](#-models)
- [Dataset](#-dataset)
- [Training Results](#-training-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [References](#-references)
- [License](#-license)

---

## 🔭 Overview

**SatelliteVision** is an end-to-end object detection system built for analyzing satellite and aerial imagery. It combines two specialized YOLOv8 models:

1. **DIOR Model** — Trained on the DIOR remote sensing dataset to detect **20 classes** of objects visible in satellite imagery (airports, ships, bridges, storage tanks, vehicles, sports facilities, etc.)
2. **Military Model** — Trained on a custom dataset to detect **7 classes** of ground military assets (tanks, BMPs, military trucks, Grad/Smerch rocket systems, Tiger vehicles)

Both models feed into a **premium bounding-box renderer** that draws threat-categorized, color-coded annotations with confidence bars, rounded corners, and a summary overlay — all served through a sleek dark-themed web dashboard built with FastAPI.

---

## 🎯 Detection Samples

### Satellite — Airport Detection (DIOR Model)
> YOLOv8 detecting airports and infrastructure from satellite imagery of Chhatrapati Shivaji Maharaj International Airport, Mumbai.

<p align="center">
  <img src="docs/images/airport_detection.jpg" alt="Airport Detection" width="90%"/>
</p>

### Satellite — Ship Detection at Port (DIOR Model)
> Multiple ships detected at Mumbai Port with confidence scores ranging from 0.26 to 0.87.

<p align="center">
  <img src="docs/images/ship_detection_port.jpg" alt="Ship Detection at Port" width="90%"/>
</p>

### Satellite — Harbor & Ship Detection (DIOR Model)
> Wider area detection at harbor showing ship and vehicle detections.

<p align="center">
  <img src="docs/images/harbor_detection.jpg" alt="Harbor Detection" width="90%"/>
</p>

### Satellite — Military Vehicle Staging Area
> Satellite imagery (MAXAR) of a military vehicle staging area — the type of imagery the Military Model is trained to analyze.

<p align="center">
  <img src="docs/images/military_satellite.jpg" alt="Military Satellite Imagery" width="90%"/>
</p>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Dual-Model Detection** | Run DIOR (remote sensing), Military (ground vehicles), or both simultaneously |
| 🖼️ **Drag & Drop Upload** | Upload satellite/aerial imagery via drag-and-drop or file browser |
| 🎨 **Premium Annotations** | Threat-categorized bounding boxes with rounded corners, confidence bars, and color coding |
| 📊 **Threat Classification** | Automatic CRITICAL / HIGH / MEDIUM / LOW threat level assignment |
| 🚀 **Live Launch Monitor** | Real-time rocket launch schedule from The Space Devs API with countdown timers |
| ⚙️ **Adjustable Confidence** | Slider to tune detection confidence threshold (0.05 – 0.95) |
| 🌑 **Dark Theme Dashboard** | Glassmorphism UI with animations and responsive layout |
| 📈 **Detection Stats** | Live counters for total detections and threat-level breakdowns |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Browser (Frontend)                     │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────┐ │
│  │ Image Upload │  │ Detection UI │  │ Launch Schedule │ │
│  └──────┬──────┘  └──────▲───────┘  └────────▲────────┘ │
└─────────┼────────────────┼──────────────────┼───────────┘
          │ POST /api/detect      GET /api/launches
          ▼                │                  │
┌─────────────────────────────────────────────────────────┐
│                  FastAPI Backend (app.py)                 │
│                                                          │
│  ┌──────────────────┐  ┌──────────────────────────────┐ │
│  │  DIOR YOLOv8     │  │  Military YOLOv8             │ │
│  │  (20 classes)     │  │  (7 classes)                 │ │
│  │  imgsz=800        │  │  imgsz=640                   │ │
│  └────────┬─────────┘  └────────────┬─────────────────┘ │
│           │                          │                    │
│           ▼                          ▼                    │
│  ┌──────────────────────────────────────────┐            │
│  │     Premium Box Renderer (draw_utils.py) │            │
│  │  • Threat-categorized colors             │            │
│  │  • Rounded corners + confidence bars     │            │
│  │  • Summary overlay                       │            │
│  └──────────────────────────────────────────┘            │
│                                                          │
│  ┌──────────────────────────────────────────┐            │
│  │  Space Devs Launch API (cached 5 min)    │────────────│
│  └──────────────────────────────────────────┘            │
└──────────────────────────────────────────────────────────┘
```

---

## 🤖 Models

### DIOR Model (Remote Sensing — 20 Classes)

| Property | Value |
|----------|-------|
| **Architecture** | YOLOv8n (Nano) |
| **Training** | 50 epochs, batch 16, imgsz 800 |
| **Dataset** | DIOR (23,463 images, 192,472 instances) |
| **Classes** | 20 remote sensing object categories |
| **Optimizer** | Auto (AdamW) |
| **Pretrained** | ✅ COCO pretrained backbone |
| **Platform** | Trained on Kaggle |

**DIOR Model — 20 Detectable Classes:**

| Category | Classes |
|----------|---------|
| 🏟️ Sports | `baseballfield`, `basketballcourt`, `golffield`, `groundtrackfield`, `tenniscourt`, `stadium` |
| 🏗️ Infrastructure | `airport`, `bridge`, `overpass`, `dam`, `chimney`, `trainstation` |
| 🚢 Maritime | `ship`, `harbor` |
| ✈️ Aviation | `airplane` |
| 🚗 Transport | `vehicle`, `Expressway-Service-area`, `Expressway-toll-station` |
| 🔋 Energy/Storage | `storagetank`, `windmill` |

### Military Model (Ground Vehicles — 7 Classes)

| Property | Value |
|----------|-------|
| **Architecture** | YOLOv8 |
| **Dataset** | Custom military vehicle dataset |
| **Classes** | 7 military asset categories |
| **Inference Size** | 640×640 |

**Military Model — 7 Detectable Classes:**

| Threat Level | Classes |
|-------------|---------|
| 🔴 CRITICAL | `tank`, `BMP`, `Grad`, `Smerch`, `Military truck`, `Tiger` |
| ⚪ OTHER | `undefined` |

> **📖 Model Documentation:** Full YOLOv8 architecture details, training guides, and API reference are available in the [Ultralytics Documentation](https://docs.ultralytics.com/).

---

## 📦 Dataset

### DIOR Dataset (Detection in Optical Remote Sensing)

The DIOR model is trained on the **DIOR dataset**, one of the largest and most diverse public benchmarks for object detection in optical remote sensing images.

| Property | Value |
|----------|-------|
| **Images** | 23,463 |
| **Instances** | 192,472 object annotations |
| **Classes** | 20 |
| **Image Size** | 800 × 800 pixels |
| **Spatial Resolution** | 0.5m to 30m |
| **Source** | Google Earth |

**Dataset Label Distribution (Military Model):**

<p align="center">
  <img src="docs/images/dataset_labels.jpg" alt="Dataset Label Distribution" width="80%"/>
</p>

> **📥 Download the DIOR Dataset:**  
> [Google Drive — DIOR Dataset](https://drive.google.com/open?id=1UdlgHk49iu6WpcJ5467iT-UqNPpx__CC)

> **📄 DIOR Dataset Paper:**  
> Li, K., Wan, G., Cheng, G., Meng, L., & Han, J. (2020). *Object detection in optical remote sensing images: A survey and a new benchmark.* ISPRS Journal of Photogrammetry and Remote Sensing, 159, 296–307.  
> [Read the paper on ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0924271619302825)

---

## 📈 Training Results

### Training & Validation Curves

> Loss curves (box, cls, dfl) and metrics (precision, recall, mAP50, mAP50-95) over 50 epochs of training.

<p align="center">
  <img src="docs/images/training_results.png" alt="Training Results" width="95%"/>
</p>

### Confusion Matrix (Normalized — Military Model)

<p align="center">
  <img src="docs/images/confusion_matrix.png" alt="Confusion Matrix" width="70%"/>
</p>

---

## 🚀 Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/astrosoham01/SatelliteVision-Multi-Class-Object-Detection-from-Satellite-Imagery.git
cd SatelliteVision-Multi-Class-Object-Detection-from-Satellite-Imagery

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install fastapi uvicorn ultralytics opencv-python-headless pillow httpx python-multipart numpy

# 4. Download model weights
# Place your trained weights:
#   - DIOR model    → best (1).pt          (root directory)
#   - Military model → Military Intel/best.pt
```

> ⚠️ **Note:** Model weight files (`.pt`) are not included in the repository due to size constraints. You need to train your own or obtain the weights separately.

---

## 💻 Usage

### Run the Web Dashboard

```bash
python app.py
```

The dashboard will be available at **http://localhost:8000**

### Run Standalone Detection (CLI)

```bash
python test.py
```

This runs inference on a test image and saves results to `runs/detect/predict/`.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/detect` | Upload image for detection. Query params: `model` (dior/military/both), `confidence` (0.05–0.95) |
| `GET` | `/api/launches` | Get upcoming rocket launch schedule (cached 5 min) |
| `GET` | `/` | Serve the web dashboard |

### API Example (cURL)

```bash
curl -X POST "http://localhost:8000/api/detect?model=both&confidence=0.25" \
     -F "file=@satellite_image.jpg"
```

---

## 📁 Project Structure

```
SatelliteVision/
├── app.py                  # FastAPI backend — routes, model loading, API
├── draw_utils.py           # Premium bounding box renderer with threat colors
├── test.py                 # Standalone CLI detection script
├── args.yaml               # Training hyperparameters / config
├── .gitignore              # Excludes weights, videos, cache, runs/
│
├── static/                 # Frontend assets
│   ├── index.html          # Dashboard HTML
│   ├── style.css           # Dark theme + glassmorphism styles
│   └── app.js              # Upload, detection API, launch schedule logic
│
├── Military Intel/         # Military model assets
│   ├── best.pt             # Military model weights (git-ignored)
│   ├── Sample1.jpg         # Sample military satellite imagery
│   ├── Army2016demo-007.jpg
│   └── DefenseVisionAI_Export/
│       ├── results.png     # Training curves
│       ├── results.csv     # Epoch-by-epoch metrics
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── labels.jpg      # Dataset distribution
│       └── args.yaml       # Military model training config
│
├── testing images/         # Sample satellite test images
│   ├── image.png           # Mumbai airport satellite image
│   └── image copy.png
│
├── docs/images/            # README images
│
├── best (1).pt             # DIOR model weights (git-ignored)
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Object Detection** | [Ultralytics YOLOv8](https://docs.ultralytics.com/) |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| **Image Processing** | [OpenCV](https://opencv.org/) + [Pillow](https://pillow.readthedocs.io/) |
| **Frontend** | Vanilla HTML/CSS/JS with glassmorphism design |
| **HTTP Client** | [HTTPX](https://www.python-httpx.org/) (for launch API) |
| **Launch Data** | [The Space Devs — Launch Library 2 API](https://thespacedevs.com/) |
| **Training Platform** | Kaggle (GPU) |

---

## 📚 References

1. **Ultralytics YOLOv8 Documentation**  
   https://docs.ultralytics.com/

2. **DIOR Dataset (Google Drive)**  
   https://drive.google.com/open?id=1UdlgHk49iu6WpcJ5467iT-UqNPpx__CC

3. **DIOR Dataset Paper**  
   Li, K., Wan, G., Cheng, G., Meng, L., & Han, J. (2020). *Object detection in optical remote sensing images: A survey and a new benchmark.* ISPRS Journal of Photogrammetry and Remote Sensing, 159, 296–307.  
   https://www.sciencedirect.com/science/article/abs/pii/S0924271619302825

4. **The Space Devs — Launch Library 2 API**  
   https://thespacedevs.com/llapi

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">
  <strong>Built with 🛰️ by <a href="https://github.com/astrosoham01">astrosoham01</a></strong>
</p>