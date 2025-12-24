# VizGuard: Industrial Defect Detection System

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-91.4%25-green)

## 📌 Project Overview
VizGuard is an AI-powered system designed to detect defects on metal surfaces (like steel) in real-time. It uses Deep Learning to automatically identify 6 different types of manufacturing defects:
* **Crazing**
* **Inclusion**
* **Patches**
* **Pitted Surface**
* **Rolled-in Scale**
* **Scratches**

This project simulates a real-world "Automated Optical Inspection" (AOI) system used in factories.

## 🚀 Key Features
* **High Accuracy:** Achieved **91.4% confidence** in detecting defects.
* **Real-Time Speed:** Runs at **~18 Frames Per Second (FPS)** on a standard laptop.
* **Visual Feedback:** Draws bounding boxes and labels on defects instantly.

## 🛠️ How to Run This Project

### 1. Install Requirements
Open your terminal in the project folder and run:
```bash
pip install -r requirements.txt
```

### 2. Run the Detection Demo
To see the AI work on the test images:
```bash
python src/detect.py
```
### 3. Retrain Model
If you want to retrain the model from scratch, do this:
```bash
python src/train.py
```
## 📂 Project Structure
```text
VizGuard/
│
├── data/                  # Folder for input images
│   ├── train/             # Training images
│   └── test/              # Test images for detection
│
├── models/                # Saved models (.h5 files)
│   └── defect_model.h5
│
├── src/                   # Source code
│   ├── detect.py          # Script to detect defects
│   └── train.py           # Script to train the model
│
├── requirements.txt       # List of libraries to install
└── README.md              # Project documentation