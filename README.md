# HACKATHON-CV-2025

This repository contains three Computer Vision mini-projects developed for the **Hackathon-2025** challenge.

---

## 🐝 1. Bee Trajectory Project
Simulates a **Lorenz dynamical system** representing a bee’s 3D flight path.

- **Code:** `bee_trajectory_project/bee_trajectory.py`
- **Output:** 3D trajectory plot (chaotic attractor)
- **Concepts:** Differential equations, 3D plotting (Matplotlib)
- **Flowchart:** Initialize → Integrate → Plot → Save

📄 Details: [README_Bee_Trajectory.md](bee_trajectory_project/README_Bee_Trajectory.md)

---

## 🧲 2. Defect Inspection
Detects and classifies **surface defects** (Flashes & Cuts) in industrial parts using classical image processing.

- **Code:** `defect-inspection/src/`
- **Output:** Marked defect images in `outputs/`
- **Concepts:** Thresholding, Contour detection, Circle fitting
- **Flowchart:** Load → Preprocess → Detect Contour → Classify Defect → Save

📄 Details: [defect-inspection/README.md](defect-inspection/README.md)

---

## 🚗 3. Vehicle Detector
Detects and classifies vehicles (Car, Bus, Bike, Truck) from images using **YOLOv8** trained on the provided dataset.

- **Code:** `vehicle-detector/object_detection_voc.py`
- **Output:** Predictions in `outputs/`
- **Concepts:** Object Detection, Data Visualization, YOLO training
- **Flowchart:** Parse XML → Prepare Data → Train YOLO → Evaluate → Infer

📄 Details: [Vehicle_Detection_Readme.md](vehicle-detector/Vehicle_Detection_Readme.md)

---

## 🛠️ Setup Instructions

1. Clone this repo:
   ```bash
   git clone https://github.com/PadhmaSini29/dhvani-hackthon.git
   cd dhvani-hackthon
