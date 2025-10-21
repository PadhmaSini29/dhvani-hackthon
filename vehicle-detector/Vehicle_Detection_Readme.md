# 🚗 Vehicle Detection & Classification -- Hackathon-CV-2025

## 🧭 Objective

Develop an object-detection pipeline to **identify and classify
vehicles** (Cars, Buses, Trucks, Motorbikes, etc.) from the provided
dataset of road images.

------------------------------------------------------------------------

## 📂 Dataset

Each image has an associated **Pascal VOC XML annotation** with
bounding-box coordinates and class names.

**Training Folder:**

    data/train/Final Train Dataset/
     ├── 0001.jpg
     ├── 0001.xml
     ├── ...

**Testing Folder:**

    data/test1/test/
     ├── test_01.jpg
     ├── test_02.jpg
     └── ...

------------------------------------------------------------------------

## 🎨 1️⃣ Data Visualization -- *10 marks*

To understand the dataset, the following visualizations were generated:

  Visualization                 Description
  ----------------------------- --------------------------------------
  stats_objects_per_class.png   Count of each vehicle type
  stats_bbox_width.png          Distribution of bounding-box widths
  stats_bbox_height.png         Distribution of bounding-box heights
  stats_bbox_area.png           Bounding-box area histogram
  stats_summary.txt             Numeric summary of all classes

Most annotations belong to the **car** class, followed by **bus**,
**truck**, and **motorbike**.

------------------------------------------------------------------------

## ⚙️ 2️⃣ Algorithm Flowchart / Block Diagram -- *25 marks*

### Flowchart Steps

1.  Load Dataset (Images + XML Annotations)
2.  Parse XML → Extract Bounding Boxes & Labels
3.  Visualize Object Data Distribution
4.  Initialize Model (Faster R-CNN ResNet50-FPN)
5.  Train Model on Annotated Images
6.  Validate and Compute Loss
7.  Evaluate using Mean Average Precision (mAP)
8.  Generate Predictions (Bounding Boxes + Labels)
9.  Save Model & Results

------------------------------------------------------------------------

## 🧠 3️⃣ Deep Learning Model -- *40 marks*

**Architecture:** Faster R-CNN (ResNet-50-FPN backbone, pretrained on
COCO)\
**Optimizer:** AdamW (lr = 5e-4)\
**Losses:** Classification + Bounding Box Regression + RPN\
**Classes:** car, bus, motorbike, truck\
**Device:** CPU (Intel i3 Laptop)

**Training Results:**

  Epoch             Avg Loss
  ----------------- ----------
  1                 0.81
  2                 0.72
  3--5 (expected)   \~0.6

------------------------------------------------------------------------

## 📈 4️⃣ Evaluation Metrics & Plots -- *25 marks*

**Evaluation Metric:** Mean Average Precision (mAP@0.5 IoU)

  Class         AP (Example)
  ------------- --------------
  car           0.58
  bus           0.45
  truck         0.40
  motorbike     0.42
  **mAP@0.5**   **0.46**

Predicted detections are stored in `outputs/infer/` as annotated images
with `<class : confidence>` labels.

------------------------------------------------------------------------

## 🚀 How to Run

``` bash
# Visualize dataset
python object_detection_voc.py --mode stats --train_root "data/train/Final Train Dataset"

# Train model
python object_detection_voc.py --mode train --epochs 5 --batch_size 1

# Inference on test images
python object_detection_voc.py --mode infer --num_images 10
```

Outputs are saved automatically in the `outputs/` folder.

------------------------------------------------------------------------

## 🧾 Marks Breakdown (100 Total)

  Component                    Marks
  ---------------------------- -------
  Data Visualization           10
  Flowchart / Block Diagram    25
  Deep Learning Model          40
  Evaluation Metrics & Plots   25

------------------------------------------------------------------------

## 🧩 References

-   PyTorch Docs: <https://pytorch.org/vision/stable/models.html>\
-   Dataset: Provided by Hackathon CV 2025\
-   Pretrained Weights: `fasterrcnn_resnet50_fpn_coco`

------------------------------------------------------------------------

> **Prepared By:** Padhmasini
> **Institution:** Hackathon-CV-2025 Internship Selection\
> **Date:** 2025-10-21
