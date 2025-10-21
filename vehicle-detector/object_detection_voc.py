import argparse
import os
import random
import time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import cv2
from PIL import Image
from lxml import etree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision
from torchvision.models.detection.faster_rcnn import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from tqdm import tqdm

# ---------------------------
# CONFIG
# ---------------------------
DEFAULT_CLASSES = ["car", "bus", "motorbike", "truck"]
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------
# XML PARSING (robust version)
# ---------------------------
def find_all_xml(root_dir: str) -> List[str]:
    return [str(p) for p in Path(root_dir).rglob("*.xml")]


def xml_to_annotation(xml_path: str):
    """Reads Pascal VOC XML and finds image file reliably, ignoring <filename> mismatches."""
    try:
        tree = etree.parse(xml_path)
    except Exception as e:
        raise ValueError(f"Invalid XML: {xml_path} ({e})")

    root = tree.getroot()

    # image file = same name as xml (01.xml -> 01.jpg)
    base = Path(xml_path).stem
    img_dir = Path(xml_path).parent
    img_path = None
    for ext in IMG_EXTS:
        candidate = img_dir / f"{base}{ext}"
        if candidate.exists():
            img_path = str(candidate)
            break
    if img_path is None:
        raise FileNotFoundError(f"Image for {xml_path} not found.")

    # parse image size
    width = root.findtext("size/width")
    height = root.findtext("size/height")
    if width is not None and height is not None:
        width, height = int(width), int(height)
    else:
        # infer from actual image
        img = cv2.imread(img_path)
        if img is not None:
            height, width = img.shape[:2]
        else:
            width = height = 0

    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(name)

    return {"image_path": img_path, "boxes": np.array(boxes, dtype=np.float32), "labels": labels}


# ---------------------------
# DATASET
# ---------------------------
class VOCDataset(Dataset):
    def __init__(self, xml_list: List[str], class_names: List[str], training=True):
        self.items = xml_list
        self.class_names = class_names
        self.name_to_id = {c: i + 1 for i, c in enumerate(class_names)}
        self.training = training

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ann = xml_to_annotation(self.items[idx])
        img = Image.open(ann["image_path"]).convert("RGB")
        boxes = ann["boxes"]
        labels_raw = ann["labels"]

        # filter by known classes
        keep, labels = [], []
        for i, n in enumerate(labels_raw):
            if n in self.class_names:
                keep.append(i)
                labels.append(self.name_to_id[n])
        if len(keep) > 0:
            boxes = boxes[keep]
            labels = np.array(labels, dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        img_t = F.to_tensor(img)
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        if boxes.shape[0] > 0:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            target["area"] = torch.as_tensor(area, dtype=torch.float32)
            target["iscrowd"] = torch.zeros((boxes.shape[0],), dtype=torch.int64)
        else:
            target["area"] = torch.as_tensor([], dtype=torch.float32)
            target["iscrowd"] = torch.as_tensor([], dtype=torch.int64)
        target["path"] = ann["image_path"]
        return img_t, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ---------------------------
# STATS VISUALIZATION
# ---------------------------
def compute_stats(xml_list, class_names, out_dir="outputs"):
    counts = {c: 0 for c in class_names}
    widths, heights, areas = [], [], []
    os.makedirs(out_dir, exist_ok=True)

    for xml in tqdm(xml_list, desc="Reading annotations"):
        try:
            ann = xml_to_annotation(xml)
        except Exception as e:
            print(f"[WARN] Skipping {xml}: {e}")
            continue

        boxes = ann["boxes"]
        labels = ann["labels"]

        for name in labels:
            if name in class_names:
                counts[name] += 1
        for i, name in enumerate(labels):
            if name in class_names:
                x1, y1, x2, y2 = boxes[i]
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                widths.append(w)
                heights.append(h)
                areas.append(w * h)

    # plots
    def plot_hist(data, title, xlabel, out_path, bins=50):
        plt.figure()
        plt.hist(data, bins=bins)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

    def bar_plot(names, counts, title, out_path):
        plt.figure()
        idx = np.arange(len(names))
        plt.bar(idx, [counts[c] for c in names])
        plt.xticks(idx, names, rotation=20)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

    bar_plot(list(counts.keys()), counts, "Objects per Class", f"{out_dir}/stats_objects_per_class.png")
    plot_hist(widths, "BBox Width", "pixels", f"{out_dir}/stats_bbox_width.png")
    plot_hist(heights, "BBox Height", "pixels", f"{out_dir}/stats_bbox_height.png")
    plot_hist(areas, "BBox Area", "pixels^2", f"{out_dir}/stats_bbox_area.png")

    with open(f"{out_dir}/stats_summary.txt", "w") as f:
        total = sum(counts.values())
        f.write(f"Total valid XMLs: {len(xml_list)}\n")
        f.write(f"Total objects: {total}\n")
        for c in class_names:
            f.write(f"{c}: {counts[c]}\n")

    print(f"[OK] Stats saved to {out_dir}")


# ---------------------------
# MODEL SETUP
# ---------------------------
def make_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    return model


# ---------------------------
# MAIN MODES
# ---------------------------
    
def train_model(train_root, test_root, classes, epochs=10, batch_size=2, lr=5e-4, workers=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_xml = find_all_xml(train_root)
    train_xml = train_xml[:1000]  # train only on first 1000 images for faster training

    if len(train_xml) == 0:
        print(f"[ERROR] No XML files found under {train_root}")
        return

    dataset = VOCDataset(train_xml, classes, training=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=workers)

    model = make_model(num_classes=len(classes) + 1).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)

    model.train()
    losses_epoch = []

    for epoch in range(epochs):
        total_loss = 0.0
        for images, targets in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        losses_epoch.append(avg_loss)
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}")

    os.makedirs("outputs/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "outputs/checkpoints/final_model.pt")
    plt.figure()
    plt.plot(losses_epoch)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig("outputs/train_curves.png")
    print("[OK] Training complete. Model saved to outputs/checkpoints/final_model.pt")


def infer_model(test_root, checkpoint, classes, num_images=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(num_classes=len(classes) + 1)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()
    
    # find image files instead of XMLs
    img_files = []
    for ext in IMG_EXTS:
        img_files += [str(p) for p in Path(test_root).rglob(f"*{ext}")]
    img_files = img_files[:num_images]
    if len(img_files) == 0:
        print(f"[WARN] No images found in {test_root}")
        return
    
    out_dir = Path("outputs/infer")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        for img_path in tqdm(img_files, desc="Infer"):
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_t = F.to_tensor(Image.fromarray(img_rgb)).to(device).unsqueeze(0)
            pred = model(img_t)[0]
            boxes = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy()
            keep = scores >= 0.1
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cls_name = classes[labels[i]-1] if 0 < labels[i]-1 < len(classes) else "obj"
                cv2.putText(img, f"{cls_name}:{scores[i]:.2f}", (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imwrite(str(out_dir / f"{Path(img_path).stem}_pred.jpg"), img)
    print(f"[OK] Saved predictions to {out_dir}")



# ---------------------------
# MAIN ENTRY
# ---------------------------
def main():
    set_seed(42)
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["stats", "train", "infer"])
    p.add_argument("--train_root", type=str, default="data/train/Final Train Dataset")
    p.add_argument("--test_root", type=str, default="data/test1/test")
    p.add_argument("--classes", type=str, nargs="*", default=DEFAULT_CLASSES)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--checkpoint", type=str, default="outputs/checkpoints/final_model.pt")
    p.add_argument("--num_images", type=int, default=10)
    args = p.parse_args()

    if args.mode == "stats":
        xmls = find_all_xml(args.train_root)
        if len(xmls) == 0:
            print(f"[ERROR] No XML files found in {args.train_root}")
            return
        compute_stats(xmls, args.classes)
    elif args.mode == "train":
        train_model(args.train_root, args.test_root, args.classes,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    elif args.mode == "infer":
        infer_model(args.test_root, args.checkpoint, args.classes, args.num_images)


if __name__ == "__main__":
    main()
