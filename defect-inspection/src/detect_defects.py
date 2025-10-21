"""
detect_defects.py
-----------------
Final stable version for Hackathon-2025

✔ Detects both Flashes and Cuts
✔ Works for different diameters and translations
✔ Tuned for balanced sensitivity
✔ Generates annotated image + text report
"""

import cv2
import numpy as np
import math
import argparse
from pathlib import Path


# -------------------------------
# Step 1. Utility functions
# -------------------------------

def ring_mask_from_gray(gray):
    """Convert grayscale image to binary ring mask (white ring, black background)."""
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ring_mask = cv2.bitwise_not(bin_img)
    ring_mask = cv2.morphologyEx(ring_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return ring_mask


def center_of_mass(mask):
    """Find center of ring (handles translation)."""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        h, w = mask.shape[:2]
        return (w / 2.0, h / 2.0)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


def smooth_1d(x, k=91):
    """Smooth array using circular moving average."""
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x_pad = np.pad(x, (pad, pad), mode="wrap")
    kernel = np.ones(k, np.float32) / k
    return np.convolve(x_pad, kernel, mode="same")[pad:-pad]


# -------------------------------
# Step 2. Core Algorithm
# -------------------------------

def sample_inner_radius(mask, center, n_angles=720):
    """Measure inner radius at each angle from 0–360°."""
    h, w = mask.shape[:2]
    cx, cy = center
    r_max = int(min(cx, cy, w - cx, h - cy))
    thetas = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    radii = np.zeros(n_angles, np.float32)

    for i, th in enumerate(thetas):
        cos_t, sin_t = math.cos(th), math.sin(th)
        r, hit = 0, False
        while r < r_max - 1:
            x = int(round(cx + r * cos_t))
            y = int(round(cy + r * sin_t))
            if x < 0 or x >= w or y < 0 or y >= h:
                break
            if mask[y, x] > 0:
                hit = True
                break
            r += 1
        radii[i] = r if hit else np.nan
    return thetas, radii


def detect_defects(thetas, radii, sensitivity=3.2, min_sep_deg=15):

    """Detect flashes (negative deviation) and cuts (positive deviation)."""
    baseline = smooth_1d(radii, k=91)
    dev = radii - baseline

    # Robust deviation (MAD)
    med = np.nanmedian(dev)
    mad = np.nanmedian(np.abs(dev - med)) + 1e-6
    sigma = 1.4826 * mad
    if sigma < 0.5:
        sigma = 0.5  # fallback for nearly perfect rings

    pos_thr = sensitivity * sigma
    neg_thr = -sensitivity * sigma

    ang_deg = np.degrees(thetas)
    raw_defects = []
    for i, d in enumerate(dev):
        if np.isnan(d):
            continue
        if d > pos_thr or d < neg_thr:
            kind = "cut" if d > 0 else "flash"
            raw_defects.append((ang_deg[i], radii[i], d, kind))

    # Merge nearby detections
    defects = []
    for a, r, d, kind in sorted(raw_defects, key=lambda t: abs(t[2]), reverse=True):
        if all(min(abs(a - a2), 360 - abs(a - a2)) >= min_sep_deg for a2, *_ in defects):
            defects.append((a, r, d, kind))
    return defects, baseline, dev


# -------------------------------
# Step 3. Visualization & Report
# -------------------------------

def annotate_image(img, center, defects):
    """Draw center and color-coded defects."""
    vis = img.copy()
    cx, cy = int(round(center[0])), int(round(center[1]))
    cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

    for a, r, d, kind in defects:
        th = np.radians(a)
        x = int(round(center[0] + r * np.cos(th)))
        y = int(round(center[1] + r * np.sin(th)))
        color = (0, 255, 0) if kind == "cut" else (0, 0, 255)
        cv2.circle(vis, (x, y), 6, color, 2)
        cv2.putText(vis, f"{kind}@{int(a)}°", (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis


def save_report(report_path, center, defects):
    """Write defect info to text file."""
    with open(report_path, "w") as f:
        f.write(f"File: {report_path.stem}\n")
        f.write(f"Center: ({center[0]:.2f}, {center[1]:.2f})\n")
        f.write(f"Defect count: {len(defects)}\n\n")
        for i, (a, r, d, kind) in enumerate(defects, 1):
            th = np.radians(a)
            x = center[0] + r * np.cos(th)
            y = center[1] + r * np.sin(th)
            f.write(f"{i}. {kind:6s} | angle={a:6.1f}°, dev={d:+.2f}px, xy=({x:.1f},{y:.1f})\n")


# -------------------------------
# Step 4. Processing Logic
# -------------------------------

def process_image(image_path, outdir, sensitivity=3.2):
    """Run defect detection on one image."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[Error] Cannot read image: {image_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = ring_mask_from_gray(gray)
    center = center_of_mass(mask)
    thetas, radii = sample_inner_radius(mask, center, n_angles=720)
    defects, baseline, dev = detect_defects(thetas, radii, sensitivity=sensitivity, min_sep_deg=15)

    annotated = annotate_image(img, center, defects)
    outdir.mkdir(parents=True, exist_ok=True)

    stem = Path(image_path).stem
    annotated_path = outdir / f"{stem}_annotated.png"
    report_path = outdir / f"{stem}_report.txt"

    cv2.imwrite(str(annotated_path), annotated)
    save_report(report_path, center, defects)

    print(f"[OK] {image_path.name}: {len(defects)} defect(s) → {report_path.name}")


# -------------------------------
# Step 5. CLI Entry Point
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Defect detection for circular parts (flashes & cuts)")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--folder", type=str, help="Path to folder of images")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--sensitivity", type=float, default=3.2, help="Lower = more sensitive")
    args = parser.parse_args()

    outdir = Path(args.outdir)

    if args.image:
        process_image(Path(args.image), outdir, args.sensitivity)
    elif args.folder:
        for p in sorted(Path(args.folder).glob("*.*")):
            if p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                try:
                    process_image(p, outdir, args.sensitivity)
                except Exception as e:
                    print(f"[Skip] {p.name}: {e}")
    else:
        print("Usage: python detect_defects.py --image <path> OR --folder <path>")


if __name__ == "__main__":
    main()
