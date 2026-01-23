import os
import cv2
import shutil
import numpy as np
from pathlib import Path
from glob import glob

# ================= CONFIG =================
INPUT_FOLDER = r"D:\jeswin\git\image_convertion\filtered_images"
OUTPUT_FOLDER = r"D:\jeswin\git\image_convertion\renamed_images"

VIEWS = ["front", "right", "back", "left"]
IMAGE_SIZE = 256
MAX_FEATURES = 1000
# ==========================================

def load_images():
    exts = ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG"]
    images = []
    for e in exts:
        images.extend(glob(os.path.join(INPUT_FOLDER, e)))
    images.sort()
    return images

def extract_descriptor(path, orb):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    kp, des = orb.detectAndCompute(img, None)

    if des is None:
        return None

    return np.mean(des.astype(np.float32), axis=0)

def compute_distance_matrix(descriptors):
    n = len(descriptors)
    dist = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(descriptors[i] - descriptors[j])
            dist[i, j] = dist[j, i] = d

    return dist

def order_images_by_similarity(descriptors):
    dist = compute_distance_matrix(descriptors)

    used = set()
    order = [0]
    used.add(0)

    for _ in range(1, len(descriptors)):
        last = order[-1]
        next_idx = min(
            [(dist[last][i], i) for i in range(len(descriptors)) if i not in used],
            key=lambda x: x[0]
        )[1]
        order.append(next_idx)
        used.add(next_idx)

    return order

def rename_images(images, order):
    Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)

    ordered = [images[i] for i in order]
    per_view = len(ordered) // 4

    idx = 0
    for view in VIEWS:
        for i in range(per_view):
            if idx >= len(ordered):
                break
            src = ordered[idx]
            ext = Path(src).suffix
            name = f"{view}_{i+1:03d}{ext}"
            shutil.copy2(src, os.path.join(OUTPUT_FOLDER, name))
            print(f"{Path(src).name} → {name}")
            idx += 1

    # leftovers
    for i in range(idx, len(ordered)):
        src = ordered[i]
        ext = Path(src).suffix
        name = f"extra_{i-idx+1:03d}{ext}"
        shutil.copy2(src, os.path.join(OUTPUT_FOLDER, name))

def main():
    print("=" * 60)
    print("ROBUST VIEW RENAMER (NO sklearn)")
    print("=" * 60)

    images = load_images()
    if not images:
        print("No images found.")
        return

    orb = cv2.ORB_create(MAX_FEATURES)
    descriptors = []

    print("[INFO] Extracting features...")
    for p in images:
        d = extract_descriptor(p, orb)
        if d is None:
            print(f"[WARN] No features: {Path(p).name}")
            d = np.zeros(32, dtype=np.float32)
        descriptors.append(d)

    print("[INFO] Ordering images by visual similarity...")
    order = order_images_by_similarity(descriptors)

    print("[INFO] Renaming...")
    rename_images(images, order)

    print("\n✅ DONE")
    print("Images saved to:", OUTPUT_FOLDER)

if __name__ == "__main__":
    main()
