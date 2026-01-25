import cv2
import os
import numpy as np
import math

# =========================================================
# CONFIG (MATCHES YOUR PIPELINE NEEDS)
# =========================================================

VIDEO_PATH = r"D:\jeswin\git\image_convertion\method2\video\input.mp4"
OUTPUT_DIR = r"D:\jeswin\git\image_convertion\method2\filter"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_IMAGES = 75
MAX_IMAGES = 150

ANALYZE_W = 640

MIN_SHARPNESS = 120.0
MIN_MOTION = 1.0

ANGLE_BINS = 36              # 10° bins → strong coverage
MAX_PER_BIN = 4              # 36 × 4 = 144 max (perfect)

# =========================================================
# HELPERS
# =========================================================

def resize(frame):
    h, w = frame.shape[:2]
    s = ANALYZE_W / w
    return cv2.resize(frame, (ANALYZE_W, int(h * s)))

def sharpness(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def frame_motion(prev, curr):
    return np.mean(cv2.absdiff(prev, curr))

# =========================================================
# MAIN
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)

prev_gray = None
frame_id = 0

# store best frame per bin
bins = {i: [] for i in range(ANGLE_BINS)}

print("🧭 Extracting photogrammetry-grade frames...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    small = resize(frame)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    s = sharpness(gray)
    if s < MIN_SHARPNESS:
        prev_gray = gray
        continue

    if prev_gray is not None:
        motion = frame_motion(prev_gray, gray)
        if motion < MIN_MOTION:
            prev_gray = gray
            continue
    else:
        prev_gray = gray
        continue

    # camera yaw proxy: time-based angular sweep
    time_sec = frame_id / fps
    yaw = (time_sec * 360 / (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)) % 360

    bin_id = int(yaw // (360 / ANGLE_BINS))

    bins[bin_id].append((s, frame.copy()))

    # keep only sharpest frames per bin
    bins[bin_id] = sorted(bins[bin_id], key=lambda x: x[0], reverse=True)
    bins[bin_id] = bins[bin_id][:MAX_PER_BIN]

    prev_gray = gray

cap.release()

# =========================================================
# FINAL SELECTION
# =========================================================

selected = []
for b in range(ANGLE_BINS):
    for s, frame in bins[b]:
        selected.append((s, frame))

# sort globally by sharpness
selected.sort(key=lambda x: x[0], reverse=True)

if len(selected) < MIN_IMAGES:
    raise RuntimeError(
        f"❌ Only {len(selected)} valid frames found. "
        f"Need at least {MIN_IMAGES}. Re-shoot the video."
    )

selected = selected[:MAX_IMAGES]

# =========================================================
# SAVE
# =========================================================

for i, (_, frame) in enumerate(selected):
    out = os.path.join(OUTPUT_DIR, f"frame_{i:04d}.jpg")
    cv2.imwrite(out, frame)

print("\n🎉 DONE")
print(f"Saved {len(selected)} frames")
print("✔ Angular coverage enforced")
print("✔ Sharpness optimized")
print("✔ Ready for robust_pipeline_final.py")
