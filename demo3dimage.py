import cv2
import numpy as np
import os
import glob

# ==========================================================
# CONFIGURATION
# ==========================================================
IMAGES_DIR = r"D:/jeswin/image_3D/my_images"
OUTPUT_DIR = r"D:/jeswin/output"

MAX_IMAGES = 120
MIN_MATCHES = 40
LOWE_RATIO = 0.75

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# LOAD IMAGES
# ==========================================================
image_paths = sorted([
    p for p in glob.glob(os.path.join(IMAGES_DIR, "*"))
    if p.lower().endswith((".jpg", ".png", ".jpeg"))
])[:MAX_IMAGES]

if len(image_paths) < 2:
    raise RuntimeError("❌ Need at least 2 images")

images_color = []
images_gray = []

for path in image_paths:
    img = cv2.imread(path)
    if img is None:
        continue
    images_color.append(img)
    images_gray.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

print(f"✅ Loaded {len(images_gray)} images")

# ==========================================================
# CAMERA INTRINSICS (AUTO)
# ==========================================================
h, w = images_gray[0].shape
f = max(h, w)

K = np.array([
    [f, 0, w / 2],
    [0, f, h / 2],
    [0, 0, 1]
], dtype=np.float64)

# ==========================================================
# FEATURE DETECTION (SIFT)
# ==========================================================
sift = cv2.SIFT_create(5000)
keypoints = []
descriptors = []

for img in images_gray:
    kp, des = sift.detectAndCompute(img, None)
    keypoints.append(kp)
    descriptors.append(des)

# ==========================================================
# MATCHING + TRIANGULATION
# ==========================================================
matcher = cv2.BFMatcher(cv2.NORM_L2)

points_3d = []
colors_3d = []

for i in range(len(images_gray) - 1):
    j = i + 1

    if descriptors[i] is None or descriptors[j] is None:
        continue

    matches = matcher.knnMatch(descriptors[i], descriptors[j], k=2)

    good = []
    for m, n in matches:
        if m.distance < LOWE_RATIO * n.distance:
            good.append(m)

    if len(good) < MIN_MATCHES:
        continue

    pts1 = np.array(
        [keypoints[i][m.queryIdx].pt for m in good],
        dtype=np.float64
    )
    pts2 = np.array(
        [keypoints[j][m.trainIdx].pt for m in good],
        dtype=np.float64
    )

    # Essential matrix
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )

    if E is None:
        continue

    _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K)

    pts1 = pts1[pose_mask.ravel() == 1]
    pts2 = pts2[pose_mask.ravel() == 1]

    if len(pts1) < MIN_MATCHES:
        continue

    # Projection matrices (MUST be float64)
    P1 = (K @ np.hstack((np.eye(3), np.zeros((3, 1))))).astype(np.float64)
    P2 = (K @ np.hstack((R, t))).astype(np.float64)

    # Correct shape for triangulation: (2, N)
    pts1_h = pts1.T.astype(np.float64)
    pts2_h = pts2.T.astype(np.float64)

    pts4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
    pts3d = (pts4d[:3] / pts4d[3]).T

    # Keep points in front of camera
    valid = pts3d[:, 2] > 0
    pts3d = pts3d[valid]
    pts2d = pts1[valid]

    for p, uv in zip(pts3d, pts2d):
        x, y = int(uv[0]), int(uv[1])
        if 0 <= x < w and 0 <= y < h:
            bgr = images_color[i][y, x]
            points_3d.append(p)
            colors_3d.append([bgr[2], bgr[1], bgr[0]])

    print(f"✓ Pair {i}-{j}: added {len(pts3d)} points")

print(f"\n✅ Total reconstructed points: {len(points_3d)}")

# ==========================================================
# SAVE PLY FILE
# ==========================================================
ply_path = os.path.join(OUTPUT_DIR, "reconstruction.ply")

with open(ply_path, "w") as f:
    f.write("ply\n")
    f.write("format ascii 1.0\n")
    f.write(f"element vertex {len(points_3d)}\n")
    f.write("property float x\n")
    f.write("property float y\n")
    f.write("property float z\n")
    f.write("property uchar red\n")
    f.write("property uchar green\n")
    f.write("property uchar blue\n")
    f.write("end_header\n")

    for p, c in zip(points_3d, colors_3d):
        f.write(
            f"{p[0]} {p[1]} {p[2]} "
            f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
        )

print(f"\n💾 Saved point cloud to:")
print(f"   {ply_path}")
