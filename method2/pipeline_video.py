import os
import cv2
import shutil
import subprocess
import numpy as np
import open3d as o3d

# ===================== CONFIG =====================
COLMAP_EXE = r"C:\Users\jarsr\Downloads\colmap-x64-windows-nocuda\bin\colmap.exe"
QT_PLUGIN_PATH = r"C:\Users\jarsr\Downloads\colmap-x64-windows-nocuda\plugins"

VIDEO_PATH = r"D:\jeswin\git\image_convertion\method2\video\input.mp4"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
FRAMES_DIR = os.path.join(BASE_DIR, "frames_raw")
IMAGES_DIR = os.path.join(BASE_DIR, "images_clean")
COLMAP_DIR = os.path.join(BASE_DIR, "colmap")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

TARGET_FINAL_FRAMES = 120
TARGET_WIDTH = 1200

VOXEL_SIZE = 0.004
POISSON_DEPTH = 9
# ==================================================


def run(cmd):
    env = os.environ.copy()
    env["QT_PLUGIN_PATH"] = QT_PLUGIN_PATH
    print("▶", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def blur_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# ================= CLEAN =================
for d in [FRAMES_DIR, IMAGES_DIR, COLMAP_DIR, OUTPUT_DIR]:
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)

# ================= VIDEO → FRAMES =================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open video")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"🎬 Total frames: {total_frames}")

indices = np.linspace(0, total_frames - 1, TARGET_FINAL_FRAMES * 2).astype(int)

saved = 0
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id in indices:
        h, w = frame.shape[:2]
        scale = TARGET_WIDTH / w
        frame = cv2.resize(frame, (TARGET_WIDTH, int(h * scale)))
        cv2.imwrite(os.path.join(FRAMES_DIR, f"{saved:05d}.png"), frame)
        saved += 1

    frame_id += 1

cap.release()

if saved < TARGET_FINAL_FRAMES:
    raise RuntimeError("❌ Not enough frames")

print(f"✅ Candidate frames: {saved}")

# ================= SHARPNESS FILTER =================
scores = []
for f in os.listdir(FRAMES_DIR):
    img = cv2.imread(os.path.join(FRAMES_DIR, f))
    if img is None:
        continue
    scores.append((blur_score(img), f))

scores.sort(reverse=True)
kept = scores[:TARGET_FINAL_FRAMES]

for _, f in kept:
    shutil.copy(
        os.path.join(FRAMES_DIR, f),
        os.path.join(IMAGES_DIR, f)
    )

print(f"✅ Final images locked: {len(kept)}")

# ================= COLMAP =================
db = os.path.join(COLMAP_DIR, "database.db")
sparse = os.path.join(COLMAP_DIR, "sparse")

os.makedirs(sparse)

run([
    COLMAP_EXE, "feature_extractor",
    "--database_path", db,
    "--image_path", IMAGES_DIR,
    "--ImageReader.single_camera", "1"
])

run([COLMAP_EXE, "exhaustive_matcher", "--database_path", db])

run([
    COLMAP_EXE, "mapper",
    "--database_path", db,
    "--image_path", IMAGES_DIR,
    "--output_path", sparse
])

model0 = os.path.join(sparse, "0")
if not os.path.exists(model0):
    raise RuntimeError("❌ Sparse reconstruction failed")

# ================= 🔥 CRITICAL FIX =================
PLY_PATH = os.path.join(OUTPUT_DIR, "points3D.ply")

run([
    COLMAP_EXE, "model_converter",
    "--input_path", model0,
    "--output_path", PLY_PATH,
    "--output_type", "PLY"
])

# ================= OPEN3D =================
pcd = o3d.io.read_point_cloud(PLY_PATH)
if len(pcd.points) == 0:
    raise RuntimeError("❌ Empty point cloud")

pcd = pcd.voxel_down_sample(VOXEL_SIZE)
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=VOXEL_SIZE * 3, max_nn=30
    )
)

mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=POISSON_DEPTH
)

mesh.remove_degenerate_triangles()
mesh.remove_non_manifold_edges()
mesh.remove_duplicated_triangles()
mesh.compute_vertex_normals()

stl_path = os.path.join(OUTPUT_DIR, "final_sparse.stl")
o3d.io.write_triangle_mesh(stl_path, mesh)

print("🎉 SUCCESS")
print("📦 STL saved:", stl_path)
