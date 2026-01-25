import os
import cv2
import subprocess
import shutil
import numpy as np
import open3d as o3d

# =========================================================
# PATHS (CHANGE ONLY IF YOUR FOLDERS MOVE)
# =========================================================

BASE_DIR = r"D:\jeswin\git\image_convertion\method2"

COLMAP_ROOT = r"C:\Users\jarsr\Downloads\colmap-x64-windows-nocuda"
COLMAP_EXE  = os.path.join(COLMAP_ROOT, "bin", "colmap.exe")

RAW_IMAGES   = os.path.join(BASE_DIR, "frames_raw")
CLEAN_IMAGES = os.path.join(BASE_DIR, "images_clean")
COLMAP_DIR   = os.path.join(BASE_DIR, "colmap")
OUTPUT_DIR   = os.path.join(BASE_DIR, "output")

VOXEL_SIZE = 0.005
POISSON_DEPTH = 8

# =========================================================
# UTILITIES
# =========================================================

def run_colmap(args):
    env = os.environ.copy()
    env["QT_PLUGIN_PATH"] = os.path.join(COLMAP_ROOT, "plugins")
    env["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(
        COLMAP_ROOT, "plugins", "platforms"
    )
    env["QT_QPA_PLATFORM"] = "windows"

    cmd = [COLMAP_EXE] + args
    print("▶", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)

# =========================================================
# STEP 1: IMAGE FILTERING (ADAPTIVE, CPU SAFE)
# =========================================================

print("🔍 Filtering images...")

shutil.rmtree(CLEAN_IMAGES, ignore_errors=True)
os.makedirs(CLEAN_IMAGES, exist_ok=True)

scores = []
for f in os.listdir(RAW_IMAGES):
    img = cv2.imread(os.path.join(RAW_IMAGES, f))
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scores.append((f, cv2.Laplacian(gray, cv2.CV_64F).var()))

scores.sort(key=lambda x: x[1], reverse=True)
keep = scores[:max(15, int(0.8 * len(scores)))]

for f, _ in keep:
    shutil.copy(
        os.path.join(RAW_IMAGES, f),
        os.path.join(CLEAN_IMAGES, f)
    )

print(f"✅ Kept {len(keep)} images")

# =========================================================
# STEP 2: COLMAP SPARSE (CPU ONLY)
# =========================================================

db_path = os.path.join(COLMAP_DIR, "database.db")
sparse_path = os.path.join(COLMAP_DIR, "sparse")

shutil.rmtree(COLMAP_DIR, ignore_errors=True)
os.makedirs(sparse_path, exist_ok=True)

run_colmap([
    "feature_extractor",
    "--database_path", db_path,
    "--image_path", CLEAN_IMAGES
])

run_colmap([
    "exhaustive_matcher",
    "--database_path", db_path
])

run_colmap([
    "mapper",
    "--database_path", db_path,
    "--image_path", CLEAN_IMAGES,
    "--output_path", sparse_path
])

# =========================================================
# STEP 3: CONVERT SPARSE MODEL → PLY
# =========================================================

sparse_model = os.path.join(sparse_path, "0")
sparse_ply = os.path.join(OUTPUT_DIR, "sparse.ply")

os.makedirs(OUTPUT_DIR, exist_ok=True)

run_colmap([
    "model_converter",
    "--input_path", sparse_model,
    "--output_path", sparse_ply,
    "--output_type", "PLY"
])

# =========================================================
# STEP 4: MESH FROM SPARSE POINT CLOUD (CPU)
# =========================================================

print("🧱 Creating mesh from sparse cloud...")

pcd = o3d.io.read_point_cloud(sparse_ply)
pcd = pcd.voxel_down_sample(VOXEL_SIZE)
pcd, _ = pcd.remove_statistical_outlier(20, 2.0)

pcd.estimate_normals()
pcd.orient_normals_consistent_tangent_plane(50)

mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=POISSON_DEPTH
)

mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.remove_non_manifold_edges()
mesh.compute_vertex_normals()

out_path = os.path.join(OUTPUT_DIR, "final.stl")
o3d.io.write_triangle_mesh(out_path, mesh)

print("🎉 DONE")
print("📦 STL saved at:", out_path)
