import os
import cv2
import shutil
import subprocess
import numpy as np
import open3d as o3d
import torch
import gc

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# =========================================================
# PATHS
# =========================================================

BASE_DIR = r"D:\jeswin\git\image_convertion\method2"

RAW_IMAGES   = os.path.join(BASE_DIR, "filter")
CLEAN_IMAGES = os.path.join(BASE_DIR, "images_clean")

COLMAP_ROOT = r"D:\jeswin\git\image_convertion\method2\colmap-x64-windows-cuda"
COLMAP_EXE  = os.path.join(COLMAP_ROOT, "bin", "colmap.exe")

COLMAP_DIR = os.path.join(BASE_DIR, "colmap")
SPARSE_DIR = os.path.join(COLMAP_DIR, "sparse")
DENSE_DIR  = os.path.join(COLMAP_DIR, "dense")

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
SPARSE_PLY = os.path.join(OUTPUT_DIR, "sparse.ply")
DENSE_PLY  = os.path.join(OUTPUT_DIR, "dense.ply")
FINAL_STL  = os.path.join(OUTPUT_DIR, "final_mesh.stl")

# =========================================================
# SAM CONFIG (4 GB SAFE)
# =========================================================

SAM_TYPE = "vit_b"
SAM_CHECKPOINT = r"D:\jeswin\git\image_convertion\method2\sam_vit_b_01ec64.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SAM_SIDE = 1024

# =========================================================
# UTILITIES
# =========================================================

def run_colmap(args):
    cmd = [COLMAP_EXE] + args
    print("\n▶", " ".join(cmd))
    subprocess.run(cmd, check=True)

def resize_for_sam(img):
    h, w = img.shape[:2]
    scale = MAX_SAM_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

# =========================================================
# STEP 0 — LOAD SAM
# =========================================================

print("🧠 Loading SAM")

torch.cuda.empty_cache()
gc.collect()

sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)
sam.eval()

mask_generator = SamAutomaticMaskGenerator(
    sam,
    points_per_side=16,
    pred_iou_thresh=0.88,
    stability_score_thresh=0.92,
    crop_n_layers=0,
    min_mask_region_area=4000,
)

# =========================================================
# STEP 1 — FOREGROUND MASKING (SfM SAFE)
# =========================================================

print("🎭 STEP 1 — Masking")

shutil.rmtree(CLEAN_IMAGES, ignore_errors=True)
os.makedirs(CLEAN_IMAGES, exist_ok=True)

for fname in sorted(os.listdir(RAW_IMAGES)):
    img = cv2.imread(os.path.join(RAW_IMAGES, fname))
    if img is None:
        continue

    img_small = resize_for_sam(img)
    rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        masks = mask_generator.generate(rgb)

    if not masks:
        cv2.imwrite(os.path.join(CLEAN_IMAGES, fname), img_small)
        continue

    best = max(masks, key=lambda m: m["area"])
    mask = best["segmentation"]

    # 🔑 DO NOT KILL FEATURES — BLUR BACKGROUND
    blur = cv2.GaussianBlur(img_small, (31, 31), 0)
    masked = img_small.copy()
    masked[~mask] = blur[~mask]

    cv2.imwrite(os.path.join(CLEAN_IMAGES, fname), masked)

    torch.cuda.empty_cache()
    gc.collect()

print("✅ Masking done")

# =========================================================
# STEP 2 — SPARSE RECONSTRUCTION
# =========================================================

print("📐 STEP 2 — Sparse reconstruction")

shutil.rmtree(COLMAP_DIR, ignore_errors=True)
os.makedirs(SPARSE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

db_path = os.path.join(COLMAP_DIR, "database.db")

run_colmap([
    "feature_extractor",
    "--database_path", db_path,
    "--image_path", CLEAN_IMAGES,
    "--ImageReader.single_camera", "1",
    "--SiftExtraction.max_num_features", "8000"
])

run_colmap([
    "exhaustive_matcher",
    "--database_path", db_path
])

run_colmap([
    "mapper",
    "--database_path", db_path,
    "--image_path", CLEAN_IMAGES,
    "--output_path", SPARSE_DIR
])

models = sorted(os.listdir(SPARSE_DIR))
if not models:
    raise RuntimeError("❌ Sparse model failed")

SPARSE_MODEL = os.path.join(SPARSE_DIR, models[0])

run_colmap([
    "model_converter",
    "--input_path", SPARSE_MODEL,
    "--output_path", SPARSE_PLY,
    "--output_type", "PLY"
])

# =========================================================
# STEP 3 — DENSE RECONSTRUCTION
# =========================================================

print("🔥 STEP 3 — Dense reconstruction")

shutil.rmtree(DENSE_DIR, ignore_errors=True)

run_colmap([
    "image_undistorter",
    "--image_path", CLEAN_IMAGES,
    "--input_path", SPARSE_MODEL,
    "--output_path", DENSE_DIR,
    "--output_type", "COLMAP"
])

run_colmap([
    "patch_match_stereo",
    "--workspace_path", DENSE_DIR,
    "--workspace_format", "COLMAP",
    "--PatchMatchStereo.gpu_index", "0",
    "--PatchMatchStereo.max_image_size", "1600",
    "--PatchMatchStereo.num_iterations", "5"
])

run_colmap([
    "stereo_fusion",
    "--workspace_path", DENSE_DIR,
    "--workspace_format", "COLMAP",
    "--input_type", "geometric",
    "--output_path", DENSE_PLY
])

# =========================================================
# STEP 4 — CLEAN POINT CLOUD (CRITICAL FIX)
# =========================================================

print("🧹 STEP 4 — Cleaning cloud")

pcd = o3d.io.read_point_cloud(DENSE_PLY)
print("Loaded points:", len(pcd.points))

# Remove table / ground
plane_model, inliers = pcd.segment_plane(
    distance_threshold=0.003,
    ransac_n=3,
    num_iterations=1000
)
pcd = pcd.select_by_index(inliers, invert=True)

# Remove noise
pcd, _ = pcd.remove_statistical_outlier(
    nb_neighbors=25,
    std_ratio=1.5
)

pcd = pcd.voxel_down_sample(0.004)

pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.03,
        max_nn=50
    )
)

# 🔑 THIS WAS MISSING BEFORE
pcd.orient_normals_consistent_tangent_plane(50)

print("Clean points:", len(pcd.points))

# =========================================================
# STEP 5 — POISSON MESHING (STRONG)
# =========================================================

print("🧱 STEP 5 — Meshing")

mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd,
    depth=9,
    linear_fit=True
)

densities = np.asarray(densities)
mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.05))

mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())

mesh = mesh.simplify_quadric_decimation(120_000)

mesh.remove_degenerate_triangles()
mesh.remove_duplicated_triangles()
mesh.remove_non_manifold_edges()
mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()

o3d.io.write_triangle_mesh(FINAL_STL, mesh)

print("🎉 FINAL MESH CREATED:", FINAL_STL)
