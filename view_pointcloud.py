#!/usr/bin/env python
"""
Interactive 3D Point Cloud Viewer
Opens the reconstructed 3D point cloud with mesh generation
"""
import open3d as o3d
import numpy as np
import os
import time
from datetime import datetime

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("⚠️ tqdm not installed. Progress bars will be disabled.")

# Verbose logging
VERBOSE = True

def log_debug(message, prefix="🐛"):
    """Print debug message with timestamp if verbose mode is enabled."""
    if VERBOSE:
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{timestamp}] {prefix} {message}")

def log_section(title):
    """Print a prominent section header."""
    print("\n" + "=" * 70)
    print(f"📋 {title}")
    print("=" * 70)

def log_metric(name, value, unit=""):
    """Print a metric with formatting."""
    print(f"   • {name}: {value}{unit}")

# Path to the point cloud
PLY_PATH = r"C:/Users/Gaming/Pictures/Coding_Projects/image_convertion/output/reconstruction.ply"

# Start timer
start_time = time.time()

log_section("3D POINT CLOUD VIEWER")
log_debug("Starting viewer application")

if not os.path.exists(PLY_PATH):
    print(f"❌ Point cloud file not found: {PLY_PATH}")
    print(f"   Run demo3dimage.py first to generate the point cloud")
    exit(1)

log_metric("Input file", PLY_PATH)
file_size = os.path.getsize(PLY_PATH) / (1024 * 1024)  # MB
log_metric("File size", f"{file_size:.2f} MB")

print(f"\n📂 Loading point cloud from: {PLY_PATH}")
log_debug("Reading PLY file...")
load_start = time.time()
pcd_original = o3d.io.read_point_cloud(PLY_PATH)
load_time = time.time() - load_start
log_debug(f"File loaded in {load_time:.2f}s")

if pcd_original.is_empty():
    print("❌ Point cloud is empty!")
    exit(1)

points = np.asarray(pcd_original.points)
print(f"✅ Loaded {len(points)} points")
log_metric("Total points", f"{len(points):,}")
log_metric("Has colors", pcd_original.has_colors())
log_metric("Has normals", pcd_original.has_normals())

print(f"   Bounds: X[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
      f"Y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
      f"Z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")
log_debug(f"Point cloud center: ({points.mean(axis=0)[0]:.2f}, {points.mean(axis=0)[1]:.2f}, {points.mean(axis=0)[2]:.2f})")

# Normalize and clean
log_section("PROCESSING POINT CLOUD")
print("📐 Normalizing and centering...")
log_debug("Creating working copy of point cloud")
pcd = o3d.geometry.PointCloud(pcd_original)

log_debug("Computing center and translating to origin...")
center = pcd.get_center()
pcd.translate(-center)
log_debug(f"Translated from center: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")

log_debug("Computing bounding box and scaling...")
bbox = pcd.get_max_bound() - pcd.get_min_bound()
scale = 1.0 / np.max(bbox)
pcd.scale(scale, center=(0, 0, 0))
log_metric("Scale factor", f"{scale:.6f}")

points_norm = np.asarray(pcd.points)
log_metric("New bounds", f"[{points_norm.min():.3f}, {points_norm.max():.3f}]")

print("\n🧹 Removing outliers...")
before_count = len(pcd.points)
log_debug(f"Points before outlier removal: {before_count:,}")
log_debug("Running statistical outlier removal (nb_neighbors=20, std_ratio=3.0)...")

outlier_start = time.time()
pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
outlier_time = time.time() - outlier_start

after_count = len(pcd_clean.points)
removed = before_count - after_count
print(f"   Cleaned: {after_count:,} points (removed {removed:,} - {removed/before_count*100:.1f}%)")
log_debug(f"Outlier removal took {outlier_time:.2f}s")

print("\n📐 Estimating normals...")
log_debug("Starting normal estimation (radius=0.1, max_nn=50)...")
normal_start = time.time()
pcd_clean.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50)
)
normal_time = time.time() - normal_start
log_debug(f"Normal estimation took {normal_time:.2f}s")

log_debug("Orienting normals consistently...")
orient_start = time.time()
pcd_clean.orient_normals_consistent_tangent_plane(50)
orient_time = time.time() - orient_start
log_debug(f"Normal orientation took {orient_time:.2f}s")
log_metric("Normals estimated", f"{len(pcd_clean.points):,}")

# Generate mesh
log_section("MESH GENERATION")
print("🧱 Generating mesh with Ball Pivoting Algorithm...")
print("⏳ This may take 30-90 seconds for large point clouds...")
print(f"   Processing {len(pcd_clean.points):,} points...")
log_debug("Starting mesh generation...")

try:
    radii = [0.005, 0.01, 0.02, 0.04]
    log_metric("Radii", radii)
    log_metric("Point count for mesh", f"{len(pcd_clean.points):,}")
    
    # Progress indicator
    import threading
    import sys
    stop_indicator = threading.Event()
    
    def progress_indicator():
        chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        idx = 0
        start = time.time()
        while not stop_indicator.is_set():
            elapsed = time.time() - start
            sys.stdout.write(f'\r   {chars[idx % len(chars)]} Processing mesh... {elapsed:.1f}s')
            sys.stdout.flush()
            idx += 1
            time.sleep(0.1)
        sys.stdout.write('\r   ✓ Mesh generation complete!                    \n')
        sys.stdout.flush()
    
    log_debug("Creating mesh from point cloud (this is CPU-intensive)...")
    
    indicator_thread = threading.Thread(target=progress_indicator, daemon=True)
    indicator_thread.start()
    
    mesh_start = time.time()
    try:
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd_clean,
            o3d.utility.DoubleVector(radii)
        )
    finally:
        stop_indicator.set()
        indicator_thread.join(timeout=2)
    
    mesh_time = time.time() - mesh_start
    log_debug(f"Mesh creation took {mesh_time:.2f}s")
    
    log_debug("Computing vertex normals...")
    normal_start = time.time()
    mesh.compute_vertex_normals()
    log_debug(f"Vertex normals computed in {time.time()-normal_start:.2f}s")
    
    log_debug("Cleaning mesh (removing degenerate/duplicate triangles)...")
    clean_start = time.time()
    
    log_debug("  - Removing degenerate triangles...")
    mesh.remove_degenerate_triangles()
    
    log_debug("  - Removing duplicated triangles...")
    mesh.remove_duplicated_triangles()
    
    log_debug("  - Removing unreferenced vertices...")
    mesh.remove_unreferenced_vertices()
    
    clean_time = time.time() - clean_start
    log_debug(f"Mesh cleaning took {clean_time:.2f}s")
    
    if len(mesh.triangles) > 0:
        log_debug("Painting mesh with uniform color...")
        mesh.paint_uniform_color([0.3, 0.6, 0.9])
        
        print(f"✅ Mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles")
        log_metric("Vertices", f"{len(mesh.vertices):,}")
        log_metric("Triangles", f"{len(mesh.triangles):,}")
        log_metric("Mesh creation time", f"{mesh_time:.2f}s")
        log_metric("Mesh cleaning time", f"{clean_time:.2f}s")
        log_metric("Total mesh time", f"{mesh_time + clean_time:.2f}s")
        show_mesh = True
    else:
        print("⚠️  Warning: Mesh has no triangles! Showing point cloud only.")
        log_debug("Mesh generation produced empty mesh (0 triangles)", prefix="⚠️")
        show_mesh = False
        
except Exception as e:
    print(f"⚠️  Mesh generation failed: {e}")
    log_debug(f"Mesh error details: {str(e)}", prefix="❌")
    import traceback
    log_debug(f"Traceback:\n{traceback.format_exc()}", prefix="❌")
    show_mesh = False

# Prepare for visualization
log_section("VISUALIZATION SETUP")
log_debug("Preparing point cloud for visualization...")

if not pcd_clean.has_colors():
    log_debug("Point cloud has no colors, painting with default color...")
    pcd_clean.paint_uniform_color([0.3, 0.7, 0.3])
else:
    log_debug("Point cloud has colors")

log_metric("Final point count", f"{len(pcd_clean.points):,}")
if show_mesh:
    log_metric("Display mode", "Point Cloud + Mesh")
else:
    log_metric("Display mode", "Point Cloud Only")

# Processing summary
processing_time = time.time() - start_time
log_section("PROCESSING SUMMARY")
log_metric("Total processing time", f"{processing_time:.2f}s")
log_metric("Loading time", f"{load_time:.2f}s")
log_metric("Outlier removal time", f"{outlier_time:.2f}s")
log_metric("Normal estimation time", f"{normal_time + orient_time:.2f}s")
if show_mesh:
    log_metric("Mesh generation time", f"{mesh_time + clean_time:.2f}s")

print("\n" + "=" * 70)
print("👁️  OPENING 3D VIEWER")
print("=" * 70)
print("🖱️  Controls:")
print("   • Rotate: Left mouse drag")
print("   • Pan: Middle mouse or Ctrl+Left drag")
print("   • Zoom: Scroll wheel")
print("   • Reset view: Press 'R'")
print("   • Screenshot: Press 'PrtScn'")
print("   • Close: Press 'Q' or close window")
print("=" * 70)

log_debug("Opening Open3D visualization window...")

# Show visualizations
if show_mesh:
    print("\n🎨 Showing point cloud with mesh...")
    log_debug(f"Rendering {len(pcd_clean.points):,} points and {len(mesh.triangles):,} triangles...")
    vis_start = time.time()
    
    o3d.visualization.draw_geometries(
        [pcd_clean, mesh],
        window_name="3D Reconstruction - Point Cloud + Mesh",
        width=1400,
        height=900,
        left=50,
        top=50
    )
    
    vis_time = time.time() - vis_start
    log_debug(f"Viewer was open for {vis_time:.2f}s")
else:
    print("\n🎨 Showing point cloud...")
    log_debug(f"Rendering {len(pcd_clean.points):,} points...")
    vis_start = time.time()
    
    o3d.visualization.draw_geometries(
        [pcd_clean],
        window_name="3D Reconstruction - Point Cloud",
        width=1400,
        height=900,
        left=50,
        top=50
    )
    
    vis_time = time.time() - vis_start
    log_debug(f"Viewer was open for {vis_time:.2f}s")

total_time = time.time() - start_time
print("\n✅ Viewer closed")
log_section("SESSION COMPLETE")
log_metric("Total session time", f"{total_time:.2f}s")
log_debug("Application terminated successfully", prefix="✅")
print("=" * 70)
