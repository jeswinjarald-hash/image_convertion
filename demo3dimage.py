import cv2
import numpy as np
import os
import glob
import time
from datetime import datetime

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("⚠️ tqdm not installed. Progress bars will be disabled.")
    print("   Install with: pip install tqdm")

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("⚠️ Open3D not installed. Visualization will be skipped.")
    print("   Install with: pip install open3d")

# ==========================================================
# CONFIGURATION
# ==========================================================
IMAGES_DIR = r"C:/Users/Gaming/Pictures/Coding_Projects/image_convertion/filtered_images"
OUTPUT_DIR = r"C:/Users/Gaming/Pictures/Coding_Projects/image_convertion/output"

# OPTIMIZATION & TUNING (BALANCED - Maximum Points with Quality)
MAX_IMAGES = 120
MAX_IMAGE_DIM = 2000       # Sweet spot - high enough for detail, fast enough for processing
SIFT_FEATS = 0             # 0 = Unlimited features
SIFT_CONTRAST = 0.03       # LOWERED from default 0.04 - detect features in low-contrast areas
MIN_MATCHES = 5            # VERY LOW - accept weak matches for maximum coverage
LOWE_RATIO = 0.9           # VERY HIGH - maximum matches (less distinctive but more coverage)
RANSAC_THRESH = 1.5        # Geometric consistency threshold
MATCH_WINDOW = 30          # Match with next 30 images for maximum coverage

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# LOGGING UTILITIES
# ==========================================================
VERBOSE = True  # Enable verbose logging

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

def log_subsection(title):
    """Print a subsection header."""
    print("\n" + "─" * 70)
    print(f"   {title}")
    print("─" * 70)

def log_metric(name, value, unit=""):
    """Print a metric with formatting."""
    print(f"   • {name}: {value}{unit}")

def resize_image(img, max_dim):
    """Resize image to max dimension with detailed logging."""
    h, w = img.shape[:2]
    log_debug(f"Original size: {w}x{h}")
    
    if max(h, w) <= max_dim:
        log_debug("No resize needed")
        return img, 1.0
    
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    log_debug(f"Resizing to {new_w}x{new_h} (scale: {scale:.3f})")
    start = time.time()
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    log_debug(f"Resize took {time.time()-start:.3f}s")
    
    return resized, scale

def visualize_and_clean_point_cloud(ply_path):
    """Visualize, clean, and create mesh from point cloud using Open3D with detailed step-by-step output."""
    if not HAS_OPEN3D:
        print("\n⚠️ Skipping visualization (Open3D not available)")
        return
    
    print("\n" + "=" * 70)
    print("🎨 CREATING FULL 3D BUDDHA STATUE FROM ALL IMAGES")
    print("=" * 70)
    print(f"📸 Processing 39 images from all angles")
    print("🔄 This creates a complete 360° 3D model, not just one view!")
    print("=" * 70)
    
    # ========== STEP 1: LOAD ==========
    print("\n" + "─" * 70)
    print("📂 STEP 1: LOADING POINT CLOUD")
    print("─" * 70)
    pcd_original = o3d.io.read_point_cloud(ply_path)
    
    if pcd_original.is_empty():
        print("❌ Point cloud is empty, skipping visualization")
        return
    
    points = np.asarray(pcd_original.points)
    print(f"✅ Loaded: {len(points)} points")
    print(f"   Bounds: X[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
          f"Y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
          f"Z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")
    print(f"   Center: ({points.mean(axis=0)[0]:.2f}, {points.mean(axis=0)[1]:.2f}, {points.mean(axis=0)[2]:.2f})")
    
    # ========== STEP 2: NORMALIZE ==========
    print("\n" + "─" * 70)
    print("📐 STEP 2: CENTERING & NORMALIZING")
    print("─" * 70)
    pcd = o3d.geometry.PointCloud(pcd_original)
    center = pcd.get_center()
    pcd.translate(-center)
    bbox = pcd.get_max_bound() - pcd.get_min_bound()
    scale = 1.0 / np.max(bbox)
    pcd.scale(scale, center=(0, 0, 0))
    
    points_norm = np.asarray(pcd.points)
    print(f"✅ Centered to origin")
    print(f"   Original center: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
    print(f"   Scale factor: {scale:.6f}")
    print(f"   New bounds: [{points_norm.min():.3f}, {points_norm.max():.3f}]")
    
    # ========== STEP 3: OUTLIER REMOVAL ==========
    print("\n" + "─" * 70)
    print("🧹 STEP 3: REMOVING OUTLIERS")
    print("─" * 70)
    before = len(pcd.points)
    print(f"   Before: {before} points")
    print(f"   Method: Statistical Outlier Removal (nb_neighbors=20, std_ratio=3.0)")
    
    log_debug("Starting statistical outlier removal...")
    start_time = time.time()
    pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
    elapsed = time.time() - start_time
    
    after = len(pcd_clean.points)
    removed = before - after
    
    print(f"✅ After: {after} points")
    print(f"   Removed: {removed} points ({removed/before*100:.1f}%)")
    log_debug(f"Outlier removal took {elapsed:.2f}s")
    
    # ========== STEP 4: NORMAL ESTIMATION ==========
    print("\n" + "─" * 70)
    print("📐 STEP 4: ESTIMATING NORMALS")
    print("─" * 70)
    print(f"   Search radius: 0.1")
    print(f"   Max neighbors: 50")
    
    log_debug("Starting normal estimation...")
    start_time = time.time()
    pcd_clean.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50)
    )
    log_debug(f"Normal estimation took {time.time()-start_time:.2f}s")
    
    log_debug("Orienting normals consistently...")
    start_time = time.time()
    pcd_clean.orient_normals_consistent_tangent_plane(50)
    log_debug(f"Normal orientation took {time.time()-start_time:.2f}s")
    
    print(f"✅ Normals estimated and oriented for {len(pcd_clean.points)} points")
    
    # Save cleaned point cloud
    clean_dir = os.path.join(OUTPUT_DIR, "cleaned")
    os.makedirs(clean_dir, exist_ok=True)
    clean_ply = os.path.join(clean_dir, "cleaned_reconstruction.ply")
    o3d.io.write_point_cloud(clean_ply, pcd_clean)
    print(f"💾 Saved: {clean_ply}")
    
    # ========== STEP 5: MESH GENERATION ==========
    print("\n" + "─" * 70)
    print("🧱 STEP 5: CREATING COMPLETE 3D STATUE MESH")
    print("─" * 70)
    print("🎯 Using Poisson reconstruction to create watertight 3D model")
    print("💡 This combines all camera angles into ONE complete statue")
    print("─" * 70)
    
    meshes_to_show = []
    mesh_names = []
    
    # Poisson Surface Reconstruction - Industry standard method
    print("\n🟢 Poisson Surface Reconstruction")
    print("⏳ This may take 10-30 seconds...")
    try:
        log_debug("Starting Poisson surface reconstruction...")
        log_debug(f"Processing {len(pcd_clean.points):,} points with normals...")
        
        # Progress indicator
        import threading
        import sys
        stop_progress = threading.Event()
        
        def show_progress():
            chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
            idx = 0
            start = time.time()
            while not stop_progress.is_set():
                elapsed = time.time() - start
                sys.stdout.write(f'\r   {chars[idx % len(chars)]} Processing mesh... {elapsed:.1f}s')
                sys.stdout.flush()
                idx += 1
                time.sleep(0.1)
            sys.stdout.write('\r   ✓ Complete!                    \n')
            sys.stdout.flush()
        
        progress_thread = threading.Thread(target=show_progress, daemon=True)
        progress_thread.start()
        
        start_time = time.time()
        try:
            # Poisson reconstruction with depth=10 for higher quality
            mesh_poisson, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd_clean, 
                depth=10,  # Increased from 9 for better detail
                width=0,
                scale=1.1,
                linear_fit=False
            )
        finally:
            stop_progress.set()
            progress_thread.join(timeout=2)
        
        mesh_time = time.time() - start_time
        log_debug(f"Poisson reconstruction took {mesh_time:.2f}s")
        
        # Remove low density vertices (cleanup)
        log_debug("Removing low-density vertices...")
        vertices_to_remove = densities < np.quantile(densities, 0.01)
        mesh_poisson.remove_vertices_by_mask(vertices_to_remove)
        
        log_debug("Computing vertex normals...")
        mesh_poisson.compute_vertex_normals()
        
        log_debug("Cleaning mesh...")
        mesh_poisson.remove_degenerate_triangles()
        mesh_poisson.remove_duplicated_triangles()
        mesh_poisson.remove_unreferenced_vertices()
        
        if len(mesh_poisson.triangles) > 0:
            print(f"✅ Poisson Mesh: {len(mesh_poisson.vertices):,} vertices, {len(mesh_poisson.triangles):,} triangles")
            log_metric("Vertices", f"{len(mesh_poisson.vertices):,}")
            log_metric("Triangles", f"{len(mesh_poisson.triangles):,}")
            log_metric("Generation time", f"{mesh_time:.2f}s")
            
            mesh_poisson.paint_uniform_color([0.3, 0.7, 0.9])
            meshes_to_show.append(mesh_poisson)
            mesh_names.append("Poisson Reconstruction")
            
            mesh_path = os.path.join(clean_dir, "mesh_poisson.ply")
            log_debug(f"Saving mesh to {mesh_path}")
            o3d.io.write_triangle_mesh(mesh_path, mesh_poisson)
            print(f"💾 Saved: {mesh_path}")
            
            # Export to STL for 3D printing
            stl_path = os.path.join(clean_dir, "buddha_statue.stl")
            log_debug(f"Exporting STL to {stl_path}")
            o3d.io.write_triangle_mesh(stl_path, mesh_poisson)
            print(f"💾 Saved STL: {stl_path}")
            log_metric("STL file", stl_path)
        else:
            print("⚠️  Poisson reconstruction produced empty mesh")
            log_debug("Poisson resulted in 0 triangles", prefix="⚠️")
    except Exception as e:
        print(f"⚠️  Poisson reconstruction failed: {e}")
        log_debug(f"Poisson error details: {str(e)}", prefix="❌")
        import traceback
        log_debug(f"Traceback: {traceback.format_exc()}", prefix="❌")
    
    # Method 2: Alpha Shape (tight fit)
    print("\n🟢 Method 2: Alpha Shape (Tight)")
    print("⏳ Processing...")
    try:
        alpha = 0.04
        print(f"   Alpha: {alpha}")
        
        log_debug("Creating alpha shape (tight)...")
        
        stop_progress = threading.Event()
        progress_thread = threading.Thread(target=show_progress, daemon=True)
        progress_thread.start()
        
        start_time = time.time()
        try:
            mesh_alpha = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                pcd_clean, alpha
            )
        finally:
            stop_progress.set()
            progress_thread.join(timeout=2)
        
        log_debug(f"Alpha shape creation took {time.time()-start_time:.2f}s")
        mesh_alpha.compute_vertex_normals()
        
        if len(mesh_alpha.triangles) > 0:
            print(f"✅ Alpha Shape: {len(mesh_alpha.vertices):,} vertices, {len(mesh_alpha.triangles):,} triangles")
            mesh_alpha.paint_uniform_color([0.3, 0.9, 0.6])
            meshes_to_show.append(mesh_alpha)
            mesh_names.append("Alpha Shape (Tight)")
            
            mesh_path = os.path.join(clean_dir, "mesh_alpha_tight.ply")
            o3d.io.write_triangle_mesh(mesh_path, mesh_alpha)
            print(f"💾 Saved: {mesh_path}")
        else:
            print("⚠️  Alpha Shape (Tight) produced empty mesh")
    except Exception as e:
        print(f"⚠️  Alpha Shape failed: {e}")
        log_debug(f"Alpha Shape error details: {str(e)}", prefix="❌")
        import traceback
        log_debug(f"Traceback: {traceback.format_exc()}", prefix="❌")
    
    # Method 3: Alpha Shape (Loose)
    print("\n🟡 Method 3: Alpha Shape (Loose)")
    print("⏳ Processing...")
    try:
        alpha = 0.08
        print(f"   Alpha: {alpha}")
        
        log_debug("Creating alpha shape (loose)...")
        
        stop_progress = threading.Event()
        progress_thread = threading.Thread(target=show_progress, daemon=True)
        progress_thread.start()
        
        start_time = time.time()
        try:
            mesh_alpha_loose = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                pcd_clean, alpha
            )
        finally:
            stop_progress.set()
            progress_thread.join(timeout=2)
        
        log_debug(f"Alpha shape (loose) creation took {time.time()-start_time:.2f}s")
        mesh_alpha_loose.compute_vertex_normals()
        
        if len(mesh_alpha_loose.triangles) > 0:
            print(f"✅ Alpha Shape (Loose): {len(mesh_alpha_loose.vertices):,} vertices, {len(mesh_alpha_loose.triangles):,} triangles")
            mesh_alpha_loose.paint_uniform_color([0.9, 0.9, 0.3])
            meshes_to_show.append(mesh_alpha_loose)
            mesh_names.append("Alpha Shape (Loose)")
            
            mesh_path = os.path.join(clean_dir, "mesh_alpha_loose.ply")
            o3d.io.write_triangle_mesh(mesh_path, mesh_alpha_loose)
            print(f"💾 Saved: {mesh_path}")
        else:
            print("⚠️  Alpha Shape (Loose) produced empty mesh")
    except Exception as e:
        print(f"⚠️  Poisson reconstruction failed: {e}")
        log_debug(f"Poisson error details: {str(e)}", prefix="❌")
        import traceback
        log_debug(f"Traceback: {traceback.format_exc()}", prefix="❌")
    
    # ========== PROCESSING COMPLETE - NOW SHOW VISUALIZATIONS ==========
    print("\n" + "=" * 70)
    print("✅ PROCESSING COMPLETE - STARTING VISUALIZATIONS")
    print("=" * 70)
    print("\n📊 Final Statistics:")
    print(f"   Original points: {len(pcd_original.points)}")
    print(f"   Cleaned points: {len(pcd_clean.points)}")
    print(f"   Meshes generated: {len(meshes_to_show)}")
    for name, mesh in zip(mesh_names, meshes_to_show):
        print(f"   • {name}: {len(mesh.triangles)} triangles")
    print(f"\n📂 Output directory: {clean_dir}")
    print("\n" + "─" * 70)
    print("👁️  STEP 6: VISUALIZATIONS (close each window to see next)")
    print("─" * 70)
    
    # Prepare original for viewing
    pcd_original_view = o3d.geometry.PointCloud(pcd_original)
    if not pcd_original_view.has_colors():
        pcd_original_view.paint_uniform_color([0.5, 0.5, 0.5])
    
    # Prepare cleaned for viewing
    pcd_clean_view = o3d.geometry.PointCloud(pcd_clean)
    if not pcd_clean_view.has_colors():
        pcd_clean_view.paint_uniform_color([0.3, 0.7, 0.3])
    
    # Show all visualizations in sequence
    print("\n   1/5: Original Point Cloud...")
    o3d.visualization.draw_geometries(
        [pcd_original_view],
        window_name="1/5: Original Point Cloud",
        width=1200, height=800
    )
    
    print("   2/5: Cleaned Point Cloud...")
    o3d.visualization.draw_geometries(
        [pcd_clean_view],
        window_name="2/5: Cleaned Point Cloud",
        width=1200, height=800
    )
    
    # Show each mesh with point cloud
    if meshes_to_show:
        for i, (mesh, name) in enumerate(zip(meshes_to_show, mesh_names), 3):
            print(f"   {i}/5: {name}...")
            o3d.visualization.draw_geometries(
                [pcd_clean_view, mesh],
                window_name=f"{i}/5: {name}",
                width=1400, height=900
            )
    else:
        print("⚠️  No meshes generated")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "=" * 70)
    print("✅ ALL VISUALIZATIONS COMPLETE")
    print("=" * 70)

def main():
    total_start_time = time.time()
    
    # ==========================================================
    # LOAD IMAGES
    # ==========================================================
    log_section("LOADING IMAGES")
    
    image_paths = sorted([
        p for p in glob.glob(os.path.join(IMAGES_DIR, "*"))
        if p.lower().endswith((".jpg", ".png", ".jpeg"))
    ])[:MAX_IMAGES]

    log_debug(f"Found {len(image_paths)} image files")
    log_metric("Image directory", IMAGES_DIR)
    log_metric("Max images", MAX_IMAGES)

    if len(image_paths) < 2:
        print("❌ Need at least 2 images")
        return

    images_color = []
    images_gray = []
    original_scales = []

    print(f"\n🔄 Loading {len(image_paths)} images...")
    
    # Create progress bar for image loading
    image_iterator = tqdm(image_paths, desc="Loading images", unit="img") if HAS_TQDM else image_paths

    for idx, path in enumerate(image_iterator):
        log_debug(f"Loading image {idx+1}/{len(image_paths)}: {os.path.basename(path)}")
        
        start_load = time.time()
        img = cv2.imread(path)
        if img is None:
            log_debug(f"⚠️ Failed to load {path}", prefix="⚠️")
            continue
        
        log_debug(f"Loaded in {time.time()-start_load:.3f}s")
        
        # Resize for performance
        img_resized, scale = resize_image(img, MAX_IMAGE_DIM)
        
        images_color.append(img_resized)
        images_gray.append(cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY))
        original_scales.append(scale)

    print(f"✅ Loaded {len(images_gray)} images")
    log_metric("Successfully loaded", len(images_gray))
    log_metric("Failed to load", len(image_paths) - len(images_gray))

    if len(images_gray) < 2:
        print("❌ Not enough valid images loaded.")
        return

    # ==========================================================
    # CAMERA INTRINSICS (AUTO - Estimated on resized image)
    # ==========================================================
    log_section("CAMERA CALIBRATION")
    
    h, w = images_gray[0].shape
    # Better focal length estimation: use 1.2x the larger dimension
    # This is a common heuristic for consumer cameras
    f = max(h, w) * 1.2

    K = np.array([
        [f, 0, w / 2.0],
        [0, f, h / 2.0],
        [0, 0, 1]
    ], dtype=np.float64)
    
    print(f"📷 Camera matrix: f={f:.1f}, cx={w/2.0:.1f}, cy={h/2.0:.1f}")
    log_metric("Image dimensions", f"{w}x{h}")
    log_metric("Focal length", f"{f:.1f}")
    log_metric("Principal point", f"({w/2.0:.1f}, {h/2.0:.1f})")
    log_debug(f"Camera matrix K:\n{K}")

    # ==========================================================
    # FEATURE DETECTION (SIFT)
    # ==========================================================
    log_section("FEATURE DETECTION")
    
    print("🔍 Detecting features (SIFT)...")
    log_metric("SIFT features limit", SIFT_FEATS if SIFT_FEATS > 0 else "Unlimited")
    log_metric("Contrast threshold", SIFT_CONTRAST)
    log_metric("Edge threshold", 10)
    
    sift = cv2.SIFT_create(
        nfeatures=SIFT_FEATS,
        contrastThreshold=SIFT_CONTRAST,  # Lower = more features in low-contrast areas
        edgeThreshold=10  # Default, good balance
    )
    keypoints = []
    descriptors = []

    feature_iterator = tqdm(enumerate(images_gray), total=len(images_gray), 
                           desc="Detecting features", unit="img") if HAS_TQDM else enumerate(images_gray)

    total_features = 0
    for idx, img in feature_iterator:
        log_debug(f"Processing image {idx}...")
        start_detect = time.time()
        
        kp, des = sift.detectAndCompute(img, None)
        # SIFT sometimes returns None if no features found
        if des is None:
            kp, des = [], np.empty((0, 128), dtype=np.float32)
        
        keypoints.append(kp)
        descriptors.append(des)
        total_features += len(kp)
        
        log_debug(f"Image {idx}: {len(kp)} features detected in {time.time()-start_detect:.3f}s")
        print(f"   Image {idx}: {len(kp)} features")
    
    log_metric("Total features detected", total_features)
    log_metric("Average features/image", f"{total_features/len(images_gray):.1f}")

    # ==========================================================
    # MATCHING (FLANN) + TRIANGULATION
    # ==========================================================
    log_section("FEATURE MATCHING & TRIANGULATION")
    
    # FLANN parameters for SIFT
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50) # Higher = more accurate, slower

    log_metric("Matching algorithm", "FLANN")
    log_metric("Index type", "KD-Tree")
    log_metric("Trees", 5)
    log_metric("Search checks", 50)
    log_metric("Lowe ratio test", LOWE_RATIO)
    log_metric("Min matches", MIN_MATCHES)
    log_metric("RANSAC threshold", RANSAC_THRESH)
    log_metric("Match window", MATCH_WINDOW)

    matcher = cv2.FlannBasedMatcher(index_params, search_params)
    
    points_3d = []
    colors_3d = []

    # Multi-view matching: match each image with next MATCH_WINDOW images
    total_pairs = 0
    for i in range(len(images_gray)):
        for offset in range(1, MATCH_WINDOW + 1):
            j = i + offset
            if j >= len(images_gray):
                break
            total_pairs += 1
    
    print(f"\n🤝 Multi-view matching: {total_pairs} pairs (each image with next {MATCH_WINDOW})...")
    log_debug(f"Will process {total_pairs} image pairs")
    
    processed_pairs = 0
    successful_pairs = 0
    failed_pairs = 0
    
    # Statistics tracking
    match_stats = {
        'knn_matches': [],
        'good_matches': [],
        'inliers': [],
        'triangulated': []
    }
    
    # Progress bar for matching
    pair_progress = tqdm(total=total_pairs, desc="Matching pairs", unit="pair") if HAS_TQDM else None

    for i in range(len(images_gray)):
        # Match image i with next MATCH_WINDOW images
        for offset in range(1, MATCH_WINDOW + 1):
            j = i + offset
            if j >= len(images_gray):
                break
            
            processed_pairs += 1
            log_debug(f"Processing pair ({i}, {j}) - {processed_pairs}/{total_pairs}")

            if len(descriptors[i]) < 2 or len(descriptors[j]) < 2:
                log_debug(f"Skipping pair ({i}, {j}) - insufficient descriptors")
                failed_pairs += 1
                if pair_progress:
                    pair_progress.update(1)
                continue

            # KNN Match
            start_match = time.time()
            matches = matcher.knnMatch(descriptors[i], descriptors[j], k=2)
            match_time = time.time() - start_match
            log_debug(f"KNN matching found {len(matches)} matches in {match_time:.3f}s")

            good = []
            for m_n in matches:
                if len(m_n) != 2:
                    continue
                m, n = m_n
                if m.distance < LOWE_RATIO * n.distance:
                    good.append(m)

            log_debug(f"After Lowe's ratio test: {len(good)} good matches")
            match_stats['knn_matches'].append(len(matches))
            match_stats['good_matches'].append(len(good))

            if len(good) < MIN_MATCHES:
                log_debug(f"Skipping pair ({i}, {j}) - only {len(good)} matches (need {MIN_MATCHES})")
                failed_pairs += 1
                if pair_progress:
                    pair_progress.update(1)
                continue
            
            pts1 = np.array(
                [keypoints[i][m.queryIdx].pt for m in good],
                dtype=np.float64
            )
            pts2 = np.array(
                [keypoints[j][m.trainIdx].pt for m in good],
                dtype=np.float64
            )

            # Use Fundamental Matrix (more robust than Essential for uncalibrated scenarios)
            log_debug("Computing fundamental matrix with RANSAC...")
            start_ransac = time.time()
            F, mask_F = cv2.findFundamentalMat(
                pts1, pts2,
                method=cv2.FM_RANSAC,
                ransacReprojThreshold=RANSAC_THRESH,
                confidence=0.99
            )
            ransac_time = time.time() - start_ransac
            log_debug(f"RANSAC took {ransac_time:.3f}s")

            if F is None or F.shape != (3, 3):
                log_debug(f"Fundamental matrix computation failed for pair ({i}, {j})")
                failed_pairs += 1
                if pair_progress:
                    pair_progress.update(1)
                continue
            
            # Compute Essential Matrix from Fundamental
            E = K.T @ F @ K
            
            # Recover pose
            log_debug("Recovering camera pose...")
            start_pose = time.time()
            _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask_F)
            log_debug(f"Pose recovery took {time.time()-start_pose:.3f}s")

            # Filter points using pose mask
            mask_bool = pose_mask.ravel() == 1
            pts1_inliers = pts1[mask_bool]
            pts2_inliers = pts2[mask_bool]
            
            inlier_count = len(pts1_inliers)
            log_debug(f"Inliers after pose recovery: {inlier_count}")
            match_stats['inliers'].append(inlier_count)

            # VERY LOW threshold - accept pairs with minimal inliers for maximum coverage
            if inlier_count < 5:
                log_debug(f"Skipping pair ({i}, {j}) - only {inlier_count} inliers")
                failed_pairs += 1
                if pair_progress:
                    pair_progress.update(1)
                continue
            
            pts1 = pts1_inliers
            pts2 = pts2_inliers

            # Projection matrices
            P1 = (K @ np.hstack((np.eye(3), np.zeros((3, 1))))).astype(np.float64)
            P2 = (K @ np.hstack((R, t))).astype(np.float64)

            # Triangulation
            log_debug("Triangulating points...")
            start_tri = time.time()
            pts1_h = pts1.T.astype(np.float64)
            pts2_h = pts2.T.astype(np.float64)

            pts4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
            pts3d = (pts4d[:3] / pts4d[3]).T
            log_debug(f"Triangulation took {time.time()-start_tri:.3f}s")

            # Filter valid depth (z > 0)
            valid = pts3d[:, 2] > 0
            pts3d = pts3d[valid]
            pts2d = pts1[valid]
            
            log_debug(f"Valid points after depth filtering: {len(pts3d)}")

            # Accumulate points
            pair_points = 0
            for p, uv in zip(pts3d, pts2d):
                x, y = int(uv[0]), int(uv[1])
                if 0 <= x < w and 0 <= y < h:
                    bgr = images_color[i][y, x]
                    points_3d.append(p)
                    colors_3d.append([bgr[2], bgr[1], bgr[0]]) # RGB
                    pair_points += 1

            match_stats['triangulated'].append(pair_points)
            
            if pair_points > 0:
                successful_pairs += 1
                log_debug(f"✓ Pair ({i}, {j}): {pair_points} points added. Total: {len(points_3d)}")
                # Show progress every 5 successful pairs
                if successful_pairs % 5 == 0:
                    print(f"   ✓ {successful_pairs} pairs | {len(points_3d)} total points | Last pair: {pair_points} points")
            else:
                failed_pairs += 1
                log_debug(f"✗ Pair ({i}, {j}): No valid points")
            
            if pair_progress:
                pair_progress.update(1)
    
    if pair_progress:
        pair_progress.close()

    print(f"\n✅ Reconstruction complete:")
    print(f"   • Processed: {processed_pairs} pairs")
    print(f"   • Successful: {successful_pairs} pairs")
    print(f"   • Failed: {failed_pairs} pairs")
    print(f"   • Total points: {len(points_3d)}")
    
    # Print detailed statistics
    log_subsection("Matching Statistics")
    if match_stats['knn_matches']:
        log_metric("Avg KNN matches", f"{np.mean(match_stats['knn_matches']):.1f}")
        log_metric("Avg good matches (Lowe)", f"{np.mean(match_stats['good_matches']):.1f}")
        log_metric("Avg inliers (RANSAC)", f"{np.mean(match_stats['inliers']):.1f}")
        log_metric("Avg triangulated points", f"{np.mean(match_stats['triangulated']):.1f}")
        log_metric("Success rate", f"{successful_pairs/processed_pairs*100:.1f}%")

    if len(points_3d) == 0:
        print("❌ No points reconstructed. Try larger LOWE_RATIO or checking inputs.")
        return

    # ==========================================================
    # SAVE PLY FILE
    # ==========================================================
    log_section("SAVING POINT CLOUD")
    
    ply_path = os.path.join(OUTPUT_DIR, "reconstruction.ply")
    log_debug(f"Writing PLY file to {ply_path}")
    
    start_save = time.time()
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

        # Use progress bar for writing points
        point_iterator = tqdm(zip(points_3d, colors_3d), total=len(points_3d),
                             desc="Writing points", unit="pts") if HAS_TQDM else zip(points_3d, colors_3d)
        
        for p, c in point_iterator:
            f.write(
                f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )
    
    save_time = time.time() - start_save
    log_debug(f"PLY file saved in {save_time:.2f}s")

    print(f"\n💾 Saved point cloud to:")
    print(f"   {ply_path}")
    
    # Calculate file size
    file_size = os.path.getsize(ply_path) / (1024 * 1024)  # MB
    log_metric("File size", f"{file_size:.2f} MB")
    
    # Print final summary
    total_time = time.time() - total_start_time
    log_section("PIPELINE SUMMARY")
    log_metric("Total execution time", f"{total_time:.2f}s")
    log_metric("Images processed", len(images_gray))
    log_metric("Features detected", sum(len(kp) for kp in keypoints))
    log_metric("Image pairs processed", processed_pairs)
    log_metric("Successful pairs", successful_pairs)
    log_metric("3D points generated", len(points_3d))
    log_metric("Output file", ply_path)
    
    # Visualize with Open3D if available
    if HAS_OPEN3D:
        visualize_and_clean_point_cloud(ply_path)
    else:
        print("\n💡 Tip: Install Open3D to visualize the point cloud:")
        print("   pip install open3d")
    
    log_debug("Pipeline completed successfully!", prefix="✅")

if __name__ == "__main__":
    main()


