import cv2
import numpy as np
import os
import glob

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
IMAGES_DIR = r"D:/jeswin/image_3D/filtered_images"
OUTPUT_DIR = r"D:/jeswin/output"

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

def resize_image(img, max_dim):
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

def visualize_and_clean_point_cloud(ply_path):
    """Visualize, clean, and create mesh from point cloud using Open3D with detailed step-by-step output."""
    if not HAS_OPEN3D:
        print("\n⚠️ Skipping visualization (Open3D not available)")
        return
    
    print("\n" + "=" * 70)
    print("🎨 STEP-BY-STEP 3D RECONSTRUCTION PIPELINE")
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
    
    pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
    after = len(pcd_clean.points)
    removed = before - after
    
    print(f"✅ After: {after} points")
    print(f"   Removed: {removed} points ({removed/before*100:.1f}%)")
    
    # ========== STEP 4: NORMAL ESTIMATION ==========
    print("\n" + "─" * 70)
    print("📐 STEP 4: ESTIMATING NORMALS")
    print("─" * 70)
    print(f"   Search radius: 0.1")
    print(f"   Max neighbors: 50")
    
    pcd_clean.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50)
    )
    pcd_clean.orient_normals_consistent_tangent_plane(50)
    print(f"✅ Normals estimated and oriented for {len(pcd_clean.points)} points")
    
    # Save cleaned point cloud
    clean_dir = os.path.join(OUTPUT_DIR, "cleaned")
    os.makedirs(clean_dir, exist_ok=True)
    clean_ply = os.path.join(clean_dir, "cleaned_reconstruction.ply")
    o3d.io.write_point_cloud(clean_ply, pcd_clean)
    print(f"💾 Saved: {clean_ply}")
    
    # ========== STEP 5: MESH GENERATION (Multiple Methods) ==========
    print("\n" + "─" * 70)
    print("🧱 STEP 5: MESH GENERATION (TRYING MULTIPLE METHODS)")
    print("─" * 70)
    
    meshes_to_show = []
    mesh_names = []
    
    # Method 1: Ball Pivoting (follows point cloud closely)
    print("\n🔵 Method 1: Ball Pivoting Algorithm")
    try:
        radii = [0.005, 0.01, 0.02, 0.04]
        print(f"   Radii: {radii}")
        mesh_ball = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd_clean,
            o3d.utility.DoubleVector(radii)
        )
        mesh_ball.compute_vertex_normals()
        mesh_ball.remove_degenerate_triangles()
        mesh_ball.remove_duplicated_triangles()
        mesh_ball.remove_unreferenced_vertices()
        
        print(f"✅ Ball Pivoting: {len(mesh_ball.vertices)} vertices, {len(mesh_ball.triangles)} triangles")
        mesh_ball.paint_uniform_color([0.3, 0.6, 0.9])
        meshes_to_show.append(mesh_ball)
        mesh_names.append("Ball Pivoting")
        
        mesh_path = os.path.join(clean_dir, "mesh_ball_pivoting.ply")
        o3d.io.write_triangle_mesh(mesh_path, mesh_ball)
        print(f"💾 Saved: {mesh_path}")
    except Exception as e:
        print(f"⚠️  Ball Pivoting failed: {e}")
    
    # Method 2: Alpha Shape (tight fit)
    print("\n🟢 Method 2: Alpha Shape (Tight)")
    try:
        alpha = 0.04
        print(f"   Alpha: {alpha}")
        mesh_alpha = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
            pcd_clean, alpha
        )
        mesh_alpha.compute_vertex_normals()
        
        print(f"✅ Alpha Shape: {len(mesh_alpha.vertices)} vertices, {len(mesh_alpha.triangles)} triangles")
        mesh_alpha.paint_uniform_color([0.3, 0.9, 0.6])
        meshes_to_show.append(mesh_alpha)
        mesh_names.append("Alpha Shape (Tight)")
        
        mesh_path = os.path.join(clean_dir, "mesh_alpha_tight.ply")
        o3d.io.write_triangle_mesh(mesh_path, mesh_alpha)
        print(f"💾 Saved: {mesh_path}")
    except Exception as e:
        print(f"⚠️  Alpha Shape failed: {e}")
    
    # Method 3: Alpha Shape (Loose)
    print("\n🟡 Method 3: Alpha Shape (Loose)")
    try:
        alpha = 0.08
        print(f"   Alpha: {alpha}")
        mesh_alpha_loose = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
            pcd_clean, alpha
        )
        mesh_alpha_loose.compute_vertex_normals()
        
        print(f"✅ Alpha Shape (Loose): {len(mesh_alpha_loose.vertices)} vertices, {len(mesh_alpha_loose.triangles)} triangles")
        mesh_alpha_loose.paint_uniform_color([0.9, 0.9, 0.3])
        meshes_to_show.append(mesh_alpha_loose)
        mesh_names.append("Alpha Shape (Loose)")
        
        mesh_path = os.path.join(clean_dir, "mesh_alpha_loose.ply")
        o3d.io.write_triangle_mesh(mesh_path, mesh_alpha_loose)
        print(f"💾 Saved: {mesh_path}")
    except Exception as e:
        print(f"⚠️  Alpha Shape (Loose) failed: {e}")
    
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
    # ==========================================================
    # LOAD IMAGES
    # ==========================================================
    image_paths = sorted([
        p for p in glob.glob(os.path.join(IMAGES_DIR, "*"))
        if p.lower().endswith((".jpg", ".png", ".jpeg"))
    ])[:MAX_IMAGES]

    if len(image_paths) < 2:
        print("❌ Need at least 2 images")
        return

    images_color = []
    images_gray = []
    original_scales = []

    print(f"🔄 Loading {len(image_paths)} images...")

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        
        # Resize for performance
        img_resized, scale = resize_image(img, MAX_IMAGE_DIM)
        
        images_color.append(img_resized)
        images_gray.append(cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY))
        original_scales.append(scale)

    print(f"✅ Loaded {len(images_gray)} images")

    if len(images_gray) < 2:
        print("❌ Not enough valid images loaded.")
        return

    # ==========================================================
    # CAMERA INTRINSICS (AUTO - Estimated on resized image)
    # ==========================================================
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

    # ==========================================================
    # FEATURE DETECTION (SIFT)
    # ==========================================================
    print("🔍 Detecting features (SIFT)...")
    sift = cv2.SIFT_create(
        nfeatures=SIFT_FEATS,
        contrastThreshold=SIFT_CONTRAST,  # Lower = more features in low-contrast areas
        edgeThreshold=10  # Default, good balance
    )
    keypoints = []
    descriptors = []

    for idx, img in enumerate(images_gray):
        kp, des = sift.detectAndCompute(img, None)
        # SIFT sometimes returns None if no features found
        if des is None:
            kp, des = [], np.empty((0, 128), dtype=np.float32)
        
        keypoints.append(kp)
        descriptors.append(des)
        print(f"   Image {idx}: {len(kp)} features")

    # ==========================================================
    # MATCHING (FLANN) + TRIANGULATION
    # ==========================================================
    # FLANN parameters for SIFT
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50) # Higher = more accurate, slower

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
    
    print(f"🤝 Multi-view matching: {total_pairs} pairs (each image with next {MATCH_WINDOW})...")
    
    processed_pairs = 0
    successful_pairs = 0

    for i in range(len(images_gray)):
        # Match image i with next MATCH_WINDOW images
        for offset in range(1, MATCH_WINDOW + 1):
            j = i + offset
            if j >= len(images_gray):
                break
            
            processed_pairs += 1

            if len(descriptors[i]) < 2 or len(descriptors[j]) < 2:
                continue

            # KNN Match
            matches = matcher.knnMatch(descriptors[i], descriptors[j], k=2)

            good = []
            for m_n in matches:
                if len(m_n) != 2:
                    continue
                m, n = m_n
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

            # Use Fundamental Matrix (more robust than Essential for uncalibrated scenarios)
            F, mask_F = cv2.findFundamentalMat(
                pts1, pts2,
                method=cv2.FM_RANSAC,
                ransacReprojThreshold=RANSAC_THRESH,
                confidence=0.99
            )

            if F is None or F.shape != (3, 3):
                continue
            
            # Compute Essential Matrix from Fundamental
            E = K.T @ F @ K
            
            # Recover pose
            _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask_F)

            # Filter points using pose mask
            mask_bool = pose_mask.ravel() == 1
            pts1_inliers = pts1[mask_bool]
            pts2_inliers = pts2[mask_bool]
            
            inlier_count = len(pts1_inliers)

            # VERY LOW threshold - accept pairs with minimal inliers for maximum coverage
            if inlier_count < 5:
                continue
            
            pts1 = pts1_inliers
            pts2 = pts2_inliers

            # Projection matrices
            P1 = (K @ np.hstack((np.eye(3), np.zeros((3, 1))))).astype(np.float64)
            P2 = (K @ np.hstack((R, t))).astype(np.float64)

            # Triangulation
            pts1_h = pts1.T.astype(np.float64)
            pts2_h = pts2.T.astype(np.float64)

            pts4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
            pts3d = (pts4d[:3] / pts4d[3]).T

            # Filter valid depth (z > 0)
            valid = pts3d[:, 2] > 0
            pts3d = pts3d[valid]
            pts2d = pts1[valid]

            # Accumulate points
            pair_points = 0
            for p, uv in zip(pts3d, pts2d):
                x, y = int(uv[0]), int(uv[1])
                if 0 <= x < w and 0 <= y < h:
                    bgr = images_color[i][y, x]
                    points_3d.append(p)
                    colors_3d.append([bgr[2], bgr[1], bgr[0]]) # RGB
                    pair_points += 1

            if pair_points > 0:
                successful_pairs += 1
                # Show progress every 5 successful pairs
                if successful_pairs % 5 == 0:
                    print(f"   ✓ {successful_pairs} pairs | {len(points_3d)} total points | Last pair: {pair_points} points")

    print(f"\n✅ Reconstruction complete:")
    print(f"   • Processed: {processed_pairs} pairs")
    print(f"   • Successful: {successful_pairs} pairs")
    print(f"   • Total points: {len(points_3d)}")

    if len(points_3d) == 0:
        print("❌ No points reconstructed. Try larger LOWE_RATIO or checking inputs.")
        return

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
                f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )

    print(f"\n💾 Saved point cloud to:")
    print(f"   {ply_path}")
    
    # Visualize with Open3D if available
    if HAS_OPEN3D:
        visualize_and_clean_point_cloud(ply_path)
    else:
        print("\n💡 Tip: Install Open3D to visualize the point cloud:")
        print("   pip install open3d")

if __name__ == "__main__":
    main()


