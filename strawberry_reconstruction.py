"""
Ultra-robust 3D reconstruction specifically designed for challenging images
Handles extreme variations in quality, lighting, and appearance
"""

import cv2
import numpy as np
import trimesh
import os
from glob import glob
from pathlib import Path

def super_robust_segmentation(image):
    """
    Extremely robust segmentation using ensemble of methods
    """
    h, w = image.shape[:2]
    
    # Multiple segmentation approaches
    masks = []
    
    # 1. GrabCut (automatic foreground detection)
    try:
        mask_gc = np.zeros(image.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        margin_h, margin_w = int(h * 0.15), int(w * 0.15)
        rect = (margin_w, margin_h, w - 2*margin_w, h - 2*margin_h)
        cv2.grabCut(image, mask_gc, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask1 = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype('uint8')
        masks.append(mask1)
    except:
        pass
    
    # 2. Multiple color space thresholding
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Otsu on grayscale
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(mask2)
    
    # Inverted Otsu (for different cases)
    _, mask2_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masks.append(mask2_inv)
    
    # 3. HSV color-based segmentation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Detect bright/saturated regions (typical foreground)
    _, s, v = cv2.split(hsv)
    _, mask3 = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(mask3)
    
    # 4. LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b_channel = cv2.split(lab)
    _, mask4 = cv2.threshold(l, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(mask4)
    
    # 5. Edge-based contour detection
    edges = cv2.Canny(gray, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask5 = np.zeros((h, w), dtype=np.uint8)
    if contours:
        # Find largest contour
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask5, [largest], -1, 255, -1)
        masks.append(mask5)
    
    # 6. Adaptive thresholding
    mask6 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 21, 5)
    masks.append(mask6)
    
    # 7. Watershed segmentation
    try:
        # Markers for watershed
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
        
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        markers = cv2.watershed(image, markers)
        mask7 = np.zeros((h, w), dtype=np.uint8)
        mask7[markers > 1] = 255
        masks.append(mask7)
    except:
        pass
    
    # Ensemble voting: combine all masks
    if len(masks) == 0:
        return np.ones((h, w), dtype=np.uint8) * 255
    
    # Average all masks
    combined = np.mean(np.array(masks), axis=0).astype(np.uint8)
    
    # Threshold at 50% agreement
    _, final_mask = cv2.threshold(combined, 127, 255, cv2.THRESH_BINARY)
    
    # Heavy morphological cleaning
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=5)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=3)
    
    # Keep only largest connected component
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        final_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(final_mask, [largest], -1, 255, -1)
        
        # Fill holes
        kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_fill, iterations=5)
    
    return final_mask

def multi_cue_depth_estimation(image, mask):
    """
    Estimate depth using multiple visual cues
    """
    h, w = image.shape[:2]
    
    # Convert to different color spaces
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Depth cue 1: Intensity (both directions)
    depth_bright = enhanced.astype(np.float32) / 255.0
    depth_dark = 1.0 - depth_bright
    
    # Depth cue 2: Gradient magnitude (edges = depth discontinuities)
    grad_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=5)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    gradient_norm = gradient / (gradient.max() + 1e-5)
    
    # Depth cue 3: Texture/detail (Laplacian variance)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=5)
    texture = np.abs(laplacian)
    texture_norm = texture / (texture.max() + 1e-5)
    
    # Depth cue 4: Shading (assume light from top-left)
    # Positive vertical gradient = shadow (further away)
    shading = np.abs(grad_y)
    shading_norm = shading / (shading.max() + 1e-5)
    
    # Depth cue 5: Color saturation (more saturated = closer)
    _, saturation, _ = cv2.split(hsv)
    sat_norm = saturation.astype(np.float32) / 255.0
    
    # Depth cue 6: Distance transform from edges (smooth interpolation)
    edges = cv2.Canny(enhanced, 50, 150)
    dist_from_edges = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    dist_norm = dist_from_edges / (dist_from_edges.max() + 1e-5)
    
    # Combine depth cues with adaptive weighting
    # Determine which brightness direction to use based on mean
    mask_float = mask.astype(np.float32) / 255.0
    masked_gray = gray * mask_float
    mean_brightness = masked_gray.sum() / (mask_float.sum() + 1e-5)
    
    if mean_brightness > 127:
        # Bright object on dark background
        intensity_depth = depth_bright
    else:
        # Dark object on bright background
        intensity_depth = depth_dark
    
    # Weighted combination
    depth = (0.35 * intensity_depth + 
            0.15 * (1 - gradient_norm) +  # Smooth areas = same depth
            0.15 * texture_norm +          # More texture = closer
            0.10 * (1 - shading_norm) +    # Less shadow = closer
            0.15 * sat_norm +              # More saturated = closer
            0.10 * dist_norm)              # Smoother interpolation
    
    # Apply mask
    depth = depth * mask_float
    
    # Bilateral filter for edge-preserving smoothing
    depth_8u = (depth * 255).astype(np.uint8)
    depth_smoothed = cv2.bilateralFilter(depth_8u, 9, 75, 75)
    depth = depth_smoothed.astype(np.float32) / 255.0
    
    # Apply non-linear mapping for better depth perception
    depth = np.power(depth + 0.1, 0.8)  # Prevent zero depths
    depth = depth / (depth.max() + 1e-5)  # Normalize
    
    return depth

def create_mesh_from_depth(image, depth, mask, scale=100, depth_scale=40):
    """
    Convert depth map to 3D mesh with intelligent vertex culling
    """
    h, w = depth.shape
    
    # Downsample for performance (optional)
    stride = 2
    
    vertices = []
    colors = []
    vertex_map = np.full((h, w), -1, dtype=np.int32)
    
    vertex_idx = 0
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            if mask[y, x] > 127:  # Only foreground
                # 3D coordinates
                px = (x - w/2) * scale / w
                py = (h/2 - y) * scale / h
                pz = depth[y, x] * depth_scale
                
                vertices.append([px, py, pz])
                
                # Color
                b, g, r = image[y, x]
                colors.append([r/255.0, g/255.0, b/255.0, 1.0])
                
                vertex_map[y, x] = vertex_idx
                vertex_idx += 1
    
    # Create faces
    faces = []
    for y in range(0, h - stride, stride):
        for x in range(0, w - stride, stride):
            v00 = vertex_map[y, x]
            v01 = vertex_map[y, x + stride] if x + stride < w else -1
            v10 = vertex_map[y + stride, x] if y + stride < h else -1
            v11 = vertex_map[y + stride, x + stride] if y + stride < h and x + stride < w else -1
            
            # Create triangles if all vertices exist
            if v00 >= 0 and v01 >= 0 and v10 >= 0:
                faces.append([v00, v01, v10])
            if v01 >= 0 and v11 >= 0 and v10 >= 0:
                faces.append([v01, v11, v10])
    
    vertices = np.array(vertices, dtype=np.float32)
    faces = np.array(faces, dtype=np.int32)
    colors = np.array(colors, dtype=np.float32)
    
    return vertices, faces, colors

def process_images_robust(input_folder, output_folder, max_images=15):
    """
    Main robust processing pipeline
    """
    print("=" * 70)
    print("🍓 ULTRA-ROBUST 3D RECONSTRUCTION")
    print("=" * 70)
    
    os.makedirs(output_folder, exist_ok=True)
    debug_dir = os.path.join(output_folder, "debug_robust")
    os.makedirs(debug_dir, exist_ok=True)
    
    # Find images
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.PNG"]
    image_files = []
    for pattern in patterns:
        image_files.extend(glob(os.path.join(input_folder, pattern)))
    
    image_files = sorted(image_files)[:max_images]
    
    if len(image_files) == 0:
        print("❌ No images found!")
        return None
    
    print(f"\n📸 Found {len(image_files)} images to process")
    
    all_meshes = []
    
    for i, img_path in enumerate(image_files):
        print(f"\n{'='*70}")
        print(f"[{i+1}/{len(image_files)}] {Path(img_path).name}")
        print('='*70)
        
        # Load
        img = cv2.imread(img_path)
        if img is None:
            print("  ❌ Failed to load")
            continue
        
        # Resize to standard size
        target_size = 500
        h, w = img.shape[:2]
        if h > w:
            new_h = target_size
            new_w = int(w * (target_size / h))
        else:
            new_w = target_size
            new_h = int(h * (target_size / w))
        
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        print(f"  📐 Resized to: {new_w}x{new_h}")
        
        # Denoise
        print("  🧹 Denoising...")
        img_clean = cv2.fastNlMeansDenoisingColored(img_resized, None, 10, 10, 7, 21)
        
        # Segment
        print("  ✂️  Segmenting (ensemble method)...")
        mask = super_robust_segmentation(img_clean)
        
        # Calculate mask coverage
        coverage = (mask > 127).sum() / (mask.shape[0] * mask.shape[1]) * 100
        print(f"  📊 Mask coverage: {coverage:.1f}%")
        
        if coverage < 5:
            print("  ⚠️  Mask too small, skipping")
            continue
        
        # Depth estimation
        print("  🗺️  Estimating depth (multi-cue)...")
        depth = multi_cue_depth_estimation(img_clean, mask)
        
        # Save debug visualization
        debug_viz = np.hstack([
            img_resized,
            cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
            cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_JET)
        ])
        debug_path = os.path.join(debug_dir, f"debug_{i:03d}.jpg")
        cv2.imwrite(debug_path, debug_viz)
        print(f"  💾 Debug saved: {Path(debug_path).name}")
        
        # Create mesh
        print("  🔺 Creating 3D mesh...")
        vertices, faces, colors = create_mesh_from_depth(img_clean, depth, mask)
        
        if len(vertices) > 100 and len(faces) > 100:
            all_meshes.append((vertices, faces, colors))
            print(f"  ✅ Mesh: {len(vertices)} vertices, {len(faces)} faces")
        else:
            print(f"  ⚠️  Mesh too small, skipping")
    
    if len(all_meshes) == 0:
        print("\n❌ No valid meshes created!")
        return None
    
    # Merge meshes
    print(f"\n{'='*70}")
    print(f"🔗 MERGING {len(all_meshes)} MESHES")
    print('='*70)
    
    all_verts = []
    all_faces = []
    all_colors = []
    vertex_offset = 0
    
    for verts, faces, colors in all_meshes:
        all_verts.append(verts)
        all_faces.append(faces + vertex_offset)
        all_colors.append(colors)
        vertex_offset += len(verts)
    
    merged_verts = np.vstack(all_verts)
    merged_faces = np.vstack(all_faces)
    merged_colors = np.vstack(all_colors)
    
    print(f"  Total: {len(merged_verts)} vertices, {len(merged_faces)} faces")
    
    # Create trimesh
    mesh = trimesh.Trimesh(
        vertices=merged_verts,
        faces=merged_faces,
        vertex_colors=merged_colors,
        process=False
    )
    
    # Clean
    print("\n🔧 Cleaning mesh...")
    # Use merge_vertices to remove duplicates and unreferenced
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    
    # Fill holes
    print("  🕳️  Filling holes...")
    trimesh.repair.fill_holes(mesh)
    
    # Smooth
    print("  ✨ Smoothing...")
    trimesh.smoothing.filter_laplacian(mesh, iterations=2)
    
    # Save
    output_path = os.path.join(output_folder, "strawberry_robust.stl")
    mesh.export(output_path)
    
    print(f"\n{'='*70}")
    print("✅ RECONSTRUCTION COMPLETE!")
    print('='*70)
    print(f"📊 Final: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    print(f"💾 Saved: {output_path}")
    
    return mesh

if __name__ == "__main__":
    INPUT_FOLDER = "filtered_images"
    OUTPUT_FOLDER = r"D:\jeswin\git\image_convertion\sample"
    
    mesh = process_images_robust(INPUT_FOLDER, OUTPUT_FOLDER, max_images=20)
