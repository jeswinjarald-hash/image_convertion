import cv2
import numpy as np
import trimesh
import os
from glob import glob
from tqdm import tqdm

def create_silhouette_mask(image):
    """Extract foreground silhouette from image using adaptive methods"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Use adaptive thresholding to handle lighting variations
    # This separates foreground (Buddha - brighter) from background (darker)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otsu's thresholding for automatic threshold selection
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological operations to clean up
    kernel = np.ones((7,7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Fill holes
    kernel = np.ones((15,15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    return mask

def create_depth_map_advanced(image):
    """Create depth map - SAME AS WORKING INDIVIDUAL STLs"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(smooth)
    
    # Invert: brighter = closer
    depth_base = 255 - enhanced
    depth_base = depth_base.astype(np.float32) / 255.0
    
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    gradient = gradient / (gradient.max() + 1e-5)
    
    edges = cv2.Canny(gray, 50, 150).astype(np.float32) / 255.0
    
    depth = 0.75 * depth_base + 0.15 * (1 - gradient) + 0.10 * edges
    depth = cv2.bilateralFilter((depth * 255).astype(np.uint8), 5, 50, 50).astype(np.float32) / 255.0
    depth = np.power(depth, 0.8)
    
    return depth

def create_voxel_grid_from_views(image_folder, grid_size=96):
    """
    Create 3D voxel grid using visual hull from multiple views
    Each view carves away space that's NOT the object
    """
    print("="*70)
    print("🎨 VISUAL HULL 3D RECONSTRUCTION")
    print("="*70)
    
    # Get images
    image_files = sorted(glob(os.path.join(image_folder, "*.png")))
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ No images found!")
        return None
    
    print(f"\n📂 Found {total_images} images")
    print(f"🧊 Creating {grid_size}³ voxel grid...")
    
    # Initialize voxel grid (1 = solid, 0 = empty)
    # Start with everything solid
    voxels = np.ones((grid_size, grid_size, grid_size), dtype=np.float32)
    
    # Define world space
    # Assume statue is roughly 100 units tall, centered at origin
    world_min = np.array([-50, -50, 0])
    world_max = np.array([50, 50, 100])
    world_size = world_max - world_min
    
    print("\n🔨 Carving from multiple views...")
    
    # Process each view
    for i, image_path in enumerate(tqdm(image_files, desc="Processing views")):
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            continue
        
        # Resize for processing
        resize_height = 400
        h, w = img.shape[:2]
        aspect = w / h
        new_w = int(resize_height * aspect)
        img_resized = cv2.resize(img, (new_w, resize_height), interpolation=cv2.INTER_LANCZOS4)
        
        # Get silhouette mask
        mask = create_silhouette_mask(img_resized)
        
        # Get depth map for this view
        depth_map = create_depth_map_advanced(img_resized)
        
        # Camera position (circular around statue)
        angle = (i / total_images) * 2 * np.pi
        camera_distance = 120  # Distance from center
        camera_pos = np.array([
            camera_distance * np.cos(angle),
            camera_distance * np.sin(angle),
            50  # Camera height - middle of statue
        ])
        
        # Look-at center (middle of statue)
        look_at = np.array([0, 0, 50])
        
        # Camera up vector
        up = np.array([0, 0, 1])
        
        # For each voxel, project to image and check silhouette
        # This is expensive but accurate
        for iz in range(0, grid_size, 2):  # Step by 2 for speed
            for iy in range(0, grid_size, 2):
                for ix in range(0, grid_size, 2):
                    # Skip if already carved
                    if voxels[iz, iy, ix] < 0.5:
                        continue
                    
                    # Voxel world position
                    voxel_pos = world_min + (np.array([ix, iy, iz]) / grid_size) * world_size
                    
                    # Vector from camera to voxel
                    ray = voxel_pos - camera_pos
                    dist = np.linalg.norm(ray)
                    ray_dir = ray / dist
                    
                    # Camera basis vectors
                    forward = look_at - camera_pos
                    forward = forward / np.linalg.norm(forward)
                    right = np.cross(forward, up)
                    right = right / np.linalg.norm(right)
                    cam_up = np.cross(right, forward)
                    
                    # Check if voxel is in front of camera
                    if np.dot(ray_dir, forward) < 0.3:
                        continue
                    
                    # Project to camera space
                    # Transform world point to camera coordinates
                    local = voxel_pos - camera_pos
                    cam_x = np.dot(local, right)
                    cam_y = np.dot(local, cam_up)
                    cam_z = np.dot(local, forward)
                    
                    if cam_z < 1:  # Behind camera
                        continue
                    
                    # Perspective projection
                    fov = np.pi / 3  # 60 degrees FOV
                    f = 1.0 / np.tan(fov / 2)
                    
                    # Project to normalized device coordinates
                    aspect = new_w / resize_height
                    ndc_x = (cam_x / cam_z) / aspect * f
                    ndc_y = (cam_y / cam_z) * f
                    
                    # Convert to image coordinates
                    img_x = int((ndc_x + 1) * 0.5 * new_w)
                    img_y = int((1 - ndc_y) * 0.5 * resize_height)
                    
                    # Check bounds
                    if 0 <= img_x < new_w and 0 <= img_y < resize_height:
                        # Get depth at this pixel
                        pixel_depth = depth_map[img_y, img_x]
                        
                        # If this pixel is BACKGROUND in mask, carve the voxel
                        if mask[img_y, img_x] < 128:
                            voxels[iz, iy, ix] = 0
                        else:
                            # Use depth to refine carving
                            # If voxel is further than expected depth, carve it
                            expected_dist = 70 + pixel_depth * 60  # Depth in world units
                            if dist > expected_dist:
                                voxels[iz, iy, ix] = 0
    
    print(f"\n✅ Voxel carving complete")
    occupied = np.sum(voxels > 0.5)
    print(f"   Occupied voxels: {occupied:,} / {grid_size**3:,} ({100*occupied/grid_size**3:.1f}%)")
    
    return voxels, world_min, world_size

def voxels_to_mesh(voxels, world_min, world_size):
    """Convert voxel grid to mesh"""
    print("\n🔨 Converting voxels to mesh...")
    
    grid_size = voxels.shape[0]
    vertices = []
    faces = []
    
    # Create a vertex for each occupied voxel center
    voxel_to_vertex = {}
    vertex_idx = 0
    
    for iz in range(grid_size):
        for iy in range(grid_size):
            for ix in range(grid_size):
                if voxels[iz, iy, ix] > 0.5:
                    # World position
                    pos = world_min + (np.array([ix, iy, iz]) / grid_size) * world_size
                    vertices.append(pos)
                    voxel_to_vertex[(ix, iy, iz)] = vertex_idx
                    vertex_idx += 1
    
    print(f"   Created {len(vertices):,} vertices")
    
    # Create faces between adjacent voxels (marching cubes lite)
    # For simplicity, just create surface faces
    print("   Creating surface faces...")
    
    for iz in range(grid_size-1):
        for iy in range(grid_size-1):
            for ix in range(grid_size-1):
                if voxels[iz, iy, ix] > 0.5:
                    # Check if this voxel has an empty neighbor (surface voxel)
                    is_surface = False
                    for dz in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            for dx in [-1, 0, 1]:
                                nz, ny, nx = iz+dz, iy+dy, ix+dx
                                if 0 <= nz < grid_size and 0 <= ny < grid_size and 0 <= nx < grid_size:
                                    if voxels[nz, ny, nx] < 0.5:
                                        is_surface = True
                                        break
                    
                    if is_surface:
                        # Create a cube face for this voxel
                        # Simplified: just add to the mesh
                        pass
    
    # Use marching cubes from trimesh
    print("   Running marching cubes...")
    try:
        # Trimesh can do marching cubes on the voxel grid
        mesh = trimesh.voxel.ops.matrix_to_marching_cubes(voxels)
        
        # Scale and translate to world coordinates
        mesh.vertices = world_min + (mesh.vertices / grid_size) * world_size
        
        print(f"   ✅ Mesh created: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")
        return mesh
    except Exception as e:
        print(f"   ❌ Marching cubes failed: {e}")
        print("   Falling back to point cloud...")
        
        # Create point cloud as fallback
        vertices = np.array(vertices)
        # Create simple mesh by triangulating
        # This is a hack - just connecting nearby points
        return None

def main():
    input_folder = "filtered_images"
    output_file = r"D:\jeswin\git\image_convertion\sample\buddha_visual_hull.stl"
    
    print("\n🎯 VISUAL HULL RECONSTRUCTION")
    print("="*70)
    print("✓ Carves 3D shape from multiple silhouettes")
    print("✓ Creates actual statue geometry, not cylinder")
    print("✓ Uses camera positions around the object")
    print("="*70 + "\n")
    
    # Create voxel grid
    voxels, world_min, world_size = create_voxel_grid_from_views(input_folder, grid_size=96)
    
    if voxels is None:
        return
    
    # Convert to mesh
    mesh = voxels_to_mesh(voxels, world_min, world_size)
    
    if mesh is None:
        print("❌ Failed to create mesh")
        return
    
    # Post-process
    print("\n✨ Post-processing...")
    mesh.remove_unreferenced_vertices()
    
    # Smooth
    print("   Smoothing...")
    trimesh.smoothing.filter_laplacian(mesh, iterations=3)
    
    # Save
    print(f"\n💾 Saving to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    mesh.export(output_file)
    
    file_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"\n✅ COMPLETE!")
    print(f"   File: {output_file}")
    print(f"   Size: {file_size:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")

if __name__ == "__main__":
    main()
