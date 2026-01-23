import cv2
import numpy as np
import trimesh
import os
from tqdm import tqdm

def create_depth_map_advanced(image):
    """Create high-quality depth map with enhanced detail preservation"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply bilateral filter to smooth while preserving edges
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(smooth)
    
    # Invert so brighter areas are closer (foreground)
    depth_base = 255 - enhanced
    depth_base = depth_base.astype(np.float32) / 255.0
    
    # Calculate gradients for edge detection
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    gradient = gradient / (gradient.max() + 1e-5)
    
    # Edge detection for detail enhancement
    edges = cv2.Canny(gray, 50, 150)
    edges = edges.astype(np.float32) / 255.0
    
    # Combine depth components
    # More weight on intensity, less on gradient, add edge detail
    depth = (0.75 * depth_base + 
             0.15 * (1 - gradient) + 
             0.10 * edges)
    
    # Smooth the depth map while preserving details
    depth = cv2.bilateralFilter((depth * 255).astype(np.uint8), 5, 50, 50).astype(np.float32) / 255.0
    
    # Apply power curve to enhance depth perception
    depth = np.power(depth, 0.8)
    
    return depth

def depth_to_mesh(image, depth_map, depth_scale=50, smooth_iterations=2):
    """Convert depth map to 3D mesh"""
    print("🔨 Creating 3D mesh from depth map...")
    
    h, w = depth_map.shape
    
    # Create vertices
    print(f"   Generating {h}x{w} = {h*w:,} vertices...")
    vertices = []
    colors = []
    
    for y in range(h):
        for x in range(w):
            # Z coordinate from depth map (scaled)
            z = depth_map[y, x] * depth_scale
            vertices.append([x, y, z])
            
            # Get color from original image
            b, g, r = image[y, x]
            colors.append([r/255.0, g/255.0, b/255.0, 1.0])
    
    vertices = np.array(vertices, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)
    
    # Create faces (triangles connecting vertices)
    print("   Generating triangle faces...")
    faces = []
    for y in range(h-1):
        for x in range(w-1):
            # Current vertex index
            idx = y * w + x
            
            # Create two triangles for each quad
            # Triangle 1: top-left, top-right, bottom-left
            faces.append([idx, idx + 1, idx + w])
            # Triangle 2: top-right, bottom-right, bottom-left
            faces.append([idx + 1, idx + w + 1, idx + w])
    
    faces = np.array(faces, dtype=np.int32)
    
    print(f"   ✅ Created mesh: {len(vertices):,} vertices, {len(faces):,} faces")
    
    # Create trimesh object
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)
    
    # Smooth the mesh
    if smooth_iterations > 0:
        print(f"   Smoothing mesh ({smooth_iterations} iterations)...")
        trimesh.smoothing.filter_laplacian(mesh, iterations=smooth_iterations)
    
    # Center the mesh
    mesh.vertices -= mesh.vertices.mean(axis=0)
    
    return mesh

def create_relief_mesh(image, depth_map, base_thickness=10, max_height=100):
    """Create a high-quality relief mesh with proper base and depth"""
    print("🎨 Creating HIGH-QUALITY relief mesh...")
    
    h, w = depth_map.shape
    
    # Front surface vertices (with depth)
    front_vertices = []
    colors = []
    
    for y in range(h):
        for x in range(w):
            z = depth_map[y, x] * max_height + base_thickness
            front_vertices.append([x, y, z])
            b, g, r = image[y, x]
            colors.append([r/255.0, g/255.0, b/255.0, 1.0])
    
    front_vertices = np.array(front_vertices, dtype=np.float32)
    
    # Back surface vertices (flat base)
    back_vertices = front_vertices.copy()
    back_vertices[:, 2] = 0  # Set Z to 0 for flat back
    
    # Combine front and back vertices
    all_vertices = np.vstack([front_vertices, back_vertices])
    
    # Extend colors for back vertices
    all_colors = np.vstack([colors, colors])
    
    print(f"   Total vertices: {len(all_vertices):,}")
    
    # Create faces
    faces = []
    num_front = len(front_vertices)
    
    # Front faces
    print("   Creating front surface...")
    for y in range(h-1):
        for x in range(w-1):
            idx = y * w + x
            faces.append([idx, idx + 1, idx + w])
            faces.append([idx + 1, idx + w + 1, idx + w])
    
    # Back faces (reversed winding for proper normals)
    print("   Creating back surface...")
    for y in range(h-1):
        for x in range(w-1):
            idx = num_front + y * w + x
            faces.append([idx, idx + w, idx + 1])
            faces.append([idx + 1, idx + w, idx + w + 1])
    
    # Side faces (edges)
    print("   Creating side walls...")
    # Left edge
    for y in range(h-1):
        front_idx = y * w
        back_idx = num_front + front_idx
        faces.append([front_idx, back_idx, front_idx + w])
        faces.append([back_idx, back_idx + w, front_idx + w])
    
    # Right edge
    for y in range(h-1):
        front_idx = y * w + (w-1)
        back_idx = num_front + front_idx
        faces.append([front_idx, front_idx + w, back_idx])
        faces.append([back_idx, front_idx + w, back_idx + w])
    
    # Top edge
    for x in range(w-1):
        front_idx = x
        back_idx = num_front + front_idx
        faces.append([front_idx, front_idx + 1, back_idx])
        faces.append([back_idx, front_idx + 1, back_idx + 1])
    
    # Bottom edge
    for x in range(w-1):
        front_idx = (h-1) * w + x
        back_idx = num_front + front_idx
        faces.append([front_idx, back_idx, front_idx + 1])
        faces.append([back_idx, back_idx + 1, front_idx + 1])
    
    faces = np.array(faces, dtype=np.int32)
    
    print(f"   ✅ Created relief mesh: {len(all_vertices):,} vertices, {len(faces):,} faces")
    
    # Create trimesh object
    mesh = trimesh.Trimesh(vertices=all_vertices, faces=faces, vertex_colors=all_colors)
    
    # Center the mesh
    mesh.vertices -= mesh.vertices.mean(axis=0)
    
    return mesh

def process_image_to_stl(image_path, output_path, relief=True, resize_width=400):
    """Main function to convert image to STL - HIGH QUALITY"""
    print("="*70)
    print(f"📸 Processing: {os.path.basename(image_path)}")
    print("="*70)
    
    # Load image
    print("📂 Loading image...")
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return None
    
    # Resize for HIGH QUALITY processing
    h, w = image.shape[:2]
    aspect = h / w
    new_w = resize_width
    new_h = int(new_w * aspect)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    print(f"   High-quality resize to: {new_w}x{new_h}")
    
    # Create depth map with ADVANCED algorithm
    print("🌊 Creating high-quality depth map...")
    depth_map = create_depth_map_advanced(image)
    
    # Create mesh with HIGH QUALITY settings
    if relief:
        mesh = create_relief_mesh(image, depth_map, base_thickness=10, max_height=100)
    else:
        mesh = depth_to_mesh(image, depth_map, depth_scale=100, smooth_iterations=3)
    
    # Export to STL
    print(f"💾 Exporting to STL...")
    mesh.export(output_path)
    
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"✅ Saved: {output_path}")
    print(f"   File size: {file_size:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")
    
    return mesh

if __name__ == "__main__":
    # Configuration
    input_folder = "filtered_images"
    output_folder = r"D:\jeswin\git\image_convertion\sample"
    os.makedirs(output_folder, exist_ok=True)
    
    # Get all images
    image_files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"\n🎯 Found {len(image_files)} images")
    print(f"📁 Output folder: {output_folder}")
    print(f"\n⚙️  HIGH QUALITY Settings:")
    print(f"   • Relief mode: ON (creates detailed 3D relief)")
    print(f"   • Resolution: 400 pixels wide (HIGH DETAIL)")
    print(f"   • Depth scale: 100 units (DEEP relief)")
    print(f"   • Enhanced depth mapping with edge detection")
    print(f"   • CLAHE contrast enhancement")
    print("\n" + "="*70)
    
    # Process all images
    print(f"\n🚀 Starting batch processing of {len(image_files)} images...")
    
    for i, image_file in enumerate(tqdm(image_files)):
        input_path = os.path.join(input_folder, image_file)
        # Keep original name but change extension
        output_name = os.path.splitext(image_file)[0] + ".stl"
        output_path = os.path.join(output_folder, output_name)
        
        print(f"\n[{i+1}/{len(image_files)}] Processing {image_file}...")
        
        try:
            mesh = process_image_to_stl(input_path, output_path, relief=True, resize_width=400)
        except Exception as e:
            print(f"❌ Error processing {image_file}: {e}")
            continue

    print("\n" + "="*70)
    print("🎉 BATCH PROCESSING COMPLETE!")
    print("="*70)
    print(f"\n📂 STL files saved to: {output_folder}")
    print("\n💡 You can now:")
    print("   1. Open them in any 3D viewer")
    print("   2. 3D print them")
    print("   3. Import into 3D modeling software")
