import cv2
import numpy as np
import trimesh
import os
from glob import glob
from tqdm import tqdm

def create_depth_map_advanced(image):
    """Create high-quality depth map - SAME AS INDIVIDUAL STLs"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(smooth)
    
    # Invert: brighter = closer (foreground)
    depth_base = 255 - enhanced
    depth_base = depth_base.astype(np.float32) / 255.0
    
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    gradient = gradient / (gradient.max() + 1e-5)
    
    edges = cv2.Canny(gray, 50, 150)
    edges = edges.astype(np.float32) / 255.0
    
    depth = 0.75 * depth_base + 0.15 * (1 - gradient) + 0.10 * edges
    depth = cv2.bilateralFilter((depth * 255).astype(np.uint8), 5, 50, 50).astype(np.float32) / 255.0
    depth = np.power(depth, 0.8)
    
    return depth

def create_curved_relief(image, depth_map, angle_center_deg, angle_width_deg, radius=50, depth_scale=30):
    """
    Create a curved relief segment - like the individual STLs but curved into a cylinder segment
    
    Args:
        image: Source image
        depth_map: Depth map (same as individual STLs)
        angle_center_deg: Center angle of this segment
        angle_width_deg: Angular width this segment covers
        radius: Base cylinder radius
        depth_scale: How much depth extrusion
    """
    h, w = depth_map.shape
    vertices = []
    colors = []
    
    print(f"   Creating curved segment at {angle_center_deg:.1f}° (±{angle_width_deg/2:.1f}°)")
    
    # For each pixel, map it to a curved surface
    for y in range(h):
        # Height (Z axis)
        z = ((h - 1 - y) / h) * 100.0  # 0 to 100
        
        for x in range(w):
            # Map X position to angle
            # x=0 -> left edge, x=w-1 -> right edge
            x_normalized = x / (w - 1)  # 0.0 to 1.0
            
            # Angle spans from -angle_width/2 to +angle_width/2
            angle_offset = (x_normalized - 0.5) * angle_width_deg
            current_angle = angle_center_deg + angle_offset
            theta = np.radians(current_angle)
            
            # Radius: base + depth
            d = depth_map[y, x]
            r = radius + (d * depth_scale)
            
            # Convert to Cartesian
            px = r * np.cos(theta)
            py = r * np.sin(theta)
            pz = z
            
            vertices.append([px, py, pz])
            
            # Color
            b, g, blue = image[y, x]
            colors.append([blue/255.0, g/255.0, b/255.0, 1.0])
    
    vertices = np.array(vertices, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)
    
    # Create faces (quads as triangles)
    faces = []
    for y in range(h-1):
        for x in range(w-1):
            idx = y * w + x
            # Two triangles per quad
            faces.append([idx, idx + 1, idx + w])
            faces.append([idx + 1, idx + w + 1, idx + w])
    
    faces = np.array(faces, dtype=np.int32)
    
    return vertices, faces, colors

def assemble_cylindrical_model(image_folder, output_path):
    print("="*70)
    print("🔨 CYLINDRICAL ASSEMBLY - Using Working Individual STL Method")
    print("="*70)
    
    # Get all images
    image_files = sorted(glob(os.path.join(image_folder, "*.png")))
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ No images found!")
        return
    
    print(f"\n📂 Found {total_images} images")
    print(f"🎯 Each image becomes a curved segment, assembled in 360° circle")
    
    # Calculate angular spacing
    angle_per_image = 360.0 / total_images
    
    # We'll give each image a slightly wider FOV to ensure overlap
    segment_fov = angle_per_image * 1.2  # 20% overlap
    
    print(f"📐 Angle per image: {angle_per_image:.2f}°")
    print(f"📐 Segment FOV: {segment_fov:.2f}° (with overlap)")
    
    all_vertices = []
    all_faces = []
    all_colors = []
    vertex_offset = 0
    
    # Process each image
    for i, image_path in enumerate(tqdm(image_files, desc="Building segments")):
        # Load
        img = cv2.imread(image_path)
        if img is None:
            print(f"   ⚠️ Failed to load {image_path}")
            continue
        
        # Resize for quality
        resize_width = 300
        h, w = img.shape[:2]
        aspect = h / w
        new_h = int(resize_width * aspect)
        img_resized = cv2.resize(img, (resize_width, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Create depth map (SAME AS INDIVIDUAL STLs - which work!)
        depth = create_depth_map_advanced(img_resized)
        
        # Calculate center angle for this image
        center_angle = i * angle_per_image
        
        # Create curved segment
        verts, faces, cols = create_curved_relief(
            img_resized, 
            depth, 
            center_angle, 
            segment_fov,
            radius=50,
            depth_scale=25
        )
        
        # Add to global mesh
        all_vertices.append(verts)
        all_faces.append(faces + vertex_offset)
        all_colors.append(cols)
        
        vertex_offset += len(verts)
    
    # Merge all segments
    print("\n🔗 Merging all segments...")
    merged_vertices = np.vstack(all_vertices)
    merged_faces = np.vstack(all_faces)
    merged_colors = np.vstack(all_colors)
    
    print(f"   Total vertices: {len(merged_vertices):,}")
    print(f"   Total faces: {len(merged_faces):,}")
    
    # Create mesh
    print("💾 Creating final mesh...")
    mesh = trimesh.Trimesh(
        vertices=merged_vertices,
        faces=merged_faces,
        vertex_colors=merged_colors
    )
    
    # Clean up
    print("✨ Cleaning up mesh...")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    
    # Center
    mesh.vertices -= mesh.vertices.mean(axis=0)
    
    # Save
    print(f"\n💾 Saving to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)
    
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"\n✅ COMPLETE!")
    print(f"   File: {output_path}")
    print(f"   Size: {file_size:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")
    
    return mesh

if __name__ == "__main__":
    input_folder = "filtered_images"
    output_file = r"D:\jeswin\git\image_convertion\sample\buddha_cylindrical_assembly.stl"
    
    print("\n🎯 ASSEMBLY METHOD")
    print("="*70)
    print("✓ Uses the SAME depth mapping as individual STLs (which work!)")
    print("✓ Curves each relief into a cylindrical segment")
    print("✓ Assembles them in a 360° circle with overlap")
    print("="*70 + "\n")
    
    assemble_cylindrical_model(input_folder, output_file)
