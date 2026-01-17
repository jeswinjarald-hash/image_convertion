import cv2
import numpy as np
import trimesh
import os
from glob import glob

def create_depth_map_advanced(image):
    """Create high-quality depth map"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(smooth)
    depth_base = 255 - enhanced
    depth_base = depth_base.astype(np.float32) / 255.0
    
    # Edge detection for detail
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

def create_mesh_from_view(image, depth_map, view_type='front', max_height=150):
    """Create mesh from a single view"""
    h, w = depth_map.shape
    vertices = []
    colors = []
    
    print(f"   Creating {view_type} view mesh: {w}x{h}")
    
    for y in range(h):
        for x in range(w):
            if view_type == 'front':
                # Front view: X=horizontal, Y=depth, Z=vertical
                px = x - w/2
                py = depth_map[y, x] * max_height
                pz = (h - y) - h/2
            elif view_type == 'top':
                # Top view: X=horizontal, Y=vertical, Z=depth (flipped)
                px = x - w/2
                py = (h - y) - h/2
                pz = depth_map[y, x] * max_height
            else:  # side
                # Side view: X=depth, Y=horizontal, Z=vertical
                px = depth_map[y, x] * max_height
                py = x - w/2
                pz = (h - y) - h/2
            
            vertices.append([px, py, pz])
            b, g, r = image[y, x]
            colors.append([r/255.0, g/255.0, b/255.0, 1.0])
    
    vertices = np.array(vertices, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)
    
    # Create faces
    faces = []
    for y in range(h-1):
        for x in range(w-1):
            idx = y * w + x
            faces.append([idx, idx + 1, idx + w])
            faces.append([idx + 1, idx + w + 1, idx + w])
    
    faces = np.array(faces, dtype=np.int32)
    
    return vertices, faces, colors

def merge_meshes(meshes_data):
    """Merge multiple mesh data into one"""
    all_vertices = []
    all_faces = []
    all_colors = []
    
    vertex_offset = 0
    
    for vertices, faces, colors in meshes_data:
        all_vertices.append(vertices)
        all_faces.append(faces + vertex_offset)
        all_colors.append(colors)
        vertex_offset += len(vertices)
    
    merged_vertices = np.vstack(all_vertices)
    merged_faces = np.vstack(all_faces)
    merged_colors = np.vstack(all_colors)
    
    return merged_vertices, merged_faces, merged_colors

def select_best_images(image_folder, num_images=39):
    """Let user select which images to use for different views"""
    image_files = sorted(glob(os.path.join(image_folder, "*.png")))[:num_images]
    
    print(f"\n📸 Found {len(image_files)} images")
    print("\nSelecting views:")
    print(f"   • Front view: Image #1 (00001._c.png)")
    print(f"   • Top view: Image #{len(image_files)//2} ({os.path.basename(image_files[len(image_files)//2])})")
    print(f"   • Side view: Image #{len(image_files)-1} ({os.path.basename(image_files[-1])})")
    
    return {
        'front': image_files[0],
        'top': image_files[len(image_files)//2],
        'side': image_files[-1]
    }

def process_multiview_to_stl(image_folder, output_path, resize_width=500, use_views=['front', 'top']):
    """Create STL from multiple views"""
    print("="*70)
    print("🎨 MULTI-VIEW 3D RECONSTRUCTION")
    print("="*70)
    
    # Select images for different views
    view_images = select_best_images(image_folder)
    
    meshes_data = []
    
    for view_type in use_views:
        if view_type not in view_images:
            continue
            
        image_path = view_images[view_type]
        print(f"\n📂 Loading {view_type.upper()} view: {os.path.basename(image_path)}")
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"   ❌ Failed to load {image_path}")
            continue
        
        # Resize
        h, w = image.shape[:2]
        aspect = h / w
        new_w = resize_width
        new_h = int(new_w * aspect)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        print(f"   Resized to: {new_w}x{new_h}")
        
        # Create depth map
        print(f"   🌊 Creating depth map...")
        depth_map = create_depth_map_advanced(image)
        
        # Create mesh for this view
        print(f"   🔨 Creating mesh...")
        vertices, faces, colors = create_mesh_from_view(image, depth_map, view_type)
        meshes_data.append((vertices, faces, colors))
        print(f"   ✅ Created: {len(vertices):,} vertices, {len(faces):,} faces")
    
    # Merge all views
    print(f"\n🔗 Merging {len(meshes_data)} views...")
    merged_vertices, merged_faces, merged_colors = merge_meshes(meshes_data)
    
    print(f"   Total vertices: {len(merged_vertices):,}")
    print(f"   Total faces: {len(merged_faces):,}")
    
    # Create trimesh object
    print("\n💾 Creating final mesh...")
    mesh = trimesh.Trimesh(
        vertices=merged_vertices,
        faces=merged_faces,
        vertex_colors=merged_colors
    )
    
    # Clean up
    print("   Cleaning mesh...")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    
    # Center the mesh
    mesh.vertices -= mesh.vertices.mean(axis=0)
    
    # Export
    print(f"\n💾 Exporting to STL...")
    mesh.export(output_path)
    
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"\n✅ COMPLETE!")
    print(f"   File: {output_path}")
    print(f"   Size: {file_size:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")
    print(f"   Views merged: {', '.join(use_views)}")
    
    return mesh

if __name__ == "__main__":
    input_folder = "filtered_images"
    output_path = "output/stl_models/buddha_multiview.stl"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print("\n🎯 MULTI-VIEW STL GENERATOR")
    print("="*70)
    print("\n⚙️  Configuration:")
    print("   • Input: 39 filtered images")
    print("   • Views: FRONT + TOP")
    print("   • Resolution: 500px (high quality)")
    print("   • Output: Single merged STL")
    print("\n" + "="*70)
    
    mesh = process_multiview_to_stl(
        input_folder, 
        output_path, 
        resize_width=500,
        use_views=['front', 'top']
    )
    
    print("\n" + "="*70)
    print("🎉 Your multi-view Buddha STL is ready!")
    print("="*70)
    print("\n💡 This combines:")
    print("   ✓ Front view (face details)")
    print("   ✓ Top view (head/crown details)")
    print("\n📂 Open in Windows 3D Viewer to see the result!")
