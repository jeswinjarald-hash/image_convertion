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


def calculate_optimal_offset(image, padding_factor=0.8):
    """
    Calculate the optimal offset (radius) based on the object's width in the image.
    Returns half the width of the non-zero pixels.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Threshold to find the object
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    
    # Find bounding rect of non-zero points
    points = cv2.findNonZero(thresh)
    if points is None:
        return 100 # Default fallback
        
    x, y, w, h = cv2.boundingRect(points)
    
    # The offset should be half the width (radius)
    # padding_factor controls how "tight" the box is. < 1.0 means tighter.
    return (w / 2) * padding_factor


def create_mesh_from_view(image, depth_map, view_type='front', max_depth=100, offset=None, model_height=None):
    """Create mesh using properly aligned Cylindrical Projection for sides"""
    h, w = depth_map.shape
    
    # Default offset if not provided
    if offset is None:
        offset = w * 0.25
        
    # Use provided model_height for caps, or default to current image height if side view
    if model_height is None:
        model_height = h
        
    print(f"   Creating mesh: {w}x{h}, Radius: {offset:.1f}, Relief: {max_depth}, H_model: {model_height}")
    
    vertices = []
    colors = []
    
    # Pre-calculate constants
    # Cylindrical coverage per view (90 degrees = PI/2)
    angle_fov = np.pi / 2
    
    for y in range(h):
        for x in range(w):
            if depth_map[y, x] < 0.05:
                continue
                
            # Normalized coords
            nx = (x / w) - 0.5 # -0.5 to 0.5
            ny = (y / h) - 0.5 # -0.5 to 0.5
            
            d = depth_map[y, x] * max_depth
            radius = offset + d
            
            px, py, pz = 0, 0, 0
            
            # CYLINDRICAL PROJECTION for Side Views
            if view_type in ['front', 'back', 'left', 'right']:
                # Map nx to angle
                # Front (0 deg) -> [ -45, +45 ]
                theta_local = nx * angle_fov 
                
                # Base rotation depending on view
                base_angle = 0
                if view_type == 'front':
                    base_angle = 0
                elif view_type == 'right':
                    base_angle = np.pi / 2
                elif view_type == 'back':
                    base_angle = np.pi
                elif view_type == 'left':
                    base_angle = -np.pi / 2
                
                theta = base_angle + theta_local
                
                px = radius * np.sin(theta)
                pz = radius * np.cos(theta)
                py = (0.5 - ny) * h # Vertical Up (using this image's H)
                
            # PLANAR PROJECTION for Top/Bottom (Caps) -> Now Domed!
            elif view_type == 'top':
                 # Top Dome
                 px = nx * w * 1.4
                 pz = ny * h * 1.4 # Use this image's H for Z-depth
                 
                 # Calculate distance from center (0 to 0.5 approx)
                 dist = np.sqrt(nx**2 + ny**2) * 2.0 
                 
                 dome_height = w * 0.4 # INCREASED DOME HEIGHT (Curver!)
                 
                 # Base Height: Use GLOBAL MODEL HEIGHT / 2
                 base_y = model_height / 2
                 
                 # py = base_y + relief + dome
                 py = base_y + d + (dome_height * (1 - dist**2))
                 
            else: # bottom
                px = nx * w * 1.4
                pz = -ny * h * 1.4 
                
                dist = np.sqrt(nx**2 + ny**2) * 2.0
                dome_height = w * 0.4
                
                base_y = -model_height / 2
                
                # Bottom Dome (bulges down)
                py = base_y - d - (dome_height * (1 - dist**2))
            
            vertices.append([px, py, pz])
            b, g, r = image[y, x]
            colors.append([r/255.0, g/255.0, b/255.0, 1.0])

    vertices = np.array(vertices, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)

    # Faces generation
    # Since we are skipping pixels, we need a robust way to generate faces.
    # But simple grid assumption fails if points are missing.
    # However, create_faces implies we have dense grid.
    # If we skip, we can't use simple grid indexing easily without re-mapping.
    # To save time and complexity, let's revert the "skip" logic but mask opacity/depth = 0
    # OR, just process ALL pixels and let them be at radius=offset (d=0).
    
    # RE-DO Loop without skipping, to ensure mesh integrity for now
    vertices = []
    colors = []
    
    for y in range(h):
        for x in range(w):
            nx = (x / w) - 0.5 
            ny = (y / h) - 0.5 
            d = depth_map[y, x] * max_depth
            radius = offset + d
            
            if view_type in ['front', 'back', 'left', 'right']:
                theta_local = nx * angle_fov
                base_angle = 0
                if view_type == 'front': base_angle = 0
                elif view_type == 'right': base_angle = np.pi/2
                elif view_type == 'back': base_angle = np.pi
                elif view_type == 'left': base_angle = -np.pi/2
                
                theta = base_angle + theta_local
                px = radius * np.sin(theta)
                pz = radius * np.cos(theta)
                py = (0.5 - ny) * h
                
            elif view_type == 'top':
                px = nx * w * 1.5 # Scale to ensure overlap
                pz = ny * h * 1.5
                py = (h/2) + d
            else: # bottom
                px = nx * w * 1.5
                pz = -ny * h * 1.5
                py = (-h/2) - d
                
            vertices.append([px, py, pz])
            b, g, r = image[y, x]
            colors.append([r/255.0, g/255.0, b/255.0, 1.0])

    vertices = np.array(vertices, dtype=np.float32)
    colors = np.array(colors, dtype=np.float32)
    
    faces = []
    for y in range(h-1):
        for x in range(w-1):
            if depth_map[y,x] > 0.01: # Threshold for faces
                idx = y * w + x
                faces.append([idx, idx + 1, idx + w])
                faces.append([idx + 1, idx + w + 1, idx + w])
    
    faces = np.array(faces, dtype=np.int32)
    
    return vertices, faces, colors


def average_images(image_paths):
    """Average multiple images from the same view"""
    if not image_paths:
        return None
    
    # Read first image to get dimensions
    first_img = cv2.imread(image_paths[0])
    if first_img is None:
        return None
    
    # Initialize accumulator
    avg_img = first_img.astype(np.float32)
    
    # Add remaining images
    for img_path in image_paths[1:]:
        img = cv2.imread(img_path)
        if img is not None and img.shape == first_img.shape:
            avg_img += img.astype(np.float32)
    
    # Average
    avg_img = (avg_img / len(image_paths)).astype(np.uint8)
    return avg_img


def process_view_folder(folder_path, view_type, resize_width=400, forced_offset=None, model_height=None):
    """Process all images from a view folder"""
    if not os.path.exists(folder_path):
        print(f"   ⚠️  Folder not found: {folder_path}")
        return None
    
    # Get all images
    image_files = sorted(glob(os.path.join(folder_path, "*.png")))
    image_files.extend(sorted(glob(os.path.join(folder_path, "*.jpg"))))
    
    if not image_files:
        print(f"   ⚠️  No images found in {folder_path}")
        return None
    
    print(f"   Found {len(image_files)} images")
    
    # Average all images for better quality
    print(f"   Averaging {len(image_files)} images...")
    image = average_images(image_files)
    
    if image is None:
        return None
    
    # Resize
    h, w = image.shape[:2]
    aspect = h / w
    new_w = resize_width
    new_h = int(new_w * aspect)
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    print(f"   Resized to: {new_w}x{new_h}")
    
    # Return JUST dimensions if looking for reference
    if view_type == 'CHECK_DIMENSIONS':
        offset = calculate_optimal_offset(image)
        return {'h': new_h, 'w': new_w, 'offset': offset}
    
    # Calculate optimal offset if not forced
    if forced_offset is not None:
        offset = forced_offset
    else:
        # Auto-calculate
        print("   Calculating optimal box size...")
        offset = calculate_optimal_offset(image)
        # Enforce minimum offset to prevent overlap if calc fails
        offset = max(offset, new_w * 0.1) 
        
    print(f"   Calculated Offset (Radius): {offset:.1f} px")

    # Create depth map
    print(f"   Creating depth map...")
    depth_map = create_depth_map_advanced(image)
    
    # Create mesh
    # Use a fraction of offset for relief depth to avoid spikiness
    max_relief = offset * 0.8 # Slightly less aggressive relief for cylindrical
    print(f"   Creating mesh (Relief: {max_relief:.1f})...")
    
    # Slightly REDUCE radius for tighter fit (since cylindrical bulges out)
    tight_radius = offset * 0.7 
    vertices, faces, colors = create_mesh_from_view(image, depth_map, view_type, max_depth=max_relief, offset=tight_radius, model_height=model_height)
    print(f"   ✅ Created: {len(vertices):,} vertices, {len(faces):,} faces")
    
    return (vertices, faces, colors)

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

def process_all_views_to_stl(base_folder, output_path, resize_width=400):
    """Process all view folders and create combined STL"""
    print("="*70)
    print("🎨 MULTI-VIEW 3D RECONSTRUCTION FROM SEPARATE FOLDERS")
    print("="*70)
    
    # Define view folders and their types
    view_folders = {
        'front': os.path.join(base_folder, 'front-front view'),
        'back': os.path.join(base_folder, 'back-back view'),
        'left': os.path.join(base_folder, 'left-left view'),
        'right': os.path.join(base_folder, 'right-right view'),
        'top': os.path.join(base_folder, 'top-rop view')
    }
    
    # 1. First, process 'front' view specifically to establish GLOBAL DIMENSIONS
    print("\n📏 ESTABLISHING GLOBAL DIMENSIONS from Front View...")
    front_info = process_view_folder(view_folders['front'], 'CHECK_DIMENSIONS', resize_width)
    
    global_model_height = 400 # Default fallback
    global_offset = 100
    
    if front_info:
        global_model_height = front_info['h']
        global_offset = front_info['offset']
        print(f"   ✅ Global Height: {global_model_height}")
        print(f"   ✅ Global Ref Radius: {global_offset:.1f}")
    else:
        print("   ⚠️  Could not read Front view, using defaults.")

    meshes_data = []
    processed_views = []
    
    # Process each view
    for view_type, folder_path in view_folders.items():
        print(f"\n{'='*70}")
        print(f"📂 Processing {view_type.upper()} view")
        print(f"   Folder: {folder_path}")
        print(f"{'='*70}")
        
        # Pass the global_offset to ensure all views use SAME scale/cylinder size
        # Pass global_model_height for Top/Bottom placement
        mesh_data = process_view_folder(folder_path, view_type, resize_width, forced_offset=global_offset, model_height=global_model_height)
        
        if mesh_data is not None:
            meshes_data.append(mesh_data)
            processed_views.append(view_type)
    
    if not meshes_data:
        print("\n❌ No views could be processed!")
        return None
    
    # Merge all views
    print(f"\n{'='*70}")
    print(f"🔗 MERGING {len(meshes_data)} VIEWS")
    print(f"{'='*70}")
    print(f"   Views: {', '.join(processed_views)}")
    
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
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)
    
    file_size = os.path.getsize(output_path) / 1024 / 1024
    
    print(f"\n{'='*70}")
    print("✅ COMPLETE!")
    print(f"{'='*70}")
    print(f"   File: {output_path}")
    print(f"   Size: {file_size:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")
    print(f"   Views merged: {', '.join(processed_views)}")
    print(f"{'='*70}")
    
    return mesh

def diagnose_folders(base_folder):
    """Diagnose what folders actually exist"""
    print("\n🔍 DIAGNOSING FOLDER STRUCTURE")
    print("="*70)
    print(f"Base folder: {base_folder}")
    print(f"Exists: {os.path.exists(base_folder)}")
    
    if not os.path.exists(base_folder):
        print("\n❌ Base folder doesn't exist!")
        return None
    
    print("\n📁 Contents of base folder:")
    try:
        items = os.listdir(base_folder)
        for item in sorted(items):
            full_path = os.path.join(base_folder, item)
            if os.path.isdir(full_path):
                print(f"   📂 {item}/")
            else:
                print(f"   📄 {item}")
        
        # Look for view folders - check both with "view" in name and simple names
        folder_map = {}
        view_keywords = ['front', 'back', 'left', 'right', 'top', 'bottom']
        
        for item in items:
            if not os.path.isdir(os.path.join(base_folder, item)):
                continue
                
            item_lower = item.lower()
            for keyword in view_keywords:
                if keyword in item_lower:
                    folder_map[keyword] = item
                    break
        
        if folder_map:
            print(f"\n✅ Found {len(folder_map)} view folders:")
            for view_type, folder_name in sorted(folder_map.items()):
                print(f"   • {view_type}: {folder_name}/")
            return folder_map
        else:
            print("\n⚠️  No view folders found")
            return None
            
    except Exception as e:
        print(f"\n❌ Error reading folder: {e}")
        return None

if __name__ == "__main__":
    # Configuration
    base_folder = r"D:\jeswin\git\image_convertion\renamed_images"
    output_path = r"D:\jeswin\git\image_convertion\sample\multiview_stl\buddha_complete_360.stl"
    
    print("\n🎯 COMPLETE 360° 3D MODEL GENERATOR")
    print("="*70)
    
    # First, diagnose the folder structure
    folder_map = diagnose_folders(base_folder)
    
    if not folder_map:
        print("\n❌ Could not find view folders. Please check:")
        print("   1. Base folder path is correct")
        print("   2. View folders exist inside the base folder")
        print("   3. Folder names contain keywords like 'front', 'back', etc.")
    else:
        print("\n⚙️  Configuration:")
        print(f"   • Input folder: {base_folder}")
        print(f"   • Found views: {', '.join(folder_map.keys())}")
        print("   • Resolution: 400px per view (balanced quality)")
        print("   • Output: Single merged STL with 360° coverage")
        print("\n" + "="*70)
        
        # Update view_folders in process function
        print("\n🚀 Starting processing...")
        
        # Modify the view folders based on what we found
        view_folders_actual = {
            view_type: os.path.join(base_folder, folder_name)
            for view_type, folder_name in folder_map.items()
        }
        
        # Process with actual folder names
        print("="*70)
        print("🎨 MULTI-VIEW 3D RECONSTRUCTION FROM SEPARATE FOLDERS")
        print("="*70)
        
        meshes_data = []
        processed_views = []
        
        # Process each view
        for view_type, folder_path in view_folders_actual.items():
            print(f"\n{'='*70}")
            print(f"📂 Processing {view_type.upper()} view")
            print(f"   Folder: {folder_path}")
            print(f"{'='*70}")
            
            mesh_data = process_view_folder(folder_path, view_type, resize_width=400)
            
            if mesh_data is not None:
                meshes_data.append(mesh_data)
                processed_views.append(view_type)
        
        if not meshes_data:
            print("\n❌ No views could be processed!")
        else:
            # Merge all views
            print(f"\n{'='*70}")
            print(f"🔗 MERGING {len(meshes_data)} VIEWS")
            print(f"{'='*70}")
            print(f"   Views: {', '.join(processed_views)}")
            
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
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            mesh.export(output_path)
            
            file_size = os.path.getsize(output_path) / 1024 / 1024
            
            print(f"\n{'='*70}")
            print("✅ COMPLETE!")
            print(f"{'='*70}")
            print(f"   File: {output_path}")
            print(f"   Size: {file_size:.2f} MB")
            print(f"   Vertices: {len(mesh.vertices):,}")
            print(f"   Faces: {len(mesh.faces):,}")
            print(f"   Views merged: {', '.join(processed_views)}")
            print(f"{'='*70}")
            
            print("\n🎉 Your complete 360° Buddha model is ready!")
            print("\n💡 This model includes:")
            for view in processed_views:
                print(f"   ✓ {view.capitalize()} view")
            print("\n📂 Open in your favorite 3D viewer!")
            print("   • Windows 3D Viewer")
            print("   • MeshLab")
            print("   • Blender")
            