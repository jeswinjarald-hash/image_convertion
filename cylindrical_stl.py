import cv2
import numpy as np
import trimesh
import os
from glob import glob
from tqdm import tqdm

def create_depth_map_advanced(image):
    """Create high-quality depth map with inverted logic (Bright=Near, Dark=Far)"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Pre-processing
    # Bilateral filter to smooth noise but keep edges
    smooth = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(smooth)
    
    # In our images, lighter parts are the statue (foreground) and darker are shadow/background
    # So High Intensity = Near (Large Radius)
    # Low Intensity = Far (Small Radius)
    # We normalize this to 0.0-1.0 range where 1.0 is "closest"
    
    depth_val = enhanced.astype(np.float32) / 255.0
    
    # Edge sharpening
    edges = cv2.Canny(gray, 50, 150).astype(np.float32) / 255.0
    
    # Combine: Base depth + slight edge pop
    final_depth = depth_val + (edges * 0.05)
    
    # Clip
    final_depth = np.clip(final_depth, 0, 1.0)
    
    # Threshold to ignore background
    # Any very dark pixels are treated as "core/background"
    mask = final_depth > 0.15 
    
    return final_depth, mask

def process_cylindrical_reconstruction(image_folder, output_path):
    print("="*70)
    print("🔄 ADVANCED 360° CYLINDRICAL RECONSTRUCTION")
    print("="*70)
    
    # 1. Setup Global Cylindrical Map
    # Quality settings
    H_RES = 600      # Vertical resolution
    W_RES = 2000     # Circumference resolution (angles)
    BASE_RADIUS = 30 # Core radius (center of cylinder)
    MAX_RELIEF = 20  # How much the surface sticks out
    
    # The extraction grid: Angle vs Height -> Radius
    # Initialize with BASE_RADIUS (a smooth cylinder core)
    global_radius_map = np.full((H_RES, W_RES), BASE_RADIUS, dtype=np.float32)
    global_color_map = np.zeros((H_RES, W_RES, 3), dtype=np.float32)
    
    # Get images
    image_files = sorted(glob(os.path.join(image_folder, "*.png")))
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ No images found!")
        return
        
    print(f"\n📂 Found {total_images} images")
    print(f"🎯 Building seamless 360° surface map ({W_RES}x{H_RES})...")
    
    # 2. Process each image and "stamp" it onto the cylinder
    for i, image_path in enumerate(tqdm(image_files, desc="Processing views")):
        # Load
        img = cv2.imread(image_path)
        if img is None: continue
        
        # Resize to match vertical resolution
        h_img, w_img = img.shape[:2]
        aspect = w_img / h_img
        
        new_h = H_RES
        new_w = int(new_h * aspect)
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Get depth
        depth, mask = create_depth_map_advanced(img_resized)
        
        # Calculate angle for this view
        # We assume images are evenly distributed 0-360
        center_angle_deg = (i / total_images) * 360.0
        
        # Width of image in degrees (Field of View)
        # Assuming the object fills ~60 degrees of the view horizontally
        fov_deg = 60.0 
        
        # Map columns of image to global angles
        for col in range(new_w):
            # Calculate angle offset from center of image
            # 0 -> -30deg, w -> +30deg
            # REVERSED: If the camera moves CLOCKWISE around object, the object appears to rotate COUNTER-CLOCKWISE
            # So as index 'i' increases (0->39), we are moving around the circle.
            # We want to map the CENTER of the image to 'center_angle_deg'
            
            # Normal direction
            local_angle_pct = (col - new_w/2) / (new_w) # -0.5 to 0.5
            angle_offset = local_angle_pct * fov_deg
            
            # Global angle - INVERTED direction due to camera motion vs object surface
            # If images are 1,2,3... moving right, we map them right to left or vice versa
            current_angle = (center_angle_deg - angle_offset) % 360.0 # Changed + to -
            
            # Find column in global map
            global_col = int((current_angle / 360.0) * W_RES) % W_RES
            
            # We must handle the "edge" pixels of the image carefully
            # A simple blending function based on distance from center col
            # 1.0 at center, 0.0 at edges
            blend_weight = 1.0 - (2.0 * abs(local_angle_pct)) # Triangle shape weight
            
            for row in range(H_RES):
                if not mask[row, col]: continue # Skip background pixels
                
                # Calculate radius for this pixel
                # base + (depth_intensity * scalar)
                d_val = depth[row, col]
                
                # SMOOTHER DEPTH
                # Reduce the spike magnitude and smooth out noise
                r_val = BASE_RADIUS + (d_val * MAX_RELIEF)
                
                # WEIGHTED BLENDING instead of MAX
                # If we have multiple views for this pixel, average them based on how "central" they are
                # This reduces the "spikey" look from edge overlapping
                
                current_radius = global_radius_map[row, global_col]
                
                if current_radius == BASE_RADIUS:
                    # First time touching this pixel
                     global_radius_map[row, global_col] = r_val
                     global_color_map[row, global_col] = img_resized[row, col] / 255.0
                else:
                    # Blend with existing
                    # Prefer values largely greater (HULL) but smooth edges
                    if r_val > (current_radius - 2.0): # Only blend if it's close or higher
                        # Soft blend toward the higher value
                        new_r = (current_radius * 0.3) + (r_val * 0.7)
                        global_radius_map[row, global_col] = new_r
                        
                        # Blend color if new value is significant
                        if r_val > current_radius:
                             global_color_map[row, global_col] = img_resized[row, col] / 255.0

    # 3. Smooth the seams
    print("\n🚿 Smoothing seams...")
    # STRONGER smoothing to fix the "cactus" look
    global_radius_map = cv2.GaussianBlur(global_radius_map, (15, 5), 0)
    
    # 4. Generate Mesh from Radius Map
    print("🔨 Generating unified mesh...")
    vertices = []
    colors = []
    faces = []
    
    # Create vertices
    for y in range(H_RES): # 0 to H-1
        # Normalize height: 0 to 100
        z = ((H_RES - 1 - y) / H_RES) * 100.0
        
        for x in range(W_RES): # 0 to W-1
            # Angle
            theta = (x / W_RES) * 2 * np.pi
            
            # Radius
            r = global_radius_map[y, x]
            
            # Polar to Cartesian
            px = r * np.cos(theta)
            py = r * np.sin(theta)
            pz = z
            
            vertices.append([px, py, pz])
            colors.append(global_color_map[y, x])
            
    # Create Faces (Quads as 2 Triangles)
    print("🔗 Connecting faces...")
    for y in range(H_RES - 1):
        for x in range(W_RES):
            # Wrap around for x
            x_next = (x + 1) % W_RES
            
            # Indices
            i1 = y * W_RES + x
            i2 = y * W_RES + x_next
            i3 = (y + 1) * W_RES + x
            i4 = (y + 1) * W_RES + x_next
            
            # Triangle 1
            faces.append([i1, i2, i3])
            # Triangle 2
            faces.append([i2, i4, i3])
            
    # Caps
    print("🔒 Creating caps...")
    # Add center vertices for caps
    top_center_idx = len(vertices)
    vertices.append([0, 0, 100.0]) # Top center
    colors.append([0.5, 0.5, 0.5])
    
    bottom_center_idx = len(vertices)
    vertices.append([0, 0, 0.0])   # Bottom center
    colors.append([0.5, 0.5, 0.5])
    
    # Top Cap faces (Top row y=0)
    for x in range(W_RES):
        x_next = (x + 1) % W_RES
        i1 = 0 * W_RES + x
        i2 = 0 * W_RES + x_next
        faces.append([i1, top_center_idx, i2]) # Winding
        
    # Bottom Cap faces (Bottom row y=H_RES-1)
    for x in range(W_RES):
        x_next = (x + 1) % W_RES
        i1 = (H_RES - 1) * W_RES + x
        i2 = (H_RES - 1) * W_RES + x_next
        faces.append([i1, i2, bottom_center_idx]) # Winding
        
    print("💾 Creating Trimesh object...")
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors)
    
    # Post-process
    print("✨ Post-processing...")
    mesh.remove_unreferenced_vertices()
    
    # Save
    print(f"\n💾 Saving to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mesh.export(output_path)
    
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"✅ DONE! File size: {size_mb:.2f} MB")
    print(f"   Vertices: {len(mesh.vertices):,}")
    print(f"   Faces: {len(mesh.faces):,}")

if __name__ == "__main__":
    input_folder = "filtered_images"
    output_file = r"D:\jeswin\git\image_convertion\sample\buddha_cylindrical.stl"
    
    process_cylindrical_reconstruction(input_folder, output_file)
