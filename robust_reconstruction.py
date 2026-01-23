"""
Robust 3D reconstruction that handles poor quality and dissimilar images
Uses advanced segmentation, feature matching, and reconstruction techniques
"""

import cv2
import numpy as np
import trimesh
import os
from glob import glob
from pathlib import Path

class RobustReconstruction:
    def __init__(self, image_folder, output_folder=r"D:\jeswin\git\image_convertion\sample"):
        self.image_folder = image_folder
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        
    def robust_segmentation(self, image):
        """
        Advanced segmentation that handles various image qualities
        Combines multiple techniques for robustness
        """
        h, w = image.shape[:2]
        
        # Convert to different color spaces for better segmentation
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Method 1: GrabCut for automatic foreground extraction
        mask_grabcut = np.zeros(image.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Initialize rectangle (assume object is in center 60% of image)
        margin_h = int(h * 0.2)
        margin_w = int(w * 0.2)
        rect = (margin_w, margin_h, w - 2*margin_w, h - 2*margin_h)
        
        try:
            cv2.grabCut(image, mask_grabcut, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            mask1 = np.where((mask_grabcut == 2) | (mask_grabcut == 0), 0, 1).astype('uint8')
        except:
            mask1 = np.ones((h, w), dtype=np.uint8)
        
        # Method 2: Adaptive thresholding on multiple channels
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Method 3: Edge-based segmentation
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((5, 5), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours and fill largest
        contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask3 = np.zeros((h, w), dtype=np.uint8)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(mask3, [largest_contour], -1, 255, -1)
        
        # Method 4: Color-based segmentation using k-means
        pixels = image.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 2  # Background and foreground
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        
        # Identify which cluster is foreground (assume it's in the center)
        center_label = labels[h//2 * w + w//2]
        mask4 = (labels.reshape(h, w) == center_label).astype(np.uint8) * 255
        
        # Combine all masks with voting
        combined = (mask1 * 255 + mask2 + mask3 + mask4) / 4.0
        _, final_mask = cv2.threshold(combined.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
        
        # Clean up with morphological operations
        kernel = np.ones((7, 7), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Fill holes
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            final_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(final_mask, [largest], -1, 255, -1)
        
        return final_mask
    
    def enhance_image(self, image):
        """
        Enhance image quality for better reconstruction
        """
        # Apply CLAHE for contrast enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Denoise
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
        
        # Sharpen
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced
    
    def create_robust_depth_map(self, image, mask):
        """
        Create depth map using multiple cues
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Depth from intensity (darker = further in many cases, but check both)
        depth_dark = enhanced.astype(np.float32) / 255.0
        depth_light = 1.0 - depth_dark
        
        # Depth from gradients (edges = surface changes)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
        gradient_mag = gradient_mag / (gradient_mag.max() + 1e-5)
        
        # Depth from texture (more texture = closer)
        texture = cv2.Laplacian(gray, cv2.CV_64F, ksize=5)
        texture = np.abs(texture)
        texture = texture / (texture.max() + 1e-5)
        
        # Depth from shading (assume light from above)
        # Use directional gradient as proxy for shading
        shading_depth = np.abs(grad_y) / (np.abs(grad_y).max() + 1e-5)
        
        # Combine multiple depth cues
        # Adjust weights based on your specific case
        depth = (0.4 * depth_light + 
                0.2 * depth_dark +
                0.2 * (1 - gradient_mag) + 
                0.1 * texture +
                0.1 * shading_depth)
        
        # Apply mask
        depth = depth * (mask.astype(np.float32) / 255.0)
        
        # Smooth depth map
        depth = cv2.bilateralFilter((depth * 255).astype(np.uint8), 9, 75, 75).astype(np.float32) / 255.0
        
        # Apply power law for better depth distribution
        depth = np.power(depth, 0.7)
        
        return depth
    
    def depth_map_to_mesh(self, image, depth_map, mask, scale=100, depth_scale=50):
        """
        Convert depth map to 3D mesh
        """
        h, w = depth_map.shape
        
        vertices = []
        colors = []
        faces = []
        
        # Create vertex map
        vertex_map = np.full((h, w), -1, dtype=np.int32)
        vertex_idx = 0
        
        # Generate vertices only for masked areas
        for y in range(h):
            for x in range(w):
                if mask[y, x] > 127:  # Only include foreground
                    # 3D position
                    px = (x - w/2) * scale / w
                    py = (h/2 - y) * scale / h
                    pz = depth_map[y, x] * depth_scale
                    
                    vertices.append([px, py, pz])
                    
                    # Color from image
                    b, g, r = image[y, x]
                    colors.append([r/255.0, g/255.0, b/255.0, 1.0])
                    
                    vertex_map[y, x] = vertex_idx
                    vertex_idx += 1
        
        # Generate faces
        for y in range(h - 1):
            for x in range(w - 1):
                v00 = vertex_map[y, x]
                v01 = vertex_map[y, x+1]
                v10 = vertex_map[y+1, x]
                v11 = vertex_map[y+1, x+1]
                
                # Only create faces where all vertices exist
                if v00 >= 0 and v01 >= 0 and v10 >= 0:
                    faces.append([v00, v01, v10])
                if v01 >= 0 and v11 >= 0 and v10 >= 0:
                    faces.append([v01, v11, v10])
        
        vertices = np.array(vertices, dtype=np.float32)
        faces = np.array(faces, dtype=np.int32)
        colors = np.array(colors, dtype=np.float32)
        
        return vertices, faces, colors
    
    def process_images(self, max_images=10):
        """
        Process all images robustly
        """
        print("="*70)
        print("🎨 ROBUST 3D RECONSTRUCTION")
        print("="*70)
        
        # Find images
        image_files = sorted(glob(os.path.join(self.image_folder, "*.png")))
        if not image_files:
            image_files = sorted(glob(os.path.join(self.image_folder, "*.jpg")))
        
        if len(image_files) == 0:
            print("❌ No images found!")
            return
        
        # Limit number of images
        image_files = image_files[:max_images]
        
        print(f"\n📸 Processing {len(image_files)} images")
        
        all_meshes = []
        
        for i, img_path in enumerate(image_files):
            print(f"\n[{i+1}/{len(image_files)}] Processing: {Path(img_path).name}")
            
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                print("  ❌ Failed to load image")
                continue
            
            # Resize for processing
            target_height = 400
            h, w = img.shape[:2]
            scale = target_height / h
            new_w = int(w * scale)
            img = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_LANCZOS4)
            
            # Enhance image
            print("  📈 Enhancing image quality...")
            enhanced = self.enhance_image(img)
            
            # Segment object
            print("  ✂️  Segmenting object...")
            mask = self.robust_segmentation(enhanced)
            
            # Create depth map
            print("  🗺️  Creating depth map...")
            depth = self.create_robust_depth_map(enhanced, mask)
            
            # Save debug visualization
            debug_dir = os.path.join(self.output_folder, "debug")
            os.makedirs(debug_dir, exist_ok=True)
            
            debug_img = np.hstack([
                img,
                cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_JET)
            ])
            cv2.imwrite(os.path.join(debug_dir, f"debug_{i:03d}.png"), debug_img)
            
            # Convert to mesh
            print("  🔺 Creating mesh...")
            vertices, faces, colors = self.depth_map_to_mesh(enhanced, depth, mask)
            
            if len(vertices) > 0 and len(faces) > 0:
                all_meshes.append((vertices, faces, colors))
                print(f"  ✅ Created mesh: {len(vertices)} vertices, {len(faces)} faces")
            else:
                print("  ⚠️  No mesh generated (empty mask)")
        
        if len(all_meshes) == 0:
            print("\n❌ No valid meshes created!")
            return
        
        # Merge all meshes
        print(f"\n🔗 Merging {len(all_meshes)} meshes...")
        merged_vertices, merged_faces, merged_colors = self.merge_meshes(all_meshes)
        
        # Create trimesh object
        mesh = trimesh.Trimesh(
            vertices=merged_vertices,
            faces=merged_faces,
            vertex_colors=merged_colors,
            process=False
        )
        
        # Clean and repair
        print("🔧 Cleaning mesh...")
        mesh.remove_duplicate_faces()
        mesh.remove_degenerate_faces()
        mesh.remove_unreferenced_vertices()
        
        # Fill holes
        trimesh.repair.fill_holes(mesh)
        
        # Smooth
        trimesh.smoothing.filter_laplacian(mesh, iterations=3)
        
        # Save
        output_path = os.path.join(self.output_folder, "robust_reconstruction.stl")
        mesh.export(output_path)
        
        print(f"\n✅ Reconstruction complete!")
        print(f"📊 Final mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        print(f"💾 Saved to: {output_path}")
        
        return mesh
    
    def merge_meshes(self, meshes_data):
        """Merge multiple meshes into one"""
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

if __name__ == "__main__":
    # Configure
    INPUT_FOLDER = "filtered_images"
    OUTPUT_FOLDER = r"D:\jeswin\git\image_convertion\sample"
    
    # Run robust reconstruction
    reconstructor = RobustReconstruction(INPUT_FOLDER, OUTPUT_FOLDER)
    mesh = reconstructor.process_images(max_images=20)
