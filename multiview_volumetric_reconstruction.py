"""
Multi-view volumetric 3D reconstruction for Buddha statue
Analyzes viewpoints and performs proper 3D space carving
"""

import cv2
import numpy as np
import trimesh
import os
from glob import glob
from pathlib import Path
import json

class ViewpointAnalyzer:
    """Analyze images to determine camera viewpoint"""
    
    @staticmethod
    def analyze_viewpoint(image, image_name):
        """
        Determine viewpoint from image characteristics
        Returns: (viewpoint_type, angle_degrees, confidence)
        """
        h, w = image.shape[:2]
        aspect_ratio = w / h
        
        # Analyze image features to determine viewpoint
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect if image is more horizontal or vertical
        if aspect_ratio > 1.3:
            # Horizontal orientation - likely side/front/back view
            orientation = "horizontal"
        elif aspect_ratio < 0.7:
            # Vertical orientation - likely front/back view
            orientation = "vertical"
        else:
            orientation = "square"
        
        # Analyze brightness distribution to guess viewpoint
        top_half = gray[:h//2, :].mean()
        bottom_half = gray[h//2:, :].mean()
        left_half = gray[:, :w//2].mean()
        right_half = gray[:, w//2:].mean()
        
        # Simple heuristics based on image characteristics
        # In practice, this would use SIFT/ORB feature matching
        
        return {
            'orientation': orientation,
            'aspect_ratio': aspect_ratio,
            'brightness_top': top_half,
            'brightness_bottom': bottom_half,
            'brightness_left': left_half,
            'brightness_right': right_half
        }

class VolumetricReconstructor:
    """Volumetric 3D reconstruction using space carving"""
    
    def __init__(self, image_folder, output_folder=r"D:\jeswin\git\image_convertion\sample\multiview_volumetric_recons"):
        self.image_folder = image_folder
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
        
        self.images = []
        self.masks = []
        self.viewpoints = []
        
    def load_and_analyze_images(self, max_images=20):
        """Load images and determine their viewpoints"""
        print("="*70)
        print("🎭 MULTI-VIEW VOLUMETRIC RECONSTRUCTION")
        print("="*70)
        
        # Find images
        patterns = ["*.png", "*.jpg", "*.jpeg"]
        image_files = []
        for pattern in patterns:
            image_files.extend(glob(os.path.join(self.image_folder, pattern)))
        
        image_files = sorted(image_files)[:max_images]
        
        if len(image_files) == 0:
            print("❌ No images found!")
            return False
        
        print(f"\n📸 Loading {len(image_files)} images...")
        
        analyzer = ViewpointAnalyzer()
        
        for i, img_path in enumerate(image_files):
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            # Resize to standard size
            target_size = 400
            h, w = img.shape[:2]
            scale = target_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            
            # Segment object
            mask = self.segment_object(img)
            
            # Analyze viewpoint
            viewpoint_info = analyzer.analyze_viewpoint(img, Path(img_path).name)
            
            # Estimate camera angle (simplified - distribute around 360°)
            angle = (i / len(image_files)) * 360
            elevation = 0  # Assume horizontal ring for now
            
            # If image is more vertical, might be top/bottom view
            if viewpoint_info['aspect_ratio'] < 0.8:
                elevation = 30 if i < len(image_files) // 2 else -30
            
            viewpoint = {
                'angle': angle,
                'elevation': elevation,
                'distance': 1.5,  # Relative distance
                'info': viewpoint_info
            }
            
            self.images.append(img)
            self.masks.append(mask)
            self.viewpoints.append(viewpoint)
            
            print(f"  [{i+1}/{len(image_files)}] {Path(img_path).name} - Angle: {angle:.0f}°, Elev: {elevation:.0f}°")
        
        print(f"\n✅ Loaded {len(self.images)} images with viewpoints")
        return True
    
    def segment_object(self, image):
        """Enhanced segmentation for Buddha statue"""
        h, w = image.shape[:2]
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Multiple segmentation methods
        masks = []
        
        # 1. GrabCut
        try:
            mask_gc = np.zeros(image.shape[:2], np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            margin = int(min(h, w) * 0.1)
            rect = (margin, margin, w - 2*margin, h - 2*margin)
            cv2.grabCut(image, mask_gc, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            mask1 = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype('uint8')
            masks.append(mask1)
        except:
            pass
        
        # 2. Otsu thresholding
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.append(mask2)
        
        # 3. Inverted Otsu (for dark objects)
        _, mask3 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        masks.append(mask3)
        
        # Average and threshold
        if masks:
            combined = np.mean(masks, axis=0).astype(np.uint8)
            _, final_mask = cv2.threshold(combined, 127, 255, cv2.THRESH_BINARY)
        else:
            final_mask = np.ones((h, w), dtype=np.uint8) * 255
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Keep largest component
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            final_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(final_mask, [largest], -1, 255, -1)
        
        return final_mask
    
    def voxel_carving(self, grid_size=128):
        """
        Perform volumetric reconstruction using visual hull / space carving
        """
        print(f"\n🧊 Creating {grid_size}³ voxel grid...")
        
        # Initialize voxel grid (all voxels start as occupied)
        voxels = np.ones((grid_size, grid_size, grid_size), dtype=np.uint8)
        
        # Define world space bounds
        bound = 1.0
        x = np.linspace(-bound, bound, grid_size)
        y = np.linspace(-bound, bound, grid_size)
        z = np.linspace(-bound, bound, grid_size)
        
        print(f"🔨 Carving from {len(self.images)} viewpoints...")
        
        for idx, (img, mask, viewpoint) in enumerate(zip(self.images, self.masks, self.viewpoints)):
            angle_rad = np.radians(viewpoint['angle'])
            elev_rad = np.radians(viewpoint['elevation'])
            distance = viewpoint['distance']
            
            # Camera position (spherical coordinates)
            cam_x = distance * np.cos(elev_rad) * np.cos(angle_rad)
            cam_y = distance * np.cos(elev_rad) * np.sin(angle_rad)
            cam_z = distance * np.sin(elev_rad)
            cam_pos = np.array([cam_x, cam_y, cam_z])
            
            # Camera looks at origin
            cam_dir = -cam_pos / np.linalg.norm(cam_pos)
            
            # Up vector
            up = np.array([0, 0, 1])
            right = np.cross(cam_dir, up)
            right = right / (np.linalg.norm(right) + 1e-8)
            up = np.cross(right, cam_dir)
            
            h, w = mask.shape
            
            # Project each voxel to image plane
            carved = 0
            for iz in range(grid_size):
                for iy in range(grid_size):
                    for ix in range(grid_size):
                        if voxels[ix, iy, iz] == 0:
                            continue  # Already carved
                        
                        # Voxel position in world space
                        voxel_pos = np.array([x[ix], y[iy], z[iz]])
                        
                        # Vector from camera to voxel
                        to_voxel = voxel_pos - cam_pos
                        dist_to_cam = np.linalg.norm(to_voxel)
                        
                        if dist_to_cam < 0.1:
                            continue
                        
                        to_voxel = to_voxel / dist_to_cam
                        
                        # Project to camera image plane
                        u = np.dot(to_voxel, right)
                        v = np.dot(to_voxel, up)
                        forward = np.dot(to_voxel, cam_dir)
                        
                        if forward <= 0:
                            # Behind camera
                            voxels[ix, iy, iz] = 0
                            carved += 1
                            continue
                        
                        # Perspective projection
                        focal_length = 1.0
                        px = int((u / forward) * focal_length * w/2 + w/2)
                        py = int(-(v / forward) * focal_length * h/2 + h/2)
                        
                        # Check if projection is within image bounds
                        if px < 0 or px >= w or py < 0 or py >= h:
                            # Outside image - carve it
                            voxels[ix, iy, iz] = 0
                            carved += 1
                        elif mask[py, px] < 127:
                            # Projects to background - carve it
                            voxels[ix, iy, iz] = 0
                            carved += 1
            
            occupancy = (voxels > 0).sum() / voxels.size * 100
            print(f"  [{idx+1}/{len(self.images)}] Angle {viewpoint['angle']:.0f}° - Carved {carved} voxels - Occupancy: {occupancy:.1f}%")
        
        return voxels, (x, y, z)
    
    def voxels_to_mesh(self, voxels, bounds):
        """Convert voxel grid to mesh using marching cubes"""
        print("\n🔺 Converting voxels to mesh...")
        
        from skimage import measure
        
        # Apply marching cubes
        try:
            verts, faces, normals, values = measure.marching_cubes(voxels, level=0.5, spacing=(
                bounds[0][1] - bounds[0][0],
                bounds[1][1] - bounds[1][0],
                bounds[2][1] - bounds[2][0]
            ))
            
            # Offset vertices to world coordinates
            verts[:, 0] += bounds[0][0]
            verts[:, 1] += bounds[1][0]
            verts[:, 2] += bounds[2][0]
            
            print(f"  ✅ Generated {len(verts)} vertices, {len(faces)} faces")
            
            return verts, faces
        except Exception as e:
            print(f"  ❌ Marching cubes failed: {e}")
            return None, None
    
    def reconstruct(self, grid_size=128):
        """Main reconstruction pipeline"""
        
        # Load images
        if not self.load_and_analyze_images():
            return None
        
        # Perform space carving
        voxels, bounds = self.voxel_carving(grid_size=grid_size)
        
        # Convert to mesh
        verts, faces = self.voxels_to_mesh(voxels, bounds)
        
        if verts is None:
            print("❌ Reconstruction failed")
            return None
        
        # Create trimesh
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        
        # Clean mesh
        print("\n🔧 Cleaning mesh...")
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        
        # Fill holes
        print("  🕳️  Filling holes...")
        trimesh.repair.fill_holes(mesh)
        
        # Smooth
        print("  ✨ Smoothing...")
        trimesh.smoothing.filter_laplacian(mesh, iterations=3)
        
        # Save
        output_path = os.path.join(self.output_folder, "buddha_volumetric.stl")
        mesh.export(output_path)
        
        print(f"\n{'='*70}")
        print("✅ VOLUMETRIC RECONSTRUCTION COMPLETE!")
        print('='*70)
        print(f"📊 Final mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        print(f"💾 Saved: {output_path}")
        
        return mesh

if __name__ == "__main__":
    try:
        from skimage import measure
    except ImportError:
        print("Installing scikit-image for marching cubes...")
        import subprocess
        subprocess.check_call([
            "C:/Users/Gaming/Pictures/Coding_Projects/image_convertion/.venv/Scripts/python.exe",
            "-m", "pip", "install", "scikit-image"
        ])
        from skimage import measure
    
    INPUT_FOLDER = "filtered_images"
    OUTPUT_FOLDER = r"D:\jeswin\git\image_convertion\sample"
    
    reconstructor = VolumetricReconstructor(INPUT_FOLDER, OUTPUT_FOLDER)
    mesh = reconstructor.reconstruct(grid_size=96)  # Start with lower resolution
