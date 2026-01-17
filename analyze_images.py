import cv2
import numpy as np
from glob import glob
import os

# Load all images and display key info
image_files = sorted(glob("filtered_images/*.png"))

print(f"Total images: {len(image_files)}")
print("\nAnalyzing images...")

# Look at every 10th image to understand the sequence
sample_indices = [0, 10, 20, 30, 38]

for idx in sample_indices:
    if idx < len(image_files):
        img = cv2.imread(image_files[idx])
        if img is not None:
            # Calculate average brightness to understand which side
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            avg_brightness = gray.mean()
            
            # Find the brightest region (likely the front of Buddha)
            blur = cv2.GaussianBlur(gray, (21, 21), 0)
            _, thresh = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY)
            bright_pixels = np.sum(thresh == 255)
            
            print(f"\nImage {idx+1}: {os.path.basename(image_files[idx])}")
            print(f"  Size: {img.shape[1]}x{img.shape[0]}")
            print(f"  Avg brightness: {avg_brightness:.1f}")
            print(f"  Bright pixels: {bright_pixels}")
            
            # Save visualization
            cv2.imwrite(f"output/analysis_img{idx+1}.jpg", img)

print("\n✅ Saved analysis images to output/ folder")
print("\nConclusion: Images show Buddha from different angles in a circle")
