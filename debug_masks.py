import cv2
import numpy as np
import os
from glob import glob

def test_mask_extraction(image_path, output_folder):
    """Test different masking approaches"""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    basename = os.path.basename(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Otsu
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imwrite(os.path.join(output_folder, f"mask1_otsu_{basename}"), mask1)
    
    # Method 2: Adaptive
    mask2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    cv2.imwrite(os.path.join(output_folder, f"mask2_adaptive_{basename}"), mask2)
    
    # Method 3: GrabCut
    mask3 = np.zeros(img.shape[:2], np.uint8)
    bgd_model = np.zeros((1,65), np.float64)
    fgd_model = np.zeros((1,65), np.float64)
    
    h, w = img.shape[:2]
    rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))
    
    try:
        cv2.grabCut(img, mask3, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        mask3 = np.where((mask3==2)|(mask3==0), 0, 255).astype('uint8')
        cv2.imwrite(os.path.join(output_folder, f"mask3_grabcut_{basename}"), mask3)
    except:
        pass
    
    # Method 4: Edge-based
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((5,5), np.uint8)
    mask4 = cv2.dilate(edges, kernel, iterations=2)
    mask4 = cv2.morphologyEx(mask4, cv2.MORPH_CLOSE, kernel, iterations=3)
    cv2.imwrite(os.path.join(output_folder, f"mask4_edges_{basename}"), mask4)
    
    print(f"Processed {basename}")
    print(f"  Otsu: {np.sum(mask1 > 128) / mask1.size * 100:.1f}% foreground")
    print(f"  Adaptive: {np.sum(mask2 > 128) / mask2.size * 100:.1f}% foreground")

# Test on first few images
input_folder = "filtered_images"
output_folder = "output/mask_debug"
os.makedirs(output_folder, exist_ok=True)

images = sorted(glob(os.path.join(input_folder, "*.png")))[:5]

for img_path in images:
    test_mask_extraction(img_path, output_folder)

print(f"\n✅ Masks saved to {output_folder}")
print("Check these to see which method works best!")
