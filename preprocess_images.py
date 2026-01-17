import cv2
import numpy as np
import os
import glob
import shutil
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================
INPUT_DIR = r"D:/jeswin/image_3D/my_images"
OUTPUT_GOOD = r"D:/jeswin/image_3D/filtered_images"
OUTPUT_BAD = r"D:/jeswin/image_3D/rejected_images"

# Quality thresholds (LENIENT - Accept more images for denser reconstruction)
BLUR_THRESHOLD = 50.0       # Laplacian variance (lower = blurrier) - REDUCED from 100
MIN_BRIGHTNESS = 20         # Minimum average brightness - REDUCED from 30
MAX_BRIGHTNESS = 250        # Maximum average brightness - INCREASED from 240
MIN_FEATURES = 200          # Minimum SIFT features required - REDUCED from 300

os.makedirs(OUTPUT_GOOD, exist_ok=True)
os.makedirs(OUTPUT_BAD, exist_ok=True)

def calculate_blur(image):
    """Calculate blur using Laplacian variance. Lower = blurrier."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def calculate_brightness(image):
    """Calculate average brightness."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def count_features(image):
    """Count SIFT features in image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    kp, _ = sift.detectAndCompute(gray, None)
    return len(kp)

def assess_image_quality(image_path):
    """Assess image quality and return metrics."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    blur_score = calculate_blur(img)
    brightness = calculate_brightness(img)
    feature_count = count_features(img)
    
    return {
        'blur': blur_score,
        'brightness': brightness,
        'features': feature_count
    }

def is_good_image(metrics):
    """Determine if image meets quality standards."""
    if metrics is None:
        return False
    
    issues = []
    
    if metrics['blur'] < BLUR_THRESHOLD:
        issues.append(f"Too blurry (blur={metrics['blur']:.1f})")
    
    if metrics['brightness'] < MIN_BRIGHTNESS:
        issues.append(f"Too dark (brightness={metrics['brightness']:.1f})")
    
    if metrics['brightness'] > MAX_BRIGHTNESS:
        issues.append(f"Too bright (brightness={metrics['brightness']:.1f})")
    
    if metrics['features'] < MIN_FEATURES:
        issues.append(f"Too few features ({metrics['features']})")
    
    return len(issues) == 0, issues

def main():
    print("=" * 70)
    print("🔍 IMAGE QUALITY ANALYZER & PREPROCESSOR")
    print("=" * 70)
    
    # Get all images
    image_paths = sorted([
        p for p in glob.glob(os.path.join(INPUT_DIR, "*"))
        if p.lower().endswith((".jpg", ".png", ".jpeg"))
    ])
    
    if len(image_paths) == 0:
        print(f"❌ No images found in {INPUT_DIR}")
        return
    
    print(f"\n📂 Found {len(image_paths)} images")
    print(f"📊 Analyzing quality...\n")
    
    results = []
    good_count = 0
    bad_count = 0
    
    for i, img_path in enumerate(image_paths):
        filename = os.path.basename(img_path)
        print(f"[{i+1}/{len(image_paths)}] {filename}...", end=" ")
        
        metrics = assess_image_quality(img_path)
        is_good, issues = is_good_image(metrics)
        
        results.append({
            'path': img_path,
            'filename': filename,
            'metrics': metrics,
            'is_good': is_good,
            'issues': issues
        })
        
        if is_good:
            print("✅ GOOD")
            good_count += 1
        else:
            print(f"❌ REJECT: {', '.join(issues)}")
            bad_count += 1
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 QUALITY SUMMARY")
    print("=" * 70)
    print(f"✅ Good images: {good_count}")
    print(f"❌ Rejected images: {bad_count}")
    print(f"📈 Success rate: {good_count/len(image_paths)*100:.1f}%")
    
    # Copy files
    print("\n📁 Organizing files...")
    
    for result in results:
        src = result['path']
        filename = result['filename']
        
        if result['is_good']:
            dst = os.path.join(OUTPUT_GOOD, filename)
            shutil.copy2(src, dst)
        else:
            dst = os.path.join(OUTPUT_BAD, filename)
            shutil.copy2(src, dst)
    
    print(f"\n✅ Files organized:")
    print(f"   Good images → {OUTPUT_GOOD}")
    print(f"   Rejected images → {OUTPUT_BAD}")
    
    # Detailed report
    print("\n" + "=" * 70)
    print("📋 DETAILED QUALITY REPORT")
    print("=" * 70)
    
    print("\n❌ REJECTED IMAGES:")
    for result in results:
        if not result['is_good']:
            m = result['metrics']
            print(f"\n  {result['filename']}")
            print(f"    Blur: {m['blur']:.1f} (threshold: {BLUR_THRESHOLD})")
            print(f"    Brightness: {m['brightness']:.1f} (range: {MIN_BRIGHTNESS}-{MAX_BRIGHTNESS})")
            print(f"    Features: {m['features']} (min: {MIN_FEATURES})")
            print(f"    Issues: {', '.join(result['issues'])}")
    
    print("\n✅ ACCEPTED IMAGES:")
    for result in results:
        if result['is_good']:
            m = result['metrics']
            print(f"  {result['filename']}: blur={m['blur']:.1f}, brightness={m['brightness']:.1f}, features={m['features']}")
    
    print("\n" + "=" * 70)
    print("✅ PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"\n💡 Next step: Update demo3dimage.py to use:")
    print(f"   IMAGES_DIR = r\"{OUTPUT_GOOD}\"")

if __name__ == "__main__":
    main()
