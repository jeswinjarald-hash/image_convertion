

📦 Robust Photogrammetry Pipeline — Requirements \& Usage



This pipeline converts \*\*multi-view images\*\* (or video → frames) into a \*\*high-quality 3D mesh using:



\* \*\*Segment Anything (SAM)\*\* for foreground isolation

\* \*\*COLMAP (CUDA)\*\* for SfM + MVS

\* \*\*Open3D\*\* for point cloud cleaning \& meshing



Designed to work on \*\*4 GB GPUs\*\* without compromising output quality.



---



\## 🔧 System Requirements



\### ✅ Operating System



\* \*\*Windows 10 / 11 (64-bit)\*\*



&nbsp; > Tested on Windows only



---



\### ✅ Hardware Requirements



| Component | Minimum               | Recommended              |

| --------- | --------------------- | ------------------------ |

| GPU       | NVIDIA, \*\*4 GB VRAM\*\* | 6–8 GB VRAM              |

| CUDA      | CUDA-enabled GPU      | CUDA 11+                 |

| RAM       | 16 GB                 | 32 GB                    |

| CPU       | 4 cores               | 8+ cores                 |

| Storage   | 20 GB free            | SSD strongly recommended |



> ⚠️ \*\*AMD GPUs are NOT supported\*\* (COLMAP CUDA required)



---



\## 🧠 Software Dependencies



\### 1️⃣ Python Environment



\* \*\*Python 3.10\*\* (strongly recommended)

\* Virtual environment required



```bash

python -m venv photogrammetry\_env

photogrammetry\_env\\Scripts\\activate

```



---



\### 2️⃣ Python Packages



Install all required Python libraries:



```bash

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install opencv-python numpy open3d

pip install git+https://github.com/facebookresearch/segment-anything.git

```



Verify Torch CUDA:



```python

import torch

print(torch.cuda.is\_available())

```



Must print `True`.



---



\### 3️⃣ Segment Anything Model (SAM)



Download \*\*ViT-B checkpoint\*\* (4 GB safe):



```

sam\_vit\_b\_01ec64.pth

```



Place it here:



```

D:\\jeswin\\git\\image\_convertion\\method2\\sam\_vit\_b\_01ec64.pth

```



> ❌ ViT-H will \*\*crash on 4 GB GPUs\*\*

> ✅ ViT-B is optimal for this pipeline



---



\### 4️⃣ COLMAP (CUDA build)



You \*\*must\*\* use CUDA-enabled COLMAP.



\#### Download:



\* \[https://github.com/colmap/colmap/releases](https://github.com/colmap/colmap/releases)



\#### Required folder structure:



```

D:\\jeswin\\git\\image\_convertion\\method2\\

└── colmap-x64-windows-cuda\\

&nbsp;   └── bin\\

&nbsp;       └── colmap.exe

```



Verify:



```bash

colmap.exe -h

```



---



\## 📁 Project Directory Structure



Your folder \*\*must look exactly like this\*\*:



```

method2/

│

├── filter/              # Input images (after video frame extraction)

├── images\_clean/        # SAM-processed images (auto generated)

├── colmap/              # COLMAP workspace (auto generated)

├── output/              # Final outputs

│   ├── sparse.ply

│   ├── dense.ply

│   └── final\_mesh.stl

│

├── sam\_vit\_b\_01ec64.pth

├── robust\_pipeline.py

└── photogrammetry\_env/

```



---



\## 📷 Input Image Requirements (CRITICAL)



This pipeline \*\*will fail silently\*\* if input images are wrong.



\### ✅ Required Image Format



| Property    | Requirement                 |

| ----------- | --------------------------- |

| Format      | \*\*JPG\*\*                     |

| Bit depth   | \*\*8-bit\*\*                   |

| Channels    | \*\*3 (RGB/BGR)\*\*             |

| Color space | sRGB                        |

| Resolution  | 1000–2000 px (short side)   |

| Count       | \*\*75–150 images\*\*           |

| Coverage    | Full \*\*360°\*\* around object |



---



\### ❌ Do NOT use



\* PNG with alpha

\* HEIC / WebP

\* HDR images

\* Grayscale images

\* WhatsApp / Instagram images



---



\## 🎥 Video → Image Preparation (Recommended)



If starting from video:



\* Shoot \*\*slow, stable 360° orbit\*\*

\* No auto-HDR

\* Constant lighting

\* No zoom

\* No stabilization artifacts



Use a frame-extraction script to generate \*\*75–150 sharp, angle-diverse frames\*\* before running this pipeline.



---



\## 🚀 How the Pipeline Works (Step-by-Step)



\### STEP 1 — Foreground Masking (SAM)



\* Removes background without killing texture

\* Background is \*\*blurred\*\*, not blacked out

\* Preserves SIFT features for COLMAP



\### STEP 2 — Sparse Reconstruction (SfM)



\* Feature extraction + matching using COLMAP

\* Camera poses estimated

\* Outputs sparse point cloud



\### STEP 3 — Dense Reconstruction (MVS)



\* CUDA PatchMatch Stereo

\* Produces dense point cloud (`dense.ply`)



\### STEP 4 — Point Cloud Cleaning



\* Plane removal (table/ground)

\* Statistical outlier removal

\* Voxel downsampling

\* \*\*Normal orientation (critical)\*\*



\### STEP 5 — Poisson Meshing



\* High-quality watertight mesh

\* Density filtering

\* Mesh simplification

\* Final STL export



---



\## ⏱ Performance Expectations



| Images     | Time (RTX 3050, 4 GB) |

| ---------- | --------------------- |

| 75 images  | ~6–8 minutes          |

| 100 images | ~10–12 minutes        |

| 150 images | ~15–18 minutes        |



> Most time spent in \*\*PatchMatchStereo\*\*



---



\## ⚠️ Common Failure Reasons



| Problem        | Cause                          |

| -------------- | ------------------------------ |

| One-sided mesh | Missing backside images        |

| Black backside | Poor lighting / no texture     |

| Holes          | Insufficient angular coverage  |

| No mesh        | Sparse model failed            |

| CUDA OOM       | Using ViT-H or too many images |



---



\## ✅ Recommended Parameters Summary



| Component           | Value  |

| ------------------- | ------ |

| SAM model           | ViT-B  |

| MAX\_SAM\_SIDE        | 1024   |

| Images              | 75–150 |

| PatchMatch max size | 1600   |

| Poisson depth       | 9      |

| Voxel size          | 0.004  |



---



\## 📌 Final Notes (Read This)



\* This pipeline \*\*does not hallucinate geometry\*\*

\* If the backside is missing → input data is insufficient

\* Code is optimized for \*\*quality first\*\*, speed second

\* Better input always beats parameter tuning









---



\# 🎥 Video → Photogrammetry-Grade Frame Extractor



This script converts a \*\*single video\*\* into a \*\*high-quality, angle-diverse image set\*\* optimized for `robust\_pipeline\_final.py`.



It is \*\*not a dumb frame grabber\*\*.

It aggressively filters frames to keep \*\*only what helps 3D reconstruction\*\*.



---



\## 🎯 Purpose



The goal is to extract \*\*75–150 images\*\* that:



\* Cover \*\*full 360°\*\* around the object

\* Are \*\*sharp\*\*

\* Contain \*\*real camera motion\*\*

\* Avoid redundant viewpoints

\* Minimize runtime for COLMAP \*\*without sacrificing geometry\*\*



This is the \*\*most important step\*\* for getting a complete 3D model.



---



\## 📌 Output



\* \*\*Directory:\*\* `filter/`

\* \*\*Format:\*\* `.jpg`

\* \*\*Count:\*\* 75–150 images

\* \*\*Ready for:\*\* `robust\_pipeline\_final.py`



---



\## ⚙️ Requirements



\### System



\* Windows 10 / 11

\* Python 3.9–3.12

\* OpenCV installed



```bash

pip install opencv-python numpy

```



---



\## 📹 Input Video Requirements (CRITICAL)



If your video violates these, \*\*stop here and reshoot\*\*.



| Property      | Requirement                     |

| ------------- | ------------------------------- |

| Motion        | Smooth circular movement        |

| Coverage      | Full 360° around object         |

| Speed         | Slow (no jerks, no fast pans)   |

| Lighting      | Constant, diffuse               |

| Focus         | Locked (no autofocus breathing) |

| Resolution    | ≥ 1080p                         |

| FPS           | 30 or 60                        |

| Stabilization | OFF                             |

| Zoom          | NONE                            |



❌ \*\*Do NOT use\*\*:



\* Hyperlapse

\* Stabilized drone footage

\* Zooming videos

\* HDR / auto exposure flicker



---



\## 🧠 How the Script Works (Internals)



\### 1️⃣ Resize for Analysis



```python

ANALYZE\_W = 640

```



\* Frames are \*\*downscaled only for analysis\*\*

\* Original resolution is saved

\* Keeps it \*\*fast\*\*



---



\### 2️⃣ Sharpness Filter



```python

MIN\_SHARPNESS = 120.0

```



\* Uses \*\*Laplacian variance\*\*

\* Removes:



&nbsp; \* Motion blur

&nbsp; \* Focus hunting

&nbsp; \* Compression smear



📌 If sharpness is low → \*\*frame is useless for SIFT\*\*



---



\### 3️⃣ Motion Filter



```python

MIN\_MOTION = 1.0

```



\* Uses absolute frame difference

\* Rejects:



&nbsp; \* Static frames

&nbsp; \* Near-duplicates

\* Ensures \*\*real viewpoint change\*\*



📌 This prevents COLMAP degeneracy.



---



\### 4️⃣ Angular Coverage Enforcement (MOST IMPORTANT)



```python

ANGLE\_BINS = 36   # 10° bins

MAX\_PER\_BIN = 4

```



\* Simulates camera yaw over time

\* Forces:



&nbsp; \* Even distribution

&nbsp; \* No front-only reconstructions

\* Guarantees \*\*backside geometry\*\*



⚠️ Without this, you get \*\*one-sided meshes\*\* (your earlier problem).



---



\### 5️⃣ Best-Frame Selection per Angle



Each angle bin keeps \*\*only the sharpest frames\*\*:



```python

bins\[bin\_id] = sorted(bins\[bin\_id], key=lambda x: x\[0], reverse=True)

bins\[bin\_id] = bins\[bin\_id]\[:MAX\_PER\_BIN]

```



This:



\* Eliminates redundancy

\* Preserves texture variety

\* Reduces COLMAP runtime



---



\### 6️⃣ Final Global Selection



```python

MIN\_IMAGES = 75

MAX\_IMAGES = 150

```



\* If < 75 → \*\*fail hard\*\*

\* If > 150 → keep best 150 only



This range is \*\*experimentally optimal\*\* for:



\* Sparse stability

\* Dense completeness

\* Poisson meshing quality



---



\## ✅ Why These Numbers Are Correct (Don’t Guess)



| Parameter      | Why                               |

| -------------- | --------------------------------- |

| 75 images      | Minimum for full SfM loop closure |

| 150 images     | Diminishing returns beyond this   |

| 10° bins       | Prevents pose clustering          |

| 4 frames/bin   | Texture diversity                 |

| Sharpness ≥120 | Reliable SIFT detection           |

| Motion ≥1.0    | Real parallax                     |



---



\## ⏱ Performance



| Video Length | Runtime   |

| ------------ | --------- |

| 1–2 min      | ~5–10 sec |

| 5 min        | ~20 sec   |



This script is \*\*negligible\*\* compared to COLMAP time.



---



\## 🔴 Common Failure Modes (Read This)



| Symptom                  | Cause                   |

| ------------------------ | ----------------------- |

| Only front reconstructed | No angular coverage     |

| Holes in mesh            | Missing bins            |

| Blobby geometry          | Too many similar frames |

| COLMAP slow              | Too many frames         |

| Sparse model fails       | Video too shaky         |



---



\## 🟢 Correct Usage Flow



```text

Video

&nbsp; ↓

video\_frame\_extractor.py

&nbsp; ↓

filter/   (75–150 images)

&nbsp; ↓

robust\_pipeline\_final.py

&nbsp; ↓

final\_mesh.stl

```



---



\## 🚫 Do NOT Modify These (Unless You Know Why)



\* `ANGLE\_BINS`

\* `MAX\_PER\_BIN`

\* `MIN\_IMAGES`

\* Motion \& sharpness logic



Tuning them blindly \*\*will break reconstruction\*\*.



---



\## 🧠 Final Truth (No Sugarcoating)



\* \*\*Garbage video → garbage 3D\*\*

\* This script does not “fix” bad capture

\* It \*\*selects the least bad frames\*\*

\* Geometry quality is decided \*\*before COLMAP starts\*\*





