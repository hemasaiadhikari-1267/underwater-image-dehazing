# 🌊 Underwater Image Dehazing: Hybrid Underwater Image Enhancement

A premium, high-fidelity underwater image restoration system combining **Physics-based Variational Imaging Models** with **Deep Learning Residual U-Net** architectures.

---

## 🛠️ System Architecture & Process

This project implements a **Dual-Stage Hybrid Pipeline** designed to tackle the unique challenges of underwater photography: color casting (blue/green tint), low contrast, and turbidity (haze).

### 1. The Physical Model (Variational Brain)
The first stage uses the **Dark Channel Prior (DCP)** principles and the **Underwater Light Attenuation Model**.
*   **Backlight Estimation**: Analyzes the darkest pixels to determine the background water color.
*   **Transmission Mapping**: Generates a depth-intensity heatmap showing how much water is between the camera and the scene.
*   **Scene Radiance Recovery**: Reverses the physical effects of water to produce a "Coarse" restoration.

### 2. The Neural Engine (AI Refinement)
Instead of standard restoration, we use **Residual Learning**.
*   **Residual U-Net**: A 23-layer deep neural network that predicts only the *corrections* needed for the physical model.
*   **Why Residual?**: It ensures the AI doesn't "hallucinate" details, but rather polishes the physics-corrected base.
*   **Loss Function**: A composite blend of **MSE** (color accuracy) and **SSIM** (texture preservation).

---

## 🚀 Getting Started

### 1. Installation
Ensure you have Python 3.8+ installed. Run the following to install all dependencies:
```powershell
pip install -r requirements.txt
pip install plotly # For the Premium Dashboard analytics
```

### 2. Dataset Preparation
The system is optimized for the **UIEB Dataset**.
*   Place raw images in: `data/UIEB/train/raw`
*   Place reference images in: `data/UIEB/train/reference`
*   *Note: The system features a Smart Matcher that recursively finds images and ignores corrupted/0-byte files.*

### 3. Training the AI
To start the training process:
```powershell
python train.py --epochs 50 --batch_size 4
```
*   The model saves the best weights automatically to `checkpoints/best_model.pth`.
*   You can stop training anytime and test the latest checkpoint.

### 4. Running the Premium Dashboard
Launch the state-of-the-art web interface:
```powershell
python app.py
```
**Dashboard Features:** 0-oo*
*   **Cyber-Oceanic Light Theme**: Advanced UI for professional presentations.
*   **Performance Analytics**: Real-time graphs showing Latency and MegaPixel throughput.
*   **Pipeline Inspection**: View the internal Transmission Maps and Variational stages.

---

## � Running on Another Device

To migrate this project:
1.  **Transfer**: Copy the project folder (at minimum: `src/`, `app.py`, `requirements.txt`, and `checkpoints/`).
2.  **Setup**: Run `pip install -r requirements.txt`.
3.  **GPU Acceleration**: If the device has an NVIDIA GPU, install the CUDA version of PyTorch for 50x faster training. 
4.  **No-Code Inference**: Simply copy your `best_model.pth` to the new device and run `app.py` to use the pre-trained brain without re-training.

---

## � Performance Profiling
*   **Variational Engine Latency**: ~0.05s - 0.2s depending on resolution.
*   **Neural Refinement Latency**: ~0.1s (GPU) / ~2s (CPU).
*   **Supported Resolutions**: Dynamically scales from 256x256 up to 4K resolution.

---
*Developed for Advanced Underwater Image Research & Development.*


## Comprehensive Analysis, Methodology, and Deployment Guide

---

## � Chapter 1: The "Why" Behind Dataset Selection

### why was the UIEB (Underwater Image Enhancement Benchmark) chosen?
The success of any Deep Learning project depends on the quality of its training data. For underwater restoration, we chose **UIEB** as our primary source for the following critical reasons:

**1. Real-World Authenticity vs. Synthetic Noise**
*   **Question**: Why not use a dataset with 10,000 images like EUVP?
*   **Answer**: Many large datasets use "Synthetic" water effects (Photoshop filters) applied to surface images. These don't follow the real physical laws of light attenuation. UIEB contains **Real-World High-Resolution pairs** taken in actual oceanic conditions. This ensures the AI learns *real* water physics, not just digital filters.

**2. Diversity of Water Environments**
*   **Question**: Does the dataset cover different colors of water?
*   **Answer**: Yes. UIEB includes 890 sets of images from varied locations. It covers **Blue water** (Deep ocean), **Green water** (Coastal/Algae), **Yellow/Turbid water** (River outlets), and **Night-time/Dark** underwater scenes. This diversity prevents our AI from being "biased" toward just one color.

**3. The "Ground Truth" Quality**
*   **Question**: How do we know the reference images are actually better?
*   **Answer**: In UIEB, the "Ground Truth" (reference images) were selected by a panel of **marine experts** who picked the most natural-looking restoration among several options. This provides the AI with a "Professional Aesthetic" to aim for during training.

**4. Performance Benchmarking**
*   **Question**: How do we compare our results with other researchers?
*   **Answer**: Since UIEB is the industry standard for underwater research, choosing it allows us to compare our **PSNR (Peak Signal-to-Noise Ratio)** and **SSIM** scores directly with published scientific papers.

---

## ⚙️ Chapter 2: Stage-Wise Process Breakdown (Q&A Style)

Our restoration pipeline is a **Hybrid Sequential Architecture**. Here is exactly how it works at every step:

### **Stage 1: Physics-Based Backlight Estimation**
*   **Q: What happens in this stage?**
*   **A**: The system calculates the "Dark Channel Prior." It identifies the darkest and most "watery" pixels in the image to estimate the **Atmospheric Light ($A$)**. 
*   **Q: Why is this important?**
*   **A**: This tells the system the exact color of the "haze" (e.g., if it's a deep blue or a muddy green tint) so it can be subtracted later.

### **Stage 2: Transmission Mapping (Depth Analysis)**
*   **Q: What is a "Transmission Map"?**
*   **A**: It is a 2D map showing how much light reaches the camera from each pixel. High transmission = close object; Low transmission = object far away in the haze.
*   **Q: How is it displayed in our UI?**
*   **A**: In the "Pipeline Inspector" tab, it is shown as a **Heatmap**. Red/Orange areas are clearer, Blue/Dark areas are obscured by water.

### **Stage 3: Coarse Variational Restoration**
*   **Q: What is "Coarse Restoration"?**
*   **A**: This is the first pass of restoration using only Physics equations. It reverses the light attenuation to bring back basic visibility and shape.
*   **Q: Why not stop here?**
*   **A**: Physics-only models often leave behind "noise" or slight color errors because they cannot perfectly account for random particles in the water.

### **Stage 4: Neural Residual Refinement (Residual U-Net)**
*   **Q: What does the AI actually "learn"?**
*   **A**: It inputs the Coarse image and predicts a **Residual Map (Correction Map)**. This map contains the fine details that the Physics model missed.
*   **Q: Why use a Residual approach?**
*   **A**: It's much more stable. The AI doesn't have to "create" an image; it only has to "fix" the small errors. This prevents "hallucinations" and keeps the image looking real.

### **Stage 5: Intelligent Output Fusion**
*   **Q: How is the final result created?**
*   **A**: **Final = Coarse Physics Result + AI Residual Corrections**. This hybrid fusion ensures we get the *mathematical accuracy* of physics and the *visual fidelity* of deep learning.

---

## 🛠️ Chapter 3: Implementation & Automation Details

1.  **Smart Dataset Loader**: We wrote a custom script in `src/dataset.py` that handles **Recursive Scanning**. Even if you put folders inside folders, the system will find the images.
2.  **Robust Path Handling**: Since the project runs on Windows, we use `cv2.imdecode` and `np.fromfile`. This prevents the common "OpenCV cannot load path" error caused by spaces or special characters in filenames.
3.  **Automatic Hardware Selection**: The code detects your hardware. 
    *   If you have an **NVIDIA GPU**, it uses **CUDA**. 
    *   If not, it optimizations for the **CPU**.
4.  **Early Checkpointing**: The `train.py` script monitors the **Composite Loss** (SSIM + MSE) and only saves a `best_model.pth` when the AI actually improves.

---

## � Chapter 4: Presentation & Defense Tips

### **When presenting the Premium Dashboard:**
*   **Toggle Modes**: Show the "Light Theme" for a clean, professional look.
*   **Pipeline Inspection**: This is your "Star Feature." Show the Transmission Map to explain *how* the AI sees the depth of the water.
*   **Analytics Tab**: Use the Plotly graphs to prove that the code is efficient (show the Latency breakdown).

### **Closing Statement for Viva:**
*"Our system isn't just a black-box AI. It is a hybrid model that respects the physical laws of light while utilizing the modern power of Deep Learning to achieve superior high-fidelity results."*