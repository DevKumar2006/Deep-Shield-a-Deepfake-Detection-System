# 🛡️ DeepShield — AI Deepfake Detection System
> BTech AI Project | Deep Learning + Computer Vision

---

## 📌 Project Overview

DeepShield is an AI-powered deepfake detection system that uses:
- **EfficientNet-B0** CNN for visual feature extraction
- **FFT Frequency Domain Analysis** to detect GAN artifacts
- **GradCAM (XAI)** to explain model decisions visually
- **OpenCV** for face detection and preprocessing
- **Streamlit** for a beautiful interactive web UI

Supports both **image** and **video** deepfake detection.

---

## 🏗️ Architecture

```
Input (Image/Video)
       ↓
Face Detection (OpenCV Haar Cascade)
       ↓
Frame Extraction (for video)
       ↓
Preprocessing (Resize → Normalize → Tensor)
       ↓
EfficientNet-B0 Feature Extraction
       ↓
FFT Frequency Domain Analysis ──────┐
       ↓                            ↓
CNN Classifier            Frequency Ratio Score
       ↓                            ↓
        ──── Weighted Fusion (0.7 / 0.3) ────
                       ↓
              Final Prediction (Real/Fake)
                       ↓
           GradCAM Explainability Heatmap
```

---

## ⚙️ Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

### 3. Open in Browser
The app will open at `http://localhost:8501`

---

## 🚀 Features

| Feature | Description |
|---|---|
| Image Detection | Upload JPG/PNG/WEBP and get instant deepfake analysis |
| Video Detection | Frame-by-frame analysis with timeline chart |
| GradCAM XAI | Visual heatmap showing which regions triggered detection |
| FFT Analysis | Frequency domain spectrum visualization |
| Face Detection | OpenCV face bounding boxes with color-coded labels |
| Confidence Score | Combined CNN + frequency score |

---

## 📊 Tech Stack

| Component | Technology |
|---|---|
| Model | EfficientNet-B0 (PyTorch) |
| Face Detection | OpenCV Haar Cascade |
| Frequency Analysis | NumPy FFT |
| Explainability | GradCAM |
| UI | Streamlit |
| Image Processing | Pillow, OpenCV |

---

## 📂 Project Structure

```
deepfake_detector/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 📚 References

1. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for CNNs. *ICML*.
2. Rössler, A., et al. (2019). FaceForensics++: Learning to Detect Manipulated Facial Images. *ICCV*.
3. Frank, J., et al. (2020). Leveraging Frequency Analysis for Deep Fake Image Recognition. *ICML*.
4. Selvaraju, R.R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks. *ICCV*.
5. Bonettini, N., et al. (2021). Video Face Manipulation Detection Through Ensemble of CNNs. *ICPR*.

---

## 🎓 BTech AI Project

**Subject:** Artificial Intelligence (3rd Year)  
**System:** DeepShield v1.0  
**Methods:** Deep Learning, Computer Vision, XAI, Signal Processing
