# MechaFault - Acoustic Machine Anomaly Detection System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat\&logo=PyTorch\&logoColor=white)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-%23FF6F00.svg?style=flat\&logo=gradio\&logoColor=white)](https://www.gradio.app/)
[![Hugging Face Spaces](https://img.shields.io/badge/HuggingFace-Spaces-yellow)](https://huggingface.co/spaces)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**MechaFault** is an advanced acoustic monitoring framework designed to identify mechanical anomalies in industrial machinery. It employs a **Dual-Branch Neural Network architecture** that processes both multi-resolution spectrograms and raw temporal waveforms to detect subtle sound irregularities indicative of equipment failure.

## 🚀 Live Demo

Try the deployed model on Hugging Face Spaces:
**[🔗 Launch MechaFault Space](https://huggingface.co/spaces/shreyankbr/MechaFault)**

![MechaFault Workflow GIF](assets/demo.gif)

*Watch MechaFault analyze industrial audio to detect machinery failures in real-time.*

---

## 🧠 Architecture Overview

I designed the "DualBranchModel" to capture the complete acoustic signature of industrial equipment:

### Input Visualization: Multi-Resolution Spectrograms
![Spectrogram Analysis](assets/spectrogram.png)

*Figure: Visualizing the spectral irregularities. The model uses these frequency patterns alongside raw waveforms to isolate mechanical faults.*

1. **Spectrogram Branch (Frequency):** Utilizes **EfficientNet-B0** to process an **8-channel Multi-Resolution Mel-Spectrogram**. By stacking spectrograms with varying FFT window sizes and hop lengths, the model identifies spectral irregularities across different frequency resolutions.
2. **Waveform Branch (Temporal):** Employs a **1D-Convolutional Neural Network (CNN)** to extract features directly from the raw audio signal, capturing percussive or rhythmic anomalies that may be lost in the frequency domain.

The high-level features from both branches are fused into a dense classifier head for final anomaly scoring.

```mermaid
graph TD
    Input[Machine Audio] --> P[Preprocessing & Resampling]
    P --> B{Dual-Branch Processing}
    B -->|Branch 1: Frequency| C[8-Channel Mel-Spec<br/>EfficientNet-B0]
    B -->|Branch 2: Temporal| D[1D-Waveform<br/>1D-CNN]
    C --> E[Feature Fusion<br/>Concatenate]
    D --> E
    E --> F[Deep Classifier Head<br/>Batch Normalization]
    F --> Output[Normal vs Anomaly Score]

```

---

## 🔬 R&D: Optimization & Data Strategy

My research focused on ensuring robustness in high-noise industrial environments (0dB and -6dB SNR).

### 1. Multi-Resolution Feature Engineering

Standard 3-channel spectrograms often miss subtle frequency shifts. I engineered an **8-channel input** that combines multiple spectral viewpoints (N-FFT 512 and 1024) to provide the backbone with a richer feature set for detecting mechanical wear.

### 2. Imbalance & Noise Mitigation

Since mechanical failures are rare events, the dataset was highly imbalanced. I implemented:

* **Weighted Sampling:** Used a `WeightedRandomSampler` to ensure batches contained equal representations of normal and abnormal states.
* **Noise Augmentation:** Integrated random Gaussian noise during training to simulate harsh factory environments and prevent overfitting to clean signals.

---

## ✨ Key Features

* **🎧 Hybrid Domain Analysis:** Fuses frequency-domain "texture" with time-domain "rhythm" for superior detection.
* **📊 Explainable AI (XAI):** Integrated **Saliency Maps** highlight the specific frequency regions that triggered the AI's decision, allowing engineers to visualize the fault.
* **🛠️ Multi-Machine Support:** Specialized models optimized for **Fans, Pumps, Sliders, and Valves**.
* **⚡ Mixed Precision Training:** Utilized `torch.amp` for faster training and efficient GPU utilization.

---

## 🛠️ Technology Stack

| Component | Technologies |
| --- | --- |
| **Deep Learning** | PyTorch, Torchaudio, Timm (EfficientNet) |
| **Signal Processing** | Librosa, FFT, Mel-Spectrograms |
| **Frontend/UI** | Gradio, Plotly, Matplotlib |
| **Optimization** | AdamW, ReduceLROnPlateau, Mixed Precision |

---

## 📊 Performance Benchmarks

The system was validated on the **MIMII Dataset**, achieving high precision even in high-noise environments:

### 📈 Receiver Operating Characteristic (ROC) Curve
The model demonstrates exceptional discrimination ability on the validation set and strong robustness on unseen datasets.

<p align="center">
  <img src="assets/roc.png" width="60%" alt="ROC Curves per Machine Type">
</p>

| Machine Type | AUC | F1-Score |
| --- | --- | --- |
| **Slider** | **0.999** | **0.991** |
| **Pump** | **0.996** | **0.985** |
| **Fan** | **0.993** | **0.924** |
| **Valve** | **0.978** | **0.881** |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shreyankbr/MechaFault-Acoustic-Machine-Anomaly-Detection
cd MechaFault-Acoustic-Machine-Anomaly-Detection

```

### 2. Environment Setup

```bash
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt

```

### 3. Run the Application

```bash
python app.py

```

Access the local dashboard at `http://127.0.0.1:7860`.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
