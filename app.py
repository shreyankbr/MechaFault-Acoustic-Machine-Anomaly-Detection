import os
import torch
import torch.nn as nn
import torchaudio
import timm
import gradio as gr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import io
import librosa
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
MODEL_PATHS = {
    "fan": "models/best_fan.pth",
    "pump": "models/best_pump.pth",
    "slider": "models/best_slider.pth",
    "valve": "models/best_valve.pth"
}

THRESHOLDS = {
    "fan": 0.87,
    "pump": 0.95,
    "slider": 0.89,
    "valve": 0.90
}

MACHINE_DESCRIPTIONS = {
    "fan": "Cooling fans, blowers, exhaust systems",
    "pump": "Centrifugal pumps, water pumps, hydraulic systems",
    "slider": "Linear actuators, CNC slides, conveyor systems",
    "valve": "Solenoid valves, control valves, pressure regulators"
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
DURATION = 2.0

print(f"🚀 Device: {DEVICE}")


# --- 2. MODEL ARCHITECTURE ---
class DualBranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Spectrogram Branch
        self.spectrogram_backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=False,
            num_classes=0,
            in_chans=8
        )

        # Time Domain Branch
        self.time_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )

        # Fusion Head
        self.classifier = nn.Sequential(
            nn.Linear(1280 + 64, 512),
            nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

    def forward(self, spectrogram, waveform):
        spectro_features = self.spectrogram_backbone(spectrogram)
        time_features = self.time_conv(waveform).squeeze(-1)
        combined = torch.cat([spectro_features, time_features], dim=1)
        return self.classifier(combined)


# --- 3. HELPER FUNCTIONS ---
def load_model_weights(machine_type):
    """Loads the specific model for the requested machine type."""
    path = MODEL_PATHS.get(machine_type)
    if not os.path.exists(path):
        return None, f"Model file not found: {path}"

    model = DualBranchModel().to(DEVICE)
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        return model, None
    except Exception as e:
        return None, str(e)


def preprocess_audio(audio_path):
    """Preprocesses audio with Librosa fallback for robustness."""
    waveform = None
    sr = None

    # 1. Try Loading with Torchaudio
    try:
        waveform, sr = torchaudio.load(audio_path)
    except Exception as e:
        print(f"⚠️ Torchaudio failed ({e}), switching to Librosa fallback...")
        try:
            # 2. Fallback to Librosa
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            waveform = torch.from_numpy(y)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        except Exception as e2:
            print(f"❌ Critical Error loading file: {e2}")
            return None, None

    # 3. Resample
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)

    # 4. Stereo -> Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # 5. Pad/Crop
    target_length = int(SAMPLE_RATE * DURATION)
    if waveform.shape[1] > target_length:
        waveform = waveform[:, :target_length]
    elif waveform.shape[1] < target_length:
        padding = target_length - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))

    # 6. Generate Multi-Res Spectrograms (8 Channels)
    spectrograms = []
    n_ffts = [512, 1024]
    n_mels_list = [32, 64]

    for n_fft, n_mels in zip(n_ffts, n_mels_list):
        for hop_factor in [4, 8]:
            spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=SAMPLE_RATE,
                n_fft=n_fft,
                hop_length=max(1, n_fft // hop_factor),
                n_mels=n_mels
            )(waveform)

            log_spec = torchaudio.transforms.AmplitudeToDB()(spec)
            log_spec = torch.nn.functional.interpolate(
                log_spec.unsqueeze(0),
                size=(64, 128),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)
            spectrograms.append(log_spec)

    if len(spectrograms) > 0:
        multi_channel = torch.cat(spectrograms, dim=0)
        if multi_channel.shape[0] < 8:
            repeat = 8 // multi_channel.shape[0] + 1
            multi_channel = multi_channel.repeat(repeat, 1, 1)
        multi_channel = multi_channel[:8]

    return multi_channel.unsqueeze(0), waveform.unsqueeze(0)


def create_audio_waveform_plot(waveform, sample_rate=16000):
    """Create a Plotly waveform visualization with fixed size."""
    waveform_np = waveform.squeeze().cpu().numpy()
    time = np.arange(len(waveform_np)) / sample_rate

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time,
        y=waveform_np,
        mode='lines',
        line=dict(width=1.5),
        fill='tozeroy',
        opacity=0.9,
        name='Audio Waveform'
    ))

    fig.update_layout(
        title="Audio Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=200,
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor='rgba(240, 240, 240, 0.8)',
        paper_bgcolor='white',
        autosize=False
    )

    return fig


def generate_xai_plot_matplotlib(model, spec_tensor, wave_tensor, machine_name, prob):
    """Generates XAI visualization with matplotlib."""
    spec_tensor.requires_grad_()

    # Forward Pass
    logits = model(spec_tensor.to(DEVICE), wave_tensor.to(DEVICE))
    score = torch.sigmoid(logits)

    # Backward Pass
    model.zero_grad()
    score.backward()

    # Get Saliency
    saliency = spec_tensor.grad.abs().squeeze().detach().cpu().numpy()

    if len(saliency.shape) == 3:
        saliency = np.max(saliency, axis=0)

    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    original_spec = spec_tensor.squeeze().detach().cpu().numpy()
    if len(original_spec.shape) == 3:
        original_spec = original_spec[0]

    # Create figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # Original Spectrogram
    ax[0].imshow(original_spec, aspect='auto', origin='lower', cmap='magma')
    ax[0].set_title(f"Input Spectrogram ({machine_name.upper()})")
    ax[0].axis('off')

    # XAI Heatmap
    ax[1].imshow(original_spec, aspect='auto', origin='lower', cmap='gray', alpha=0.3)
    im2 = ax[1].imshow(saliency, aspect='auto', origin='lower', cmap='jet', alpha=0.7)
    ax[1].set_title(f"Anomaly Heatmap (Score: {prob:.3f})")
    ax[1].axis('off')
    plt.colorbar(im2, ax=ax[1])

    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def create_results_summary(results):
    """Create a formatted results summary with ONLY confidence (no probability)."""
    blocks = []

    for result in results:
        machine = result['Machine']
        status = result['Status']
        confidence = result['Confidence']

        block = f"### {status} — **{machine}**\n"
        block += f"- Confidence: **{confidence}**\n"

        if "PROBLEM FOUND" in status:
            block += "- Interpretation: The sound pattern is similar to known fault examples.\n"
            block += "- Recommendation: Immediate inspection is recommended.\n"
        elif "NORMAL" in status:
            block += "- Interpretation: The sound is within the normal range for this machine.\n"
            block += "- Recommendation: No immediate action required; continue routine monitoring.\n"
        elif "Error" in status:
            block += "- The model could not be loaded. Please check the deployment.\n"

        blocks.append(block)

    return "\n\n".join(blocks)


# --- 4. CORE INFERENCE LOGIC ---
def analyze_audio(audio_file, machine_choice, show_xai=True):
    if audio_file is None:
        return None, None, "Please upload an audio file to start the analysis."

    # 1. Preprocess
    spec, wave = preprocess_audio(audio_file)

    if spec is None:
        return None, None, "Error processing audio. Please check the file and try again."

    results = []
    xai_images = []

    machines_to_check = [machine_choice.lower()]

    # 2. Iterate models
    for m_name in machines_to_check:
        model, error = load_model_weights(m_name)

        if error:
            results.append({
                "Machine": m_name.upper(),
                "Status": f"Error: {error}",
                "Confidence": "0.0%",
                "RawProb": None,
                "Threshold": None
            })
            continue

        # Inference
        spec_device = spec.to(DEVICE)
        wave_device = wave.to(DEVICE)

        with torch.no_grad():
            logits = model(spec_device, wave_device)
            anomaly_score = torch.sigmoid(logits).item()
        threshold = THRESHOLDS[m_name]
        confidence_value = anomaly_score

        if anomaly_score >= threshold:
            status = "🔴 PROBLEM FOUND"
        else:
            status = "🟢 NORMAL"

        results.append({
            "Machine": m_name.upper(),
            "Status": status,
            "Confidence": f"{confidence_value:.2%}",
            "RawProb": anomaly_score,
            "Threshold": threshold
        })

        if show_xai:
            xai_img = generate_xai_plot_matplotlib(model, spec.cpu(), wave.cpu(), m_name, anomaly_score)
            xai_images.append(xai_img)

    summary = create_results_summary(results)

    primary_xai = xai_images[0] if xai_images else None

    waveform_plot = create_audio_waveform_plot(wave, sample_rate=SAMPLE_RATE)

    return primary_xai, waveform_plot, summary


# --- 5. GRADIO UI ---
custom_css = """
.gradio-container {
    --layout-max-width: 1600px !important;
    max-width: 1600px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 0 8px !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
    font-size: 19px !important;
}

.gradio-container label,
.gradio-container .gr-input-info,
.gradio-container .input-info,
.gradio-container .gradio-html p {
    font-size: 1.1rem !important;
}

.gradio-container .tab-nav button,
.gradio-container .tabitem,
.gradio-container .gradio-tabs button {
    font-size: 1.15rem !important;
    font-weight: 600 !important;
}

.step-container,
.results-section,
.responsive-card,
.info-box,
.gradio-tabitem {
    font-size: 1.08rem !important;
    line-height: 1.7 !important;
}

.results-section p,
.results-section li,
.results-section h3,
.results-section h4 {
    font-size: 1.08rem !important;
}

.responsive-card p,
.responsive-card li {
    font-size: 1.08rem !important;
}

/* Mobile-first responsive design */
@media (max-width: 768px) {
    .gradio-container {
        padding: 0 6px !important;
        font-size: 18px !important;
    }
    .responsive-row {
        flex-direction: column !important;
    }
    .responsive-col {
        flex: 1 1 100% !important;
        width: 100% !important;
    }
    .responsive-card {
        margin-bottom: 16px !important;
        padding: 16px !important;
    }
    .step-container {
        padding: 14px !important;
    }
    .plot-container {
        width: 100% !important;
    }
}

/* Header */
.header {
    background: linear-gradient(135deg, #1a2980 0%, #26d0ce 100%);
    padding: 2.4rem;
    border-radius: 12px;
    color: white;
    margin-bottom: 2.4rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(26, 41, 128, 0.15);
}

.header h1 {
    margin: 0;
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: -0.5px;
}

.header h3 {
    margin: 0.75rem 0 0 0;
    font-weight: 500;
    opacity: 0.95;
    font-size: 1.6rem;
}

.header p {
    margin: 1.2rem auto 0 auto;
    opacity: 0.9;
    max-width: 720px;
    line-height: 1.7;
    font-size: 1.15rem;
}

/* Responsive steps layout */
.steps-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 22px;
    margin-bottom: 2.2rem;
}

.step-container {
    background: white;
    border-radius: 12px;
    padding: 1.8rem;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    border: 1px solid #eaeaea;
    transition: box-shadow 0.2s;
}

.step-container:hover {
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
}

.step-number {
    display: inline-block;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    text-align: center;
    line-height: 30px;
    font-weight: bold;
    margin-right: 12px;
    font-size: 1rem;
}

.step-title {
    font-size: 1.4rem;
    font-weight: 600;
    color: #333;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
}

/* Audio input styling */
.audio-input-container {
    background: #f8f9fa;
    border-radius: 10px;
    padding: 1.1rem;
    margin-bottom: 0;
    border: none;
}

.audio-input-container:hover {
    background: #f0f2f5;
}

/* Machine descriptions */
.machine-desc-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 1rem;
}

.machine-desc-item {
    background: #f8f9fa;
    padding: 12px;
    border-radius: 8px;
    font-size: 1.05rem;
    border-left: 3px solid #667eea;
}

/* Button styling */
.analyze-btn {
    background: linear-gradient(135deg, #1a2980 0%, #26d0ce 100%) !important;
    color: white !important;
    border: none !important;
    padding: 1.1rem 2.2rem !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    font-size: 1.15rem !important;
    transition: all 0.3s ease !important;
    margin-top: 1.2rem !important;
    width: 100%;
}

.analyze-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(26, 41, 128, 0.25);
}

/* Results section */
.results-section {
    background: white;
    border-radius: 12px;
    padding: 2.2rem;
    margin-top: 2.4rem;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
}

.results-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 22px;
    margin-top: 1.2rem;
}

/* Plot styling */
.plot-container {
    background: white;
    padding: 1.1rem;
    border-radius: 10px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    max-height: 360px;
    overflow: hidden;
}

.plot-container .gr-plot {
    border: none !important;
}

/* Info box under visualizations */
.info-box {
    background: #f8f9fa;
    padding: 1.1rem;
    border-radius: 8px;
    margin-top: 1rem;
    font-size: 1.05rem;
}

/* Tab styling */
.gradio-tabs {
    border: none !important;
    background: transparent !important;
}

.gradio-tabitem {
    background: white !important;
    border-radius: 12px !important;
    padding: 1.7rem !important;
    border: 1px solid #eaeaea !important;
    margin-top: 0.6rem !important;
}

/* Generic responsive cards & rows */
.responsive-card {
    background: white;
    border-radius: 12px;
    padding: 1.7rem;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}

.responsive-row {
    display: flex;
    flex-wrap: wrap;
    gap: 22px;
    margin-bottom: 22px;
}

.responsive-col {
    flex: 1;
}

/* Footer */
.footer {
    text-align: center;
    color: #666;
    font-size: 1rem;
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid #eaeaea;
}

.gr-audio .gr-label {
    display: none !important;
}

.gr-plot .gr-label {
    display: none !important;
}

/* Dark mode support */
.dark .step-container {
    background: #1f2933 !important;
    border-color: #4b5563 !important;
}

.dark .audio-input-container {
    background: #111827 !important;
}

.dark .machine-desc-item {
    background: #111827 !important;
    border-left-color: #60a5fa !important;
    color: #e5e7eb !important;
}

.dark .results-section {
    background: #111827 !important;
    border-color: #4b5563 !important;
}

.dark .plot-container {
    background: #111827 !important;
}

.dark .gradio-tabitem {
    background: #111827 !important;
    border-color: #4b5563 !important;
}

.dark .responsive-card {
    background: #111827 !important;
    border-color: #4b5563 !important;
}

.dark .responsive-card *,
.dark .results-section *,
.dark .step-container *,
.dark .plot-container * {
    color: #e5e7eb !important;
}

.dark .info-box {
    background: #111827 !important;
    color: #e5e7eb !important;
}

.dark .info-box li {
    color: #e5e7eb !important;
}

.dark .footer {
    color: #9ca3af !important;
}

.dark .header p {
    color: #e5e7eb !important;
}

/* Extra compact mobile views */
@media (max-width: 480px) {
    .header {
        padding: 1.6rem 1.1rem;
    }
    
    .header h1 {
        font-size: 2.4rem;
    }
    
    .step-container {
        padding: 1.2rem;
    }
    
    .gradio-tabitem {
        padding: 1.2rem !important;
    }
    
    .steps-grid {
        grid-template-columns: 1fr;
    }
}
"""

with gr.Blocks(title="MechaFault - Acoustic Machine Anomaly Detection") as demo:
    # Header Section
    gr.HTML("""
    <div class="header">
        <h1>🏭 MechaFault</h1>
        <h3>Acoustic Machine Anomaly Detection System</h3>
        <p>Upload machine audio to detect potential faults using AI-powered acoustic analysis.</p>
        <p style="font-size: 1.05rem; margin-top: 1rem; opacity: 0.85; font-style: italic;">
            This is a demonstration project only. Results may not be fully accurate and should not be used for critical safety decisions.
        </p>
    </div>
    """)
    
    # Steps Section
    with gr.Column(elem_classes="steps-grid"):
        with gr.Column(elem_classes="step-container"):
            gr.HTML('<div class="step-title"><span class="step-number">1</span> Upload Audio File</div>')
            gr.HTML("""
            <div style="margin-bottom: 1rem; font-size: 1.08rem; color: #555;">
                <p><b>Supported formats:</b> .wav .mp3 .m4a .flac</p>
                <p><i>Recommended: 2–10 seconds of steady machine operation</i></p>
            </div>
            """)
            
            with gr.Column(elem_classes="audio-input-container"):
                audio_input = gr.Audio(
                    type="filepath",
                    sources=["upload", "microphone"],
                    show_label=False,
                    elem_id="audio_input"
                )
        
        with gr.Column(elem_classes="step-container"):
            gr.HTML('<div class="step-title"><span class="step-number">2</span> Select Machine Type</div>')
            
            machine_choice = gr.Radio(
                choices=["fan", "pump", "slider", "valve"],
                value="fan",
                show_label=False,
                info="Choose the machine that matches the recorded audio"
            )
            
            gr.HTML("""
            <div style="margin-top: 1rem;">
                <p style="font-weight: 600; margin-bottom: 0.5rem; color: #333;">Machine Descriptions:</p>
                <div class="machine-desc-grid">
                    <div class="machine-desc-item">
                        <strong>Fan:</strong><br>
                        Cooling fans, blowers, exhaust systems
                    </div>
                    <div class="machine-desc-item">
                        <strong>Pump:</strong><br>
                        Centrifugal pumps, hydraulic systems
                    </div>
                    <div class="machine-desc-item">
                        <strong>Slider:</strong><br>
                        Linear actuators, CNC slides
                    </div>
                    <div class="machine-desc-item">
                        <strong>Valve:</strong><br>
                        Solenoid valves, control valves
                    </div>
                </div>
            </div>
            """)
    
    # Analyze Button
    with gr.Row():
        analyze_btn = gr.Button(
            "🚀 Start Analysis",
            variant="primary",
            elem_classes="analyze-btn",
            scale=1
        )
    
    # Results Section
    with gr.Column(elem_classes="results-section"):
        gr.Markdown("## 📊 Analysis Results")
        
        with gr.Tabs() as tabs:
            with gr.TabItem("📋 Results Overview"):
                summary_output = gr.Markdown(
                    "### Ready for Analysis\n"
                    "Upload an audio file and select the machine type, then click **Start Analysis** to begin."
                )
            
            # Visualization Tab
            with gr.TabItem("🔍 Visualizations"):
                with gr.Column():
                    with gr.Row(elem_classes="responsive-row"):
                        with gr.Column(elem_classes="responsive-col"):
                            gr.Markdown("#### XAI Visualization")
                            xai_plot = gr.Image(
                                type="pil",
                                show_label=False,
                                elem_classes="plot-container"
                            )
                        with gr.Column(elem_classes="responsive-col"):
                            gr.Markdown("#### Audio Waveform")
                            waveform_plot = gr.Plot(
                                show_label=False,
                                elem_classes="plot-container"
                            )
                    
                    gr.Markdown("""
                        <div class="info-box">
                            <p><strong>How to interpret these visualizations:</strong></p>
                            <ul style="margin-bottom: 0;">
                                <li><strong>Waveform</strong> shows sound amplitude over time.</li>
                                <li><strong>XAI Heatmap</strong> highlights regions important for the AI's decision.</li>
                                <li><strong>Red/Yellow areas</strong> indicate potential fault-related patterns.</li>
                                <li><strong>Blue areas</strong> represent more normal operating patterns.</li>
                            </ul>
                        </div>
                        """)
            
            # Information Tab
            with gr.TabItem("ℹ️ User Guide"):
                with gr.Column():
                    with gr.Row(elem_classes="responsive-row"):
                        with gr.Column(elem_classes="responsive-card"):
                            gr.Markdown("### 🎤 Recording Tips")
                            gr.Markdown("""
                            1. **Environment**: Record in a quiet area  
                            2. **Distance**: Place microphone close to the machine  
                            3. **Duration**: Capture 2–3 seconds of steady operation  
                            4. **Background**: Avoid music and conversations  
                            5. **Format**: Use .wav files for best quality  
                            """)
                        
                        with gr.Column(elem_classes="responsive-card"):
                            gr.Markdown("### ⚙️ How It Works")
                            gr.Markdown("""
                            1. **Upload** your machine audio  
                            2. **Select** the machine type  
                            3. **Analyze** using the AI model  
                            4. **Review** results and confidence scores  
                            5. **Visualize** what the AI detected  
                            """)
                    
                    with gr.Row(elem_classes="responsive-row"):
                        with gr.Column(elem_classes="responsive-card"):
                            gr.Markdown("### 📈 Understanding Results")
                            gr.Markdown("""
                            - **🟢 NORMAL**: Machine operating within expected parameters  
                            - **🔴 PROBLEM FOUND**: Potential anomaly detected above the internal threshold  
                            - **Confidence Score**: How certain the AI is of its assessment  
                            """)

    # Footer
    gr.HTML("""
    <div class="footer">
        <hr style="margin-bottom: 1rem; opacity: 0.3;">
        <p>MechaFault - Demonstration System | Acoustic Anomaly Detection for Industrial Machines</p>
        <p style="font-size: 1rem; opacity: 0.7; margin-top: 0.5rem;">
            This tool is for demonstration purposes only. Always consult with qualified engineers for safety-critical decisions.
        </p>
    </div>
    """)
    
    # Event Handler
    analyze_btn.click(
        fn=analyze_audio,
        inputs=[audio_input, machine_choice],
        outputs=[xai_plot, waveform_plot, summary_output]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        css=custom_css,
        theme=gr.themes.Soft()
    )