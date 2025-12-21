import torch
import torch.nn as nn
import timm

class DualBranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. Spectrogram Branch
        self.spectrogram_backbone = timm.create_model(
            'efficientnet_b0', 
            pretrained=True, 
            num_classes=0, 
            in_chans=8
        )
        
        # 2. Time Domain Branch
        self.time_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        
        # 3. Fusion Head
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