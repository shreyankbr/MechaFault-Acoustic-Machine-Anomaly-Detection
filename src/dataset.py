import os
import glob
import random
import torch
import torchaudio
from torch.utils.data import Dataset

class HybridMachineAudioDataset(Dataset):
    def __init__(self, base_paths, sample_rate=16000, duration=2.0, train=True, add_noise_prob=0.3):
        """
        base_paths: List of folder paths to scan (0dB and -6dB)
        """
        self.base_paths = base_paths
        self.sample_rate = sample_rate
        self.duration = duration
        self.train = train
        self.add_noise_prob = add_noise_prob
        self.file_paths = []
        self.labels = []
        
        self._load_data()
        
        # SpecAugment transforms (applied to spectrogram)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=15)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=8)

    def _load_data(self):
        machine_ids = ["id_00", "id_02", "id_04", "id_06"]
        
        print(f"📂 Scanning {len(self.base_paths)} dataset sources...")
        
        for base_path in self.base_paths:
            if not os.path.exists(base_path):
                print(f"⚠️ Warning: Path not found: {base_path}")
                continue
            
            print(f"   -> Loading from: {base_path}")
            for machine_id in machine_ids:
                normal_search = os.path.join(base_path, machine_id, "normal", "*.wav")
                abnormal_search = os.path.join(base_path, machine_id, "abnormal", "*.wav")
                
                normal_files = glob.glob(normal_search)
                abnormal_files = glob.glob(abnormal_search)
                
                self.file_paths.extend(normal_files)
                self.labels.extend([0] * len(normal_files))
                
                self.file_paths.extend(abnormal_files)
                self.labels.extend([1] * len(abnormal_files))
                
        print(f"✅ Total Loaded: {len(self.file_paths)} files")
        print(f"   Normal: {self.labels.count(0)}")
        print(f"   Abnormal: {self.labels.count(1)}")

    def __len__(self):
        return len(self.file_paths)

    def _load_audio(self, file_path):
        try:
            waveform, sr = torchaudio.load(file_path)
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            target_length = int(self.sample_rate * self.duration)
            
            if waveform.shape[1] > target_length:
                max_start = waveform.shape[1] - target_length
                start = int(torch.randint(0, max_start + 1, (1,)).item())
                waveform = waveform[:, start:start + target_length]
            elif waveform.shape[1] < target_length:
                padding = target_length - waveform.shape[1]
                waveform = torch.nn.functional.pad(waveform, (0, padding))
                
            return waveform
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return torch.zeros(1, int(self.sample_rate * self.duration))

    def _waveform_to_spectrogram(self, waveform):
        spectrograms = []
        n_ffts = [512, 1024]
        n_mels_list = [32, 64]
        
        for n_fft, n_mels in zip(n_ffts, n_mels_list):
            for hop_factor in [4, 8]:
                spec = torchaudio.transforms.MelSpectrogram(
                    sample_rate=self.sample_rate,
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
                repeat_factor = 8 // multi_channel.shape[0] + 1
                multi_channel = multi_channel.repeat(repeat_factor, 1, 1)
            multi_channel = multi_channel[:8]
        else:
            spec = torchaudio.transforms.MelSpectrogram(sample_rate=self.sample_rate)(waveform)
            multi_channel = torch.nn.functional.interpolate(spec.unsqueeze(0), size=(64,128)).squeeze(0).repeat(8,1,1)
            
        return multi_channel

    def _maybe_add_noise(self, waveform):
        # Lower probability (0.3) because we have real -6dB data
        if random.random() < self.add_noise_prob:
            noise_level = torch.FloatTensor(1).uniform_(0.001, 0.005).item()
            noise = torch.randn_like(waveform) * noise_level
            return waveform + noise
        return waveform

    def __getitem__(self, idx):
        waveform = self._load_audio(self.file_paths[idx])
        
        if self.train:
            waveform = self._maybe_add_noise(waveform)
            
        spectrogram = self._waveform_to_spectrogram(waveform)
        
        if self.train and torch.rand(1) > 0.5:
            spectrogram = self.time_mask(spectrogram)
            if torch.rand(1) > 0.5:
                spectrogram = self.freq_mask(spectrogram)
                
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return spectrogram, waveform, label