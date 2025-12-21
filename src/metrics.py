import numpy as np
import torch
from torch import amp
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score

def find_best_threshold(y_true, y_probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.01, 0.99, 99):
        f1 = f1_score(y_true, (y_probs > t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    epoch_loss = 0.0
    total_samples = 0
    all_labels, all_probs, all_preds = [], [], []

    for batch_idx, (spectrogram, waveform, labels) in enumerate(loader):
        batch_size = spectrogram.size(0)
        total_samples += batch_size

        spectrogram = spectrogram.to(device, non_blocking=True)
        waveform = waveform.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        optimizer.zero_grad()
        with amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu"):
            logits = model(spectrogram, waveform)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item() * batch_size

        probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)
        
        # Batch Accuracy
        batch_acc = (preds == labels.cpu().numpy().flatten()).mean()

        all_labels.extend(labels.cpu().numpy().flatten())
        all_probs.extend(probs)
        all_preds.extend(preds)

        if batch_idx % 100 == 0:
            print(f"Epoch {epoch} Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.4f} | Acc: {batch_acc:.4f}")

    avg_loss = epoch_loss / (total_samples + 1e-12)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    f1 = f1_score(all_labels, all_preds) if len(np.unique(all_preds)) > 1 else 0.0
    
    return avg_loss, acc, auc, f1

@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    epoch_loss = 0.0
    total_samples = 0
    all_labels, all_probs = [], []

    for spectrogram, waveform, labels in loader:
        batch_size = spectrogram.size(0)
        total_samples += batch_size

        spectrogram = spectrogram.to(device, non_blocking=True)
        waveform = waveform.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu"):
            logits = model(spectrogram, waveform)
            loss = criterion(logits, labels)

        epoch_loss += loss.item() * batch_size
        probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
        
        all_labels.extend(labels.cpu().numpy().flatten())
        all_probs.extend(probs)

    avg_loss = epoch_loss / (total_samples + 1e-12)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Metrics
    preds_05 = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds_05)
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0

    # Optimized Threshold Metrics
    best_t, best_f1 = find_best_threshold(all_labels, all_probs)
    preds_best = (all_probs > best_t).astype(int)
    prec_best = precision_score(all_labels, preds_best, zero_division=0)
    rec_best = recall_score(all_labels, preds_best, zero_division=0)

    return {
        "avg_loss": avg_loss,
        "acc": acc, "auc": auc,
        "best_t": best_t, "f1_best": best_f1, "prec_best": prec_best, "rec_best": rec_best
    }