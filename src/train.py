import os
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torch.cuda.amp import GradScaler
from sklearn.model_selection import train_test_split

# Imports from other py files
from config import CONFIG
from dataset import HybridMachineAudioDataset
from model import DualBranchModel
from metrics import train_one_epoch, validate

warnings.filterwarnings("ignore")

def main():
    # Setup Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using Device: {device}")

    # --- Data Setup ---
    print(f"🔄 Initializing Hybrid Dataset for {CONFIG['machine_type']}...")
    
    full_dataset = HybridMachineAudioDataset(
        base_paths=CONFIG["data_paths"], 
        train=True
    )

    # Stratified Split
    indices = list(range(len(full_dataset)))
    labels = full_dataset.labels

    train_indices, val_indices = train_test_split(
        indices, 
        test_size=0.2, 
        stratify=labels, 
        random_state=42
    )

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    # Calculate Class Weights
    train_labels = [labels[i] for i in train_indices]
    normal_count = train_labels.count(0)
    abnormal_count = train_labels.count(1)

    print(f"\n📊 Training Distribution: Normal={normal_count}, Abnormal={abnormal_count}")

    # 1. WeightedRandomSampler
    class_counts = [normal_count, abnormal_count]
    weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    sample_weights = [weights[0].item() if l == 0 else weights[1].item() for l in train_labels]

    weighted_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )

    # 2. Pos Weight (Clip to 3.0 for stability)
    pos_weight = float(min(normal_count / (abnormal_count + 1e-6), 3.0))
    print(f"⚖️ Using pos_weight: {pos_weight:.2f}")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG["batch_size"], 
        sampler=weighted_sampler, 
        num_workers=2, 
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, 
        batch_size=CONFIG["batch_size"], 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True
    )

    # --- Model Setup ---
    model = DualBranchModel().to(device)
    print(f"🧠 Model Initialized for {CONFIG['machine_type']}.")

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    scaler = GradScaler()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)

    # --- Training Loop ---
    print(f"🚀 Starting Training for {CONFIG['machine_type'].upper()} (Combined Mode)...")

    EPOCHS = CONFIG["epochs"]
    PATIENCE = 4
    best_val_f1 = 0.0
    epochs_no_improve = 0
    training_history = []
    
    # Ensure working directory exists for saving
    os.makedirs("working", exist_ok=True)

    # Unique save name for Combined Fan Model
    base_save_path = f"working/model_{CONFIG['machine_type']}_combined_epoch_{{}}.pth"
    best_save_path = f"working/model_{CONFIG['machine_type']}_combined_best.pth"

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, train_auc, train_f1 = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, epoch)
        val_res = validate(model, val_loader, criterion, device, epoch)

        # Log History
        training_history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_f1_best': val_res["f1_best"]
        })

        print(f"\n[Epoch {epoch}]")
        print(f" Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f} | F1: {train_f1:.4f}")
        print(f" Val   -> Loss: {val_res['avg_loss']:.4f} | Acc: {val_res['acc']:.4f} | AUC: {val_res['auc']:.4f}")
        print(f" Val(best_t={val_res['best_t']:.2f}) -> F1: {val_res['f1_best']:.4f} | Prec: {val_res['prec_best']:.4f} | Rec: {val_res['rec_best']:.4f}")

        # Save Model
        state_dict = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "threshold": val_res["best_t"],
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_auc": train_auc,
            "train_f1": train_f1,
            "val_loss": val_res['avg_loss'],
            "val_f1": val_res["f1_best"],
            "val_auc": val_res["auc"],
            "val_acc": val_res["acc"],
            "val_precision": val_res["prec_best"],
            "val_recall": val_res["rec_best"],
            "machine_type": CONFIG["machine_type"]
        }
        torch.save(state_dict, base_save_path.format(epoch))

        # Save BEST Model
        if val_res["f1_best"] > best_val_f1:
            best_val_f1 = val_res["f1_best"]
            torch.save(state_dict, best_save_path)
            
            print(f"🏆 New Best Combined Model Saved! F1: {best_val_f1:.4f}\n")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve}/{PATIENCE} epochs.\n")

        # Scheduler
        scheduler.step(val_res["f1_best"])

        if epochs_no_improve >= PATIENCE:
            print(f"⏹ Early stopping. Best F1: {best_val_f1:.4f}")
            break

    print(f"\n✅ Finished. Best Combined F1 for {CONFIG['machine_type']}: {best_val_f1:.4f}")

if __name__ == "__main__":
    main()