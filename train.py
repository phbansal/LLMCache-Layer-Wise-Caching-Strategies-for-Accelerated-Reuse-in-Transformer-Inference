# train.py
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm

from dataset import MRIDataset
from models import ClinPatchAD, Baseline3DCNN

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta_csv", type=str, default="metadata_preprocessed.csv")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--model", type=str, default="clinpatch", choices=["clinpatch", "cnn"])
    ap.add_argument("--num_classes", type=int, default=3)
    ap.add_argument("--device", type=str, default="cuda")
    return ap.parse_args()

def get_dataloaders(meta_csv, batch_size):
    train_ds = MRIDataset(meta_csv, split="train")
    val_ds   = MRIDataset(meta_csv, split="val")
    test_ds  = MRIDataset(meta_csv, split="test")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    test_dl  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_dl, val_dl, test_dl

def train_one_epoch(model, dl, optimizer, ce_loss, mse_loss, device, model_type):
    model.train()
    total_loss = 0.0

    for vols, clins, labels, mmse in tqdm(dl, desc="Train", leave=False):
        vols = vols.to(device)
        clins = clins.to(device)
        labels = labels.to(device)
        mmse = mmse.to(device)

        optimizer.zero_grad()

        if model_type == "clinpatch":
            logits, mmse_pred = model(vols, clins)
            loss_cls = ce_loss(logits, labels)
            loss_mmse = mse_loss(mmse_pred, mmse)
            loss = loss_cls + 0.1 * loss_mmse   # weight for MMSE task
        else:  # cnn baseline
            logits = model(vols)
            loss = ce_loss(logits, labels)

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * vols.size(0)

    return total_loss / len(dl.dataset)

def evaluate(model, dl, ce_loss, mse_loss, device, model_type, num_classes):
    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []
    total_loss = 0.0
    with torch.no_grad():
        for vols, clins, labels, mmse in dl:
            vols = vols.to(device)
            clins = clins.to(device)
            labels = labels.to(device)
            mmse = mmse.to(device)

            if model_type == "clinpatch":
                logits, mmse_pred = model(vols, clins)
                loss_cls = ce_loss(logits, labels)
                loss_mmse = mse_loss(mmse_pred, mmse)
                loss = loss_cls + 0.1 * loss_mmse
            else:
                logits = model(vols)
                loss = ce_loss(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            total_loss += loss.item() * vols.size(0)
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)

    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")

    # AUC (one-vs-rest) – will fail if you have only one class in labels
    try:
        if num_classes == 2:
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr")
    except ValueError:
        auc = np.nan

    avg_loss = total_loss / len(dl.dataset)
    return avg_loss, acc, f1_macro, auc

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_dl, val_dl, test_dl = get_dataloaders(args.meta_csv, args.batch_size)

    if args.model == "clinpatch":
        model = ClinPatchAD(
            in_channels=1,
            volume_size=(96, 128, 128),
            patch_size=(16, 16, 16),
            embed_dim=128,
            depth=4,
            num_heads=8,
            num_classes=args.num_classes,
            clinical_dim=3,
            use_clinical=True
        )
    else:
        model = Baseline3DCNN(in_channels=1, num_classes=args.num_classes)

    model.to(device)

    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_acc = 0.0
    best_path = f"best_{args.model}.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(
            model, train_dl, optimizer, ce_loss, mse_loss,
            device, args.model
        )
        val_loss, val_acc, val_f1, val_auc = evaluate(
            model, val_dl, ce_loss, mse_loss, device, args.model, args.num_classes
        )
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val   loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print("  Saved new best model.")

    # Final test evaluation
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_loss, test_acc, test_f1, test_auc = evaluate(
        model, test_dl, ce_loss, mse_loss, device, args.model, args.num_classes
    )
    print("=== Test Results ===")
    print(f"Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f} | AUC: {test_auc:.4f}")

if __name__ == "__main__":
    main()
