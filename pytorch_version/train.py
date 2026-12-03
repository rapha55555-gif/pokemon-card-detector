"""Entraînement PyTorch en 2 phases : tête seule, puis fine-tuning avec BatchNorm gelée.

    python train.py --data ../data --epochs-head 8 --epochs-finetune 12

Sélection du meilleur modèle sur l'AUC de validation.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from model import build_model, get_transforms, get_device, IMG_SIZE

DESIRED = {"real": 0, "fake": 1}  # convention partagée avec la version Keras


def make_loader(split_dir: Path, img_size: int, batch_size: int, train: bool):
    ds = datasets.ImageFolder(str(split_dir), transform=get_transforms(img_size, train))
    # ImageFolder trie par ordre alphabétique (fake=0, real=1). On force real=0, fake=1.
    remap = {idx: DESIRED[cls] for cls, idx in ds.class_to_idx.items()}
    ds.samples = [(path, remap[t]) for path, t in ds.samples]
    ds.targets = [remap[t] for t in ds.targets]
    ds.imgs = ds.samples
    ds.class_to_idx = dict(DESIRED)
    ds.classes = ["real", "fake"]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=0)
    return ds, loader


def set_train_mode(model, freeze_bn: bool):
    """Mode entraînement. Avec des poids pré-entraînés, la BatchNorm reste gelée sur ses
    statistiques ImageNet (même choix que la version Keras : recommandé pour fine-tuner
    EfficientNet sur peu de données). Sans poids pré-entraînés (--weights none), il n'y a
    pas de statistiques à préserver : la BatchNorm s'entraîne normalement."""
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


def unfreeze_features(model, freeze_bn: bool):
    """Phase 2 : tout le réseau devient entraînable, sauf les poids de la BatchNorm si elle
    est gelée."""
    for module in model.features.modules():
        trainable = not (freeze_bn and isinstance(module, nn.BatchNorm2d))
        for param in module.parameters(recurse=False):
            param.requires_grad = trainable


def run_epoch(model, loader, device, criterion, optimizer, freeze_bn: bool = True):
    set_train_mode(model, freeze_bn)
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.float().to(device)
        optimizer.zero_grad()
        logits = model(x).squeeze(1)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
    return loss_sum / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        logits = model(x.to(device)).squeeze(1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    probs = np.concatenate(probs)
    ys = np.concatenate(ys)
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(ys, probs) if len(np.unique(ys)) > 1 else float("nan")
    return {
        "auc": auc,
        "accuracy": accuracy_score(ys, preds),
        "precision": precision_score(ys, preds, zero_division=0),
        "recall": recall_score(ys, preds, zero_division=0),
    }


def fmt(m):
    return (f"auc={m['auc']:.3f} acc={m['accuracy']:.3f} "
            f"prec={m['precision']:.3f} rec={m['recall']:.3f}")


def main():
    p = argparse.ArgumentParser(description="Entraînement détecteur de cartes (PyTorch)")
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "pytorch_card_detector.pt")
    p.add_argument("--img-size", type=int, default=IMG_SIZE)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs-head", type=int, default=8)
    p.add_argument("--epochs-finetune", type=int, default=12)
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device : {device}")

    train_ds, train_loader = make_loader(args.data / "train", args.img_size, args.batch_size, True)
    _, val_loader = make_loader(args.data / "val", args.img_size, args.batch_size, False)

    # pos_weight : compense le déséquilibre (la classe positive = fake = 1)
    n_fake = sum(t == 1 for t in train_ds.targets)
    n_real = sum(t == 0 for t in train_ds.targets)
    pos_weight = torch.tensor([n_real / max(n_fake, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(weights=None if args.weights == "none" else "imagenet").to(device)

    def save_if_best(metrics, best):
        score = metrics["auc"] if not np.isnan(metrics["auc"]) else metrics["accuracy"]
        if score > best:
            torch.save(
                {"state_dict": model.state_dict(), "img_size": args.img_size,
                 "class_names": ["real", "fake"]},
                args.out,
            )
            print(f"  -> nouveau meilleur ({score:.3f}), sauvegardé dans {args.out}")
            return score
        return best

    best = -1.0
    freeze_bn = args.weights == "imagenet"

    # --- Phase 1 : tête seule ---
    print("\n=== Phase 1 : tête (features gelées) ===")
    for param in model.features.parameters():
        param.requires_grad = False
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for e in range(args.epochs_head):
        loss = run_epoch(model, train_loader, device, criterion, opt, freeze_bn)
        m = evaluate(model, val_loader, device)
        print(f"[head {e+1}/{args.epochs_head}] loss={loss:.4f} | {fmt(m)}")
        best = save_if_best(m, best)

    # --- Phase 2 : fine-tuning complet ---
    if args.epochs_finetune > 0:
        print(f"\n=== Phase 2 : fine-tuning (BatchNorm {'gelée' if freeze_bn else 'entraînée'}) ===")
        unfreeze_features(model, freeze_bn)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        for e in range(args.epochs_finetune):
            loss = run_epoch(model, train_loader, device, criterion, opt, freeze_bn)
            m = evaluate(model, val_loader, device)
            print(f"[ft {e+1}/{args.epochs_finetune}] loss={loss:.4f} | {fmt(m)}")
            best = save_if_best(m, best)

    print(f"\nTerminé. Meilleur score = {best:.3f}. Modèle : {args.out}")


if __name__ == "__main__":
    main()
