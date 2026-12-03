"""Inférence PyTorch sur une seule image.

    python predict.py --model ../models/pytorch_card_detector.pt --image carte.jpg
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from model import build_model, get_transforms, get_device, IMG_SIZE


def main():
    p = argparse.ArgumentParser(description="Prédiction vrai/faux (PyTorch)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    # Checkpoint produit par nous-mêmes -> weights_only=False est sûr ici.
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    img_size = ckpt.get("img_size", IMG_SIZE)

    model = build_model(weights=None)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    device = get_device()
    model.to(device)

    img = Image.open(args.image).convert("RGB")
    x = get_transforms(img_size, train=False)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_fake = torch.sigmoid(model(x).squeeze(1)).item()

    verdict = "CONTREFAÇON probable" if prob_fake >= args.threshold else "AUTHENTIQUE probable"
    print(f"P(contrefaçon) = {prob_fake:.3f}  ->  {verdict}")


if __name__ == "__main__":
    main()
