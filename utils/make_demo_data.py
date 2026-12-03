"""Génère un petit jeu de données SYNTHÉTIQUE pour tester toute la chaîne
sans avoir encore de vraies photos de cartes.

Les "real" et les "fake" sont rendus statistiquement séparables (teinte,
bruit, artefacts de compression, régularité de la bordure) afin que le
pipeline d'entraînement montre un signal. Ce ne sont PAS de vraies cartes :
remplace simplement le dossier data/ par tes propres images quand tu en as.

Usage :
    python utils/make_demo_data.py                 # 160 train + 40 val / classe
    python utils/make_demo_data.py --n-train 50 --n-val 10
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _card_real(size: int, rng: np.random.Generator) -> np.ndarray:
    """Carte 'authentique' : dégradé doux, faible bruit, bordure jaune nette."""
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack(
        [
            180 + 40 * np.sin(xx / w * np.pi),
            160 + 50 * np.cos(yy / h * np.pi),
            90 + 30 * np.sin((xx + yy) / (h + w) * np.pi),
        ],
        axis=-1,
    )
    img = base + rng.normal(0, 4, base.shape)  # bruit faible
    b = int(size * 0.06)
    for sl in (np.s_[:b], np.s_[-b:]):
        img[sl, :] = [230, 210, 60]
        img[:, sl] = [230, 210, 60]
    return np.clip(img, 0, 255).astype(np.uint8)


def _card_fake(size: int, rng: np.random.Generator) -> np.ndarray:
    """Carte 'contrefaçon' : teinte décalée, fort bruit, blocs de compression,
    bordure d'épaisseur irrégulière."""
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack(
        [
            140 + 40 * np.sin(xx / w * np.pi * 1.3),
            120 + 50 * np.cos(yy / h * np.pi * 1.3),
            130 + 40 * np.sin((xx + yy) / (h + w) * np.pi * 1.3),  # vire au bleu
        ],
        axis=-1,
    )
    img = base + rng.normal(0, 22, base.shape)  # fort bruit
    block = 8  # artefacts type JPEG bas débit
    for i in range(0, h, block):
        for j in range(0, w, block):
            img[i : i + block, j : j + block] += rng.normal(0, 10)
    b = int(size * 0.06) + int(rng.integers(-3, 4))
    b = max(b, 2)
    for sl in (np.s_[:b], np.s_[-b:]):
        img[sl, :] = [210, 200, 80]
        img[:, sl] = [210, 200, 80]
    return np.clip(img, 0, 255).astype(np.uint8)


def generate(out_dir: Path, n_train: int, n_val: int, size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    makers = {"real": _card_real, "fake": _card_fake}
    for split, n in (("train", n_train), ("val", n_val)):
        for cls, maker in makers.items():
            d = out_dir / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n):
                Image.fromarray(maker(size, rng)).save(d / f"{cls}_{k:04d}.jpg", quality=85)
    total = 2 * (n_train + n_val)
    print(f"OK : {total} images générées dans {out_dir}")


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parents[1] / "data"
    p = argparse.ArgumentParser(description="Générateur de données de démo")
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--n-train", type=int, default=160)
    p.add_argument("--n-val", type=int, default=40)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    generate(args.out, args.n_train, args.n_val, args.size, args.seed)
