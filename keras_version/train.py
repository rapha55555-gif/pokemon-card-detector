"""Entraînement Keras en 2 phases : tête gelée puis fine-tuning.

Exemple (vraies données, backbone ImageNet) :
    python train.py --data ../data --epochs-head 8 --epochs-finetune 12

Test rapide hors-ligne (sans téléchargement de poids) :
    python train.py --data ../data --weights none \
        --img-size 96 --epochs-head 1 --epochs-finetune 0
"""
import argparse
from pathlib import Path

import keras
import tensorflow as tf

from model import build_model, set_finetuning, IMG_SIZE, CLASS_NAMES

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def count_images(directory: Path) -> int:
    return sum(1 for p in directory.rglob("*") if p.suffix.lower() in IMG_EXTS)


def make_datasets(data_dir: Path, img_size: int, batch_size: int):
    common = dict(
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,  # impose real=0, fake=1
        image_size=(img_size, img_size),
        batch_size=batch_size,
    )
    train_ds = keras.utils.image_dataset_from_directory(
        data_dir / "train", shuffle=True, seed=42, **common
    )
    val_ds = keras.utils.image_dataset_from_directory(
        data_dir / "val", shuffle=False, **common
    )
    return (
        train_ds.prefetch(tf.data.AUTOTUNE),
        val_ds.prefetch(tf.data.AUTOTUNE),
    )


def compute_class_weight(data_dir: Path) -> dict | None:
    n_real = count_images(data_dir / "train" / "real")
    n_fake = count_images(data_dir / "train" / "fake")
    if n_real == 0 or n_fake == 0:
        return None
    total = n_real + n_fake
    # pondération 'balanced' : compense un éventuel déséquilibre real/fake
    return {0: total / (2 * n_real), 1: total / (2 * n_fake)}


def metrics():
    return [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]


def main():
    p = argparse.ArgumentParser(description="Entraînement détecteur de cartes (Keras)")
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "keras_card_detector.keras")
    p.add_argument("--img-size", type=int, default=IMG_SIZE)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs-head", type=int, default=8)
    p.add_argument("--epochs-finetune", type=int, default=12)
    p.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    weights = None if args.weights == "none" else "imagenet"

    train_ds, val_ds = make_datasets(args.data, args.img_size, args.batch_size)
    class_weight = compute_class_weight(args.data)
    print(f"class_weight = {class_weight}")

    model = build_model(img_size=args.img_size, weights=weights)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(args.out), monitor="val_auc", mode="max", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-7
        ),
    ]

    # --- Phase 1 : on n'entraîne que la tête de classification ---
    print("\n=== Phase 1 : tête (backbone gelé) ===")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=metrics(),
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # --- Phase 2 : fine-tuning du backbone à faible learning rate ---
    if args.epochs_finetune > 0:
        print("\n=== Phase 2 : fine-tuning (BatchNorm gelée) ===")
        set_finetuning(model)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss="binary_crossentropy",
            metrics=metrics(),
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_finetune,
            class_weight=class_weight,
            callbacks=callbacks,
        )

    model.save(args.out)
    print(f"\nModèle sauvegardé : {args.out}")


if __name__ == "__main__":
    main()
