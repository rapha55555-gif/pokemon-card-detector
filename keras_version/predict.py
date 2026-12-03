"""Inférence Keras sur une image + Grad-CAM optionnel (carte de chaleur des
zones qui ont 'trahi' la contrefaçon — utile pour comprendre la décision).

    python predict.py --model ../models/keras_card_detector.keras --image carte.jpg
    python predict.py --model ... --image carte.jpg --gradcam cam.png
"""
import argparse
from pathlib import Path

import numpy as np
import keras

from model import IMG_SIZE


def load_image(path: Path, img_size: int) -> np.ndarray:
    img = keras.utils.load_img(path, target_size=(img_size, img_size))
    # On garde l'échelle 0-255 (EfficientNet normalise en interne).
    return keras.utils.img_to_array(img)[None, ...]


def find_last_conv_layer(model: keras.Model):
    """Dernière couche à sortie spatiale (4D) = dernière feature map conv."""
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4:
            return layer
    raise ValueError("Aucune couche convolutive trouvée pour Grad-CAM.")


def grad_cam(model: keras.Model, x: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    conv_layer = find_last_conv_layer(model)
    grad_model = keras.Model(model.inputs, [conv_layer.output, model.output])
    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(x, training=False)
        score = pred[:, 0]  # P(fake)
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))      # importance par canal
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)  # combinaison pondérée
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def save_overlay(image_path: Path, cam: np.ndarray, out_path: Path, img_size: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = keras.utils.load_img(image_path, target_size=(img_size, img_size))
    plt.figure(figsize=(4, 4))
    plt.imshow(base)
    plt.imshow(np.array(keras.utils.array_to_img(cam[..., None]).resize((img_size, img_size))),
               cmap="jet", alpha=0.45)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Grad-CAM sauvegardé : {out_path}")


def main():
    p = argparse.ArgumentParser(description="Prédiction vrai/faux (Keras)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--gradcam", type=Path, default=None, help="chemin de sortie de la heatmap")
    args = p.parse_args()

    model = keras.models.load_model(args.model)
    img_size = model.input_shape[1] or IMG_SIZE
    x = load_image(args.image, img_size)

    prob_fake = float(model.predict(x, verbose=0)[0, 0])
    verdict = "CONTREFAÇON probable" if prob_fake >= args.threshold else "AUTHENTIQUE probable"
    print(f"P(contrefaçon) = {prob_fake:.3f}  ->  {verdict}")

    if args.gradcam is not None:
        cam = grad_cam(model, x)
        save_overlay(args.image, cam, args.gradcam, img_size)


if __name__ == "__main__":
    main()
