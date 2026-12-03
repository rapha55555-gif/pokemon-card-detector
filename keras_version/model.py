"""Modèle Keras 3 (transfer learning EfficientNetB0) pour détecter les fausses cartes.

Convention de classes : real = 0, fake = 1.
=> la sortie sigmoïde du modèle se lit directement comme P(contrefaçon).
"""
import keras
from keras import layers

IMG_SIZE = 224
CLASS_NAMES = ["real", "fake"]  # l'ordre fixe les indices : real=0, fake=1


def build_augmentation() -> keras.Sequential:
    """Augmentations appliquées uniquement à l'entraînement (no-op en inférence).

    NB : on reste sur des transformations 'douces'. La couleur/saturation est un
    indice fort de contrefaçon, donc on ne la dénature pas trop agressivement.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
            layers.RandomBrightness(0.10),
        ],
        name="augmentation",
    )


def build_model(img_size: int = IMG_SIZE, dropout: float = 0.3, weights: str | None = "imagenet"):
    """Construit le classifieur binaire.

    weights="imagenet" : backbone pré-entraîné (recommandé, nécessite un accès
    réseau au 1er appel). weights=None : poids aléatoires (utile hors-ligne / debug).
    """
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = build_augmentation()(inputs)
    # EfficientNet attend des pixels bruts dans [0, 255] : la normalisation est
    # intégrée au backbone, donc PAS de Rescaling ici.
    base = keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_tensor=x, pooling="avg"
    )
    base.trainable = False  # Phase 1 : extracteur de features gelé
    x = layers.Dropout(dropout, name="head_dropout")(base.output)
    outputs = layers.Dense(1, activation="sigmoid", name="prob_fake")(x)
    return keras.Model(inputs, outputs, name="pokemon_card_detector")


def set_finetuning(model: keras.Model) -> None:
    """Phase 2 : dégèle tout le réseau SAUF la BatchNorm.

    Garder la BatchNorm gelée (stats ImageNet) est la bonne pratique pour
    fine-tuner EfficientNet sur un petit jeu de données.
    """
    for layer in model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
