# Détecteur de cartes Pokémon (vrai / contrefaçon)

Classifieur d'images binaire en **transfer learning** (EfficientNet-B0), fourni en
**deux implémentations équivalentes** : Keras 3 et PyTorch. Convention commune :
`real = 0`, `fake = 1`, donc la sortie se lit comme **P(contrefaçon)**.

## Structure

```
pokemon-card-detector/
├── data/                      # tes images : data/<split>/<classe>/*.jpg
│   ├── train/{real,fake}/
│   └── val/{real,fake}/
├── utils/make_demo_data.py    # génère un jeu SYNTHÉTIQUE pour tester la chaîne
├── keras_version/   {model,train,predict}.py
└── pytorch_version/ {model,train,predict}.py   # predict Keras inclut Grad-CAM
```

## Installation

```bash
pip install -r requirements.txt
```

## Démarrage rapide (données de démo, hors-ligne)

```bash
python utils/make_demo_data.py                       # crée data/ synthétique
cd keras_version
python train.py --weights none --img-size 96 --epochs-head 1 --epochs-finetune 0
python predict.py --model ../models/keras_card_detector.keras \
                  --image ../data/val/fake/fake_0000.jpg --gradcam cam.png
```

## Entraînement réel

1. Remplace `data/` par tes vraies photos (`train/real`, `train/fake`, `val/real`, `val/fake`).
2. Lance, avec backbone pré-entraîné ImageNet (téléchargé au 1er run) :

```bash
# Keras
cd keras_version && python train.py --epochs-head 8 --epochs-finetune 12
# PyTorch
cd pytorch_version && python train.py --epochs-head 8 --epochs-finetune 12
```

Métriques suivies : **AUC, precision, recall**, accuracy. Pour de la détection de
fraude, surveille surtout le **recall sur la classe `fake`** (ne pas rater de faux)
et l'**AUC** (robuste au déséquilibre des classes).

## Le vrai défi : les données

Le code est la partie facile. Le facteur limitant est le **jeu de fausses cartes**.
Pistes : scans de tes propres cartes (réelles), annonces de proxies/fakes, achats
contrôlés. Soigne surtout les **macro-photos** (texture d'impression, rosette de
trame, hologramme, dos de la carte) — c'est là que la contrefaçon se voit.

## Limites

Un classifieur sur **une photo** ne remplace pas l'authentification physique
(poids, test à la lumière, structure du carton). Vois-le comme un **pré-filtre** :
il généralise mal à des conditions de prise de vue différentes du jeu d'entraînement.
Voir les méthodes alternatives (anomaly detection, métriques) dans la discussion.
