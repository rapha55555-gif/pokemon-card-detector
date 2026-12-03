# Counterfeit Pokémon Card Detector

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-blue)

A binary image classifier that estimates whether a Pokémon card photo shows a **real** or a **counterfeit** card. It uses transfer learning on **EfficientNet-B0** and comes in **two equivalent implementations**, Keras 3 and PyTorch, so the same pipeline can be compared across frameworks.

The model outputs **P(fake)** directly (`real = 0`, `fake = 1`). The Keras version can also produce a **Grad-CAM heatmap** showing which parts of the card drove the prediction.

> **Status:** the training and inference pipeline is complete and runs end to end on a synthetic demo dataset. No results on a real labelled dataset are published yet. Collecting good counterfeit photos is the limiting factor (see [Data](#data)).

## Pipeline

```mermaid
flowchart LR
    A["Card photo"] --> B["Augmentations<br/>flip, rotation, zoom,<br/>contrast (colour kept)"]
    B --> C["EfficientNet-B0<br/>ImageNet weights"]
    C --> D["Classification head<br/>P(fake)"]
    D --> E{"threshold"}
    E --> F["real / fake"]
    C -. "Keras version" .-> G["Grad-CAM heatmap<br/>which regions drove the decision"]
```

## Why this is interesting

- **Transfer learning in two phases.** First the ImageNet backbone is frozen and only the classification head is trained. Then the whole network is fine-tuned **with BatchNorm layers kept frozen**, which is the recommended practice for fine-tuning EfficientNet on a small dataset.
- **Augmentations that fit the task.** Flips, small rotations, zoom, contrast and brightness. Colour and saturation are barely changed, because print colour is one of the strongest clues of a fake.
- **Metrics that fit fraud detection.** The pipeline tracks AUC, precision, recall and accuracy. **Recall on the `fake` class** matters most (a missed fake costs more than a false alarm), and AUC still holds up when the classes are imbalanced.
- **Explainability.** Grad-CAM checks that the model looks at print texture, holograms and borders rather than at the background.

## Project structure

```
pokemon-card-detector/
├── data/                      # your images: data/<split>/<class>/*.jpg
│   ├── train/{real,fake}/
│   └── val/{real,fake}/
├── utils/make_demo_data.py    # generates a SYNTHETIC dataset to test the pipeline
├── keras_version/   {model,train,predict}.py   # predict.py includes Grad-CAM
└── pytorch_version/ {model,train,predict}.py
```

## Quick start (offline demo data)

```bash
pip install -r requirements.txt
python utils/make_demo_data.py            # creates a synthetic data/ folder

cd keras_version
python train.py --weights none --img-size 96 --epochs-head 1 --epochs-finetune 0
python predict.py --model ../models/keras_card_detector.keras \
                  --image ../data/val/fake/fake_0000.jpg --gradcam cam.png
```

## Training on real photos

Replace `data/` with your own photos (`train/real`, `train/fake`, `val/real`, `val/fake`), then run:

```bash
# Keras
cd keras_version && python train.py --epochs-head 8 --epochs-finetune 12
# PyTorch
cd pytorch_version && python train.py --epochs-head 8 --epochs-finetune 12
```

| Option | Default | Meaning |
|---|---|---|
| `--img-size` | 224 | Input resolution |
| `--batch-size` | 16 | Batch size |
| `--epochs-head` | 8 | Epochs with the backbone frozen |
| `--epochs-finetune` | 12 | Epochs of full fine-tuning |
| `--weights` | `imagenet` | `imagenet` (pretrained) or `none` (offline/debug) |

At inference time, `predict.py` takes `--threshold` (default 0.5) to trade recall against precision.

## Data

The code is the easy part: the hard part is the **counterfeit dataset**. What matters most are **macro photos** of print texture, halftone rosettes, holograms and the card back, because that is where fakes show.

## Limitations

A classifier working from **one photo** cannot replace physical authentication (weight, light test, card-stock structure). Treat it as a **pre-filter**. It will also generalise poorly to lighting and camera conditions that differ from its training set. Next steps: anomaly detection trained only on real cards, and a held-out test set photographed in different conditions.

## Tech stack

Python · Keras 3 / TensorFlow ≥ 2.16 · PyTorch ≥ 2.2 / torchvision · scikit-learn · NumPy · Pillow · Matplotlib
