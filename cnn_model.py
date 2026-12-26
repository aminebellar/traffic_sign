import torch
import torch.nn as nn

N_CLASSES = 43


def bloc(c_in, c_out, drop):
    """2 convolutions 3x3 + BatchNorm + ReLU, puis MaxPool et Dropout."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(drop),
    )


class SignNet(nn.Module):
    """Petit CNN pour des images 32x32 RGB -> 43 classes (~0,82 M de paramètres)."""

    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            bloc(3, 32, 0.1),     # 32 -> 16
            bloc(32, 64, 0.2),    # 16 -> 8
            bloc(64, 128, 0.3),   # 8  -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Même prétraitement partout (entraînement, test, vidéo) : RGB, 32x32, valeurs 0..1
def preparer_image(img_bgr):
    """Image BGR (uint8, taille quelconque) -> tableau float32 (3, 32, 32) en RGB."""
    import cv2
    import numpy as np
    small = cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)


def charger_modele(chemin="cnn_best.pt", device="cpu"):
    modele = SignNet().to(device)
    modele.load_state_dict(torch.load(chemin, map_location=device))
    return modele.eval()