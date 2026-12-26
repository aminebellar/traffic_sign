"""Mesure le temps de prédiction du CNN sur le jeu de test (sans réentraîner).

Prérequis : cnn_best.pt et images_32.npz (créés par train_cnn.py).
    python mesure_cnn.py
"""
import time

import numpy as np
import torch

from cnn_model import charger_modele
from train_cnn import predire

device = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load("images_32.npz", allow_pickle=True)
X_test, y_test = d["X_test"], d["y_test"]
modele = charger_modele("cnn_best.pt", device)

predire(modele, X_test[:512], device)          # échauffement (non compté)

temps = []
for _ in range(3):
    t0 = time.time()
    pred = predire(modele, X_test, device)
    temps.append(time.time() - t0)

t = float(np.median(temps))
print(f"Appareil : {device}")
print(f"Prédiction sur {len(X_test)} images : {t:.1f} s (médiane de 3 essais)")
print(f"Soit {1000 * t / len(X_test):.2f} ms par image")
print(f"Accuracy : {(pred == y_test).mean() * 100:.2f} %")