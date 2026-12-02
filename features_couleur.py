import os
import time
import cv2
import numpy as np
import pandas as pd

DATA = "gtsrb"
GRID = 3      # 3x3 zones
BINS = 8      # 8 teintes (+1 case "sans couleur")


def couleur_features(crop_bgr):
    """Histogramme de teinte par zone sur le panneau recadré -> 81 nombres."""
    small = cv2.resize(crop_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = (hsv[..., 0].astype(int) + 10) % 180   # décalage : le rouge n'est plus coupé en deux
    s, v = hsv[..., 1], hsv[..., 2]
    colore = (s >= 70) & (v >= 50)             # sinon : blanc / noir / gris
    idx = np.where(colore, h * BINS // 180, BINS)

    feats = []
    for bande in np.array_split(idx, GRID, axis=0):
        for zone in np.array_split(bande, GRID, axis=1):
            hist = np.bincount(zone.ravel(), minlength=BINS + 1)
            feats.append(hist / zone.size)
    return np.concatenate(feats).astype(np.float32)


def extraire(csv_name):
    df = pd.read_csv(os.path.join(DATA, csv_name))
    X, t0 = [], time.time()
    lignes = zip(df["Path"], df["Roi.X1"], df["Roi.Y1"], df["Roi.X2"], df["Roi.Y2"])
    for path, x1, y1, x2, y2 in lignes:
        img = cv2.imread(os.path.join(DATA, path))
        X.append(couleur_features(img[y1:y2 + 1, x1:x2 + 1]))
    print(f"  {csv_name} : {len(df)} images en {time.time() - t0:.0f} s")
    return np.array(X)


if __name__ == "__main__":
    C_train = extraire("Train.csv")
    C_test = extraire("Test.csv")
    np.savez("features_couleur.npz", C_train=C_train, C_test=C_test)
    print("Sauvegardé : features_couleur.npz  |", C_train.shape, C_test.shape)