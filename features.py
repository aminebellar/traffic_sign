import os
import time
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

DATA = "gtsrb"
PPC = (4, 4)          # taille des cellules HOG
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def pretraiter(img, x1=None, y1=None, x2=None, y2=None):
    """(ROI) -> 32x32 -> gris -> CLAHE. Le ROI est optionnel (utile pour la vidéo)."""
    if x1 is not None:
        img = img[y1:y2 + 1, x1:x2 + 1]
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return clahe.apply(gray)


def hog_features(gray):
    return hog(gray, orientations=9, pixels_per_cell=PPC,
               cells_per_block=(2, 2), block_norm="L2-Hys")


def extraire(csv_name):
    df = pd.read_csv(os.path.join(DATA, csv_name))
    X, t0 = [], time.time()
    lignes = zip(df["Path"], df["Roi.X1"], df["Roi.Y1"], df["Roi.X2"], df["Roi.Y2"])
    for i, (path, x1, y1, x2, y2) in enumerate(lignes):
        img = cv2.imread(os.path.join(DATA, path))
        X.append(hog_features(pretraiter(img, x1, y1, x2, y2)))
        if (i + 1) % 5000 == 0:
            print(f"  {csv_name} : {i + 1}/{len(df)}  ({time.time() - t0:.0f} s)")
    return np.array(X, dtype=np.float32), df["ClassId"].values


if __name__ == "__main__":
    print("Extraction HOG du Train...")
    X_train, y_train = extraire("Train.csv")
    print("Extraction HOG du Test...")
    X_test, y_test = extraire("Test.csv")

    np.savez("features_hog.npz", X_train=X_train, y_train=y_train,
             X_test=X_test, y_test=y_test)
    print("Sauvegardé : features_hog.npz")
    print("X_train :", X_train.shape, "| X_test :", X_test.shape)