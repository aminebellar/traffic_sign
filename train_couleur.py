import os
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score

DATA = "gtsrb"
N_HOG = 1764

h = np.load("features_hog.npz")
c = np.load("features_couleur.npz")
y, y_test = h["y_train"], h["y_test"]


def assembler(X_hog, X_coul, poids):
    """HOG + couleur, la couleur multipliée par un poids (son importance)."""
    return np.hstack([X_hog, poids * X_coul])


def creer_modele():
    # PCA seulement sur la partie HOG, la couleur passe telle quelle
    prep = ColumnTransformer([
        ("hog", PCA(n_components=150, random_state=0), slice(0, N_HOG)),
        ("couleur", "passthrough", slice(N_HOG, None)),
    ])
    return Pipeline([("prep", prep),
                     ("svm", SVC(kernel="rbf", C=10, gamma="scale", cache_size=1000))])


# ------------------------------------------------------------
# 1. Choix du poids de la couleur sur la validation (par track)
# ------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "Train.csv"))
tracks = df["Path"].str.split("/").str[-1].str[:11]
tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
              .split(h["X_train"], y, groups=tracks))

resultats = []
for poids in [0, 1, 2, 4]:
    X = assembler(h["X_train"], c["C_train"], poids)
    m = creer_modele().fit(X[tr], y[tr])
    acc = accuracy_score(y[va], m.predict(X[va])) * 100
    print(f"  poids couleur = {poids}  ->  validation = {acc:.2f} %")
    resultats.append((acc, poids))

acc, best_w = max(resultats)
print(f"\nMeilleur poids : {best_w}  (validation = {acc:.2f} %)")

# ------------------------------------------------------------
# 2. Modèle final sur tout le Train, évaluation sur le Test
# ------------------------------------------------------------
final = creer_modele().fit(assembler(h["X_train"], c["C_train"], best_w), y)
pred = final.predict(assembler(h["X_test"], c["C_test"], best_w))
print(f"Accuracy Test HOG + couleur : {accuracy_score(y_test, pred) * 100:.2f} %"
      f"   (HOG seul : 94.97 %)")

# ------------------------------------------------------------
# 3. Avant / après sur les classes difficiles
# ------------------------------------------------------------
avant = joblib.load("svm_rbf_optimise.joblib").predict(h["X_test"])
classes = [23, 26, 27, 29, 30, 6, 41, 42]
f1_av = f1_score(y_test, avant, labels=classes, average=None)
f1_ap = f1_score(y_test, pred, labels=classes, average=None)
print("\nClasse   F1 HOG seul   F1 HOG+couleur")
for cl, a, b in zip(classes, f1_av, f1_ap):
    print(f"  {cl:>3}       {a:.3f}          {b:.3f}")

joblib.dump({"modele": final, "poids_couleur": best_w}, "svm_hog_couleur.joblib")
print("\nModèle sauvegardé : svm_hog_couleur.joblib")