import os
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score

DATA = "gtsrb"

d = np.load("features_hog.npz")
X, y = d["X_train"], d["y_train"]
X_test, y_test = d["X_test"], d["y_test"]

# ------------------------------------------------------------
# 1. Découpage Train / Validation PAR TRACK
#    (même ordre que dans features.py, donc les lignes correspondent)
# ------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "Train.csv"))
tracks = df["Path"].str.split("/").str[-1].str[:11]     # ex. "00020_00000"
print("Nombre de tracks (panneaux physiques) :", tracks.nunique())

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr, va = next(gss.split(X, y, groups=tracks))
print(f"Entraînement : {len(tr)} images | Validation : {len(va)} images")

# ------------------------------------------------------------
# 2. Recherche de grille : nombre de composantes x C
# ------------------------------------------------------------
resultats = []
for n in [100, 150, 250]:
    pca = PCA(n_components=n, random_state=0).fit(X[tr])
    Xtr, Xva = pca.transform(X[tr]), pca.transform(X[va])
    for C in [5, 10, 30]:
        t0 = time.time()
        svm = SVC(kernel="rbf", C=C, gamma="scale", cache_size=1000).fit(Xtr, y[tr])
        acc = accuracy_score(y[va], svm.predict(Xva)) * 100
        print(f"  PCA={n:>3}  C={C:>2}  ->  validation = {acc:.2f} %  ({time.time() - t0:.0f} s)")
        resultats.append((acc, n, C))

acc, best_n, best_C = max(resultats)
print(f"\nMeilleurs réglages : PCA={best_n}, C={best_C}  (validation = {acc:.2f} %)")

# ------------------------------------------------------------
# 3. Réentraînement sur TOUT le Train, puis évaluation UNE fois sur le Test
# ------------------------------------------------------------
final = Pipeline([
    ("pca", PCA(n_components=best_n, random_state=0)),
    ("svm", SVC(kernel="rbf", C=best_C, gamma="scale", cache_size=1000)),
])
final.fit(X, y)
acc_test = accuracy_score(y_test, final.predict(X_test)) * 100
print(f"Accuracy sur le Test : {acc_test:.2f} %   (avant réglage : 94.97 %)")

joblib.dump(final, "svm_rbf_optimise.joblib")
print("Modèle sauvegardé : svm_rbf_optimise.joblib")