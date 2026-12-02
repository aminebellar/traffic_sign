import time
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

d = np.load("features_hog.npz")
X_train, y_train = d["X_train"], d["y_train"]
X_test, y_test = d["X_test"], d["y_test"]


def evaluer(nom, modele, entrainer=True, temps_fit=None):
    if entrainer:
        print(f"\n--- {nom} : entraînement...")
        t0 = time.time()
        modele.fit(X_train, y_train)
        temps_fit = time.time() - t0
        print(f"    terminé en {temps_fit:.1f} s")
    t0 = time.time()
    pred = modele.predict(X_test)
    temps_pred = time.time() - t0
    acc = accuracy_score(y_test, pred) * 100

    rapport = classification_report(y_test, pred, output_dict=True, zero_division=0)
    f1 = {int(k): v["f1-score"] for k, v in rapport.items() if k.isdigit()}
    pires = sorted(f1.items(), key=lambda kv: kv[1])[:5]
    print(f"    accuracy = {acc:.2f} %  | pires classes :",
          ", ".join(f"{c} ({s:.2f})" for c, s in pires))
    return {"nom": nom, "fit": temps_fit, "pred": temps_pred, "acc": acc, "y_pred": pred}


resultats = []

# 1. SVM linéaire (déjà entraîné à l'étape 3)
lin = joblib.load("svm_lineaire.joblib")
resultats.append(evaluer("SVM linéaire", lin, entrainer=False, temps_fit=104.4))

# 2. PCA + SVM RBF
rbf = Pipeline([
    ("pca", PCA(n_components=150, random_state=0)),
    ("svm", SVC(kernel="rbf", C=10, gamma="scale", cache_size=1000)),
])
resultats.append(evaluer("PCA(150) + SVM RBF", rbf))
joblib.dump(rbf, "svm_rbf.joblib")

# 3. Random Forest
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
resultats.append(evaluer("Random Forest (200 arbres)", rf))
joblib.dump(rf, "random_forest.joblib")

# ------------------------------------------------------------
# Tableau récapitulatif
# ------------------------------------------------------------
print("\n" + "=" * 68)
print(f"{'Modèle':<28}{'Entraînement':>14}{'Prédiction':>13}{'Accuracy':>12}")
print("-" * 68)
for r in resultats:
    print(f"{r['nom']:<28}{r['fit']:>12.1f} s{r['pred']:>11.1f} s{r['acc']:>10.2f} %")
print("=" * 68)

# ------------------------------------------------------------
# Matrice de confusion du meilleur modèle
# ------------------------------------------------------------
best = max(resultats, key=lambda r: r["acc"])
cm = confusion_matrix(y_test, best["y_pred"])
fig, ax = plt.subplots(figsize=(11, 10))
ConfusionMatrixDisplay(cm).plot(ax=ax, include_values=False, cmap="Blues")
ax.set_title(f"Matrice de confusion - {best['nom']} ({best['acc']:.2f} %)")
plt.tight_layout()
plt.savefig("confusion_meilleur_modele.png", dpi=120)
print(f"\nMeilleur modèle : {best['nom']}")
plt.show()