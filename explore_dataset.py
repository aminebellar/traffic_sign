import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = "gtsrb"  # mets ici le nom exact de ton dossier (gtsrb ou gtsbr)

train = pd.read_csv(os.path.join(DATA, "Train.csv"))

# ------------------------------------------------------------
# 1. Taille des images originales
# ------------------------------------------------------------
print("Largeur : min =", train["Width"].min(), "| max =", train["Width"].max(),
      "| moyenne =", round(train["Width"].mean(), 1))
print("Hauteur : min =", train["Height"].min(), "| max =", train["Height"].max(),
      "| moyenne =", round(train["Height"].mean(), 1))

# ------------------------------------------------------------
# 2. Nombre d'images par classe (déséquilibre ?)
# ------------------------------------------------------------
counts = train["ClassId"].value_counts().sort_index()
print("\nClasse la plus rare   :", counts.idxmin(), "->", counts.min(), "images")
print("Classe la plus fréquente :", counts.idxmax(), "->", counts.max(), "images")

plt.figure(figsize=(12, 4))
plt.bar(counts.index, counts.values)
plt.title("Nombre d'images par classe (Train)")
plt.xlabel("ClassId")
plt.ylabel("Nombre d'images")
plt.tight_layout()
plt.savefig("distribution_classes.png", dpi=120)

# ------------------------------------------------------------
# 3. Quelques images avec leur ROI (rectangle vert)
# ------------------------------------------------------------
sample = train.sample(10, random_state=1)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
    img = cv2.imread(os.path.join(DATA, r["Path"]))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.add_patch(plt.Rectangle((r["Roi.X1"], r["Roi.Y1"]),
                               r["Roi.X2"] - r["Roi.X1"],
                               r["Roi.Y2"] - r["Roi.Y1"],
                               fill=False, edgecolor="lime", linewidth=2))
    ax.set_title(f"classe {r['ClassId']}  ({r['Width']}x{r['Height']})", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("exemples_roi.png", dpi=120)

# ------------------------------------------------------------
# 4. Avant / après prétraitement (ROI + 32x32 + CLAHE)
# ------------------------------------------------------------
sample2 = train.sample(6, random_state=7)
fig, axes = plt.subplots(2, 6, figsize=(13, 5))
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
for i, (_, r) in enumerate(sample2.iterrows()):
    img = cv2.imread(os.path.join(DATA, r["Path"]))
    crop = img[r["Roi.Y1"]:r["Roi.Y2"] + 1, r["Roi.X1"]:r["Roi.X2"] + 1]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    norm = clahe.apply(gray)
    axes[0, i].imshow(gray, cmap="gray")
    axes[0, i].set_title("gris 32x32", fontsize=9)
    axes[0, i].axis("off")
    axes[1, i].imshow(norm, cmap="gray")
    axes[1, i].set_title("après CLAHE", fontsize=9)
    axes[1, i].axis("off")
plt.tight_layout()
plt.savefig("avant_apres_pretraitement.png", dpi=120)

plt.show()