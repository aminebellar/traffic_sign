import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

DATA = "gtsrb"

train = pd.read_csv(os.path.join(DATA, "Train.csv"))
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def pretraiter(r):
    """ROI -> 32x32 -> gris -> CLAHE (même chaîne qu'à l'étape 1)."""
    img = cv2.imread(os.path.join(DATA, r["Path"]))
    crop = img[r["Roi.Y1"]:r["Roi.Y2"] + 1, r["Roi.X1"]:r["Roi.X2"] + 1]
    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small, clahe.apply(gray)


# ------------------------------------------------------------
# 1. HOG sur une seule image : taille du vecteur
# ------------------------------------------------------------
r = train.iloc[0]
_, img = pretraiter(r)

vecteur = hog(img, orientations=9, pixels_per_cell=(8, 8),
              cells_per_block=(2, 2), block_norm="L2-Hys")
print("Image 32x32 -> vecteur HOG de", len(vecteur), "nombres")
print("10 premières valeurs :", vecteur[:10].round(3))

# ------------------------------------------------------------
# 2. Influence de la taille des cellules
# ------------------------------------------------------------
for ppc in [(4, 4), (8, 8)]:
    v = hog(img, orientations=9, pixels_per_cell=ppc,
            cells_per_block=(2, 2), block_norm="L2-Hys")
    print(f"pixels_per_cell={ppc} -> {len(v)} nombres")

# ------------------------------------------------------------
# 3. Visualisation : 4 classes différentes
# ------------------------------------------------------------
classes = [1, 14, 17, 33]   # 30 km/h, stop, sens interdit, tourner à droite
fig, axes = plt.subplots(3, 4, figsize=(11, 8))

for j, c in enumerate(classes):
    r = train[train["ClassId"] == c].iloc[10]
    couleur, img = pretraiter(r)
    _, hog_img = hog(img, orientations=9, pixels_per_cell=(4, 4),
                     cells_per_block=(2, 2), block_norm="L2-Hys",
                     visualize=True)
    hog_img = exposure.rescale_intensity(hog_img, in_range=(0, hog_img.max()))

    axes[0, j].imshow(cv2.cvtColor(couleur, cv2.COLOR_BGR2RGB))
    axes[0, j].set_title(f"classe {c}", fontsize=10)
    axes[1, j].imshow(img, cmap="gray")
    axes[1, j].set_title("gris + CLAHE", fontsize=10)
    axes[2, j].imshow(hog_img, cmap="gray")
    axes[2, j].set_title("HOG", fontsize=10)
    for i in range(3):
        axes[i, j].axis("off")

plt.tight_layout()
plt.savefig("visualisation_hog.png", dpi=120)
plt.show()