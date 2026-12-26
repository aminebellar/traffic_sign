# Reconnaissance de panneaux routiers : HOG + SVM et CNN

Classification des 43 classes de panneaux du dataset **GTSRB** (German Traffic Sign
Recognition Benchmark) avec des descripteurs **HOG** et un **SVM**, comparés à un petit
**CNN** (PyTorch), puis détection en temps réel sur webcam ou vidéo.

## Résultats (jeu de Test, 12 630 images)

| Modèle | Accuracy |
|---|---|
| HOG + SVM linéaire | 92,78 % |
| HOG + Random Forest (200 arbres) | 92,98 % |
| HOG + PCA(150) + SVM RBF | 94,97 % |
| HOG + couleur + SVM RBF | 94,97 % (poids optimal de la couleur = 0 : aucun gain) |
| **CNN (`train_cnn.py`)** | **99,54 %** |

- Prétraitement HOG : recadrage sur le ROI → 32x32 → niveaux de gris → CLAHE
- HOG : 9 orientations, cellules 4x4, blocs 2x2 → 1 764 valeurs par image
- CNN : images RGB 32x32 recadrées sur le ROI, 3 blocs convolutifs (BatchNorm + Dropout),
  augmentation (rotation ±15°, zoom ±15 %, décalage ±5 %, luminosité / contraste),
  pas de retournement horizontal (les panneaux ont un sens)
- Réglage des hyperparamètres sur une validation **découpée par track** (pas de fuite
  entre images d'un même panneau physique), pour le SVM comme pour le CNN ; le Test n'est
  évalué qu'une fois à la fin
- Classes les plus difficiles (HOG) : triangles à petit pictogramme (27 piétons, 30 neige, 23 chaussée glissante)

![Matrice de confusion](confusion_meilleur_modele.png)

## Installation

Python 3.10 à 3.12.

```bash
git clone https://github.com/aminebellar/traffic_sign.git
cd traffic_sign
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## Données

Télécharger le dataset « GTSRB - German Traffic Sign Recognition Benchmark » sur Kaggle
et le dézipper dans `gtsrb/` :

```
traffic_sign/
└── gtsrb/
    ├── Train/
    ├── Test/
    ├── Train.csv
    └── Test.csv
```

## Utilisation (dans l'ordre)

| Script | Rôle |
|---|---|
| `check_dataset.py` | Vérifie l'organisation du dataset |
| `explore_dataset.py` | Statistiques et figures d'exploration |
| `explore_hog.py` | Visualisation du HOG |
| `features.py` | Extraction HOG de toutes les images → `features_hog.npz` (~7 min) |
| `train_svm.py` | SVM linéaire |
| `compare_modeles.py` | Compare SVM linéaire, SVM RBF et Random Forest |
| `tune_svm.py` | Réglage de C et de la PCA (validation par track) |
| `features_couleur.py` + `train_couleur.py` | Essai avec des descripteurs de couleur |
| `train_cnn.py` (+ `cnn_model.py`) | CNN avec augmentation → `cnn_best.pt` |
| `video_detection.py` | Détection temps réel (webcam ou fichier vidéo) |

```bash
python features.py
python compare_modeles.py
python tune_svm.py
python train_cnn.py                    # ~30 epochs ; GPU conseillé, sinon quelques minutes par epoch
python video_detection.py              # webcam
python video_detection.py route.mp4    # fichier vidéo
```

`train_cnn.py` lit les images une seule fois et les met en cache dans `images_32.npz`.
`--epochs 5` permet un essai rapide.

## Détection vidéo

Les candidats sont repérés par segmentation couleur (rouge / bleu en HSV), puis classés
par le SVM. Une détection n'est affichée que si la confiance dépasse 60 %.

**Limites :** les panneaux sans rouge ni bleu (12 route prioritaire, 6 / 32 / 41 / 42
panneaux de fin) ne sont pas détectés.