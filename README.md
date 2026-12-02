# Reconnaissance de panneaux routiers : HOG + SVM

Classification des 43 classes de panneaux du dataset **GTSRB** (German Traffic Sign
Recognition Benchmark) avec des descripteurs **HOG** et un **SVM**, puis détection en
temps réel sur webcam ou vidéo.

## Résultats (jeu de Test, 12 630 images)

| Modèle | Accuracy |
|---|---|
| HOG + SVM linéaire | 92,78 % |
| HOG + Random Forest (200 arbres) | 92,98 % |
| **HOG + PCA(150) + SVM RBF** | **94,97 %** |
| HOG + couleur + SVM RBF | 94,97 % (aucun gain) |

- Prétraitement : recadrage sur le ROI → 32x32 → niveaux de gris → CLAHE
- HOG : 9 orientations, cellules 4x4, blocs 2x2 → 1 764 valeurs par image
- Réglage des hyperparamètres sur une validation **découpée par track** (pas de fuite
  entre images d'un même panneau physique)
- Classes les plus difficiles : triangles à petit pictogramme (27 piétons, 30 neige, 23 chaussée glissante)

![Matrice de confusion](confusion_meilleur_modele.png)

## Installation

Python 3.10 à 3.12.

```bash
git clone https://github.com/<ton-utilisateur>/traffic_sign.git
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
| `video_detection.py` | Détection temps réel (webcam ou fichier vidéo) |

```bash
python features.py
python compare_modeles.py
python video_detection.py              # webcam
python video_detection.py route.mp4    # fichier vidéo
```

## Détection vidéo

Les candidats sont repérés par segmentation couleur (rouge / bleu en HSV), puis classés
par le SVM. Une détection n'est affichée que si la confiance dépasse 60 %.

**Limites :** les panneaux sans rouge ni bleu (12 route prioritaire, 6 / 32 / 41 / 42
panneaux de fin) ne sont pas détectés.