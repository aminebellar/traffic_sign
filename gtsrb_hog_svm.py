import argparse
import os
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SIZE = 32  # imposee par le cahier des charges


# ----------------------------------------------------------------------------
# 1. Pretraitement
# ----------------------------------------------------------------------------
def preprocess(img_bgr, roi=None, use_clahe=True):
    """Recadrage optionnel (ROI), resize 32x32, niveaux de gris, contraste."""
    if roi is not None:
        x1, y1, x2, y2 = roi
        crop = img_bgr[y1:y2 + 1, x1:x2 + 1]
        if crop.size > 0:
            img_bgr = crop
    img = cv2.resize(img_bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    else:
        gray = cv2.equalizeHist(gray)
    return gray


# ----------------------------------------------------------------------------
# 2. HOG
# ----------------------------------------------------------------------------
def extract_hog(gray, ppc=4, orientations=9):
    return hog(gray, orientations=orientations,
               pixels_per_cell=(ppc, ppc), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True)


# ----------------------------------------------------------------------------
# Chargement du dataset
# ----------------------------------------------------------------------------
def load_split(data_dir, csv_name, use_roi, use_clahe, ppc):
    df = pd.read_csv(os.path.join(data_dir, csv_name))
    X, y = [], []
    for _, r in df.iterrows():
        img = cv2.imread(os.path.join(data_dir, r["Path"].replace("\\", "/")))
        if img is None:
            continue
        roi = (r["Roi.X1"], r["Roi.Y1"], r["Roi.X2"], r["Roi.Y2"]) if use_roi else None
        X.append(extract_hog(preprocess(img, roi, use_clahe), ppc))
        y.append(int(r["ClassId"]))
    return np.array(X, dtype=np.float32), np.array(y)


# ----------------------------------------------------------------------------
# 3. Modeles
# ----------------------------------------------------------------------------
def build_model(kind, C=0.1):
    if kind == "svm":
        return make_pipeline(StandardScaler(),
                             LinearSVC(C=C, dual=False, max_iter=3000))
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)


def tune_and_train(kind, X, y):
    """Choisit C (SVM) sur un split de validation, puis reentraine sur tout."""
    if kind != "svm":
        return build_model("rf").fit(X, y)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=42)
    best_c, best_acc = None, -1
    for C in [0.01, 0.1, 1.0]:
        acc = accuracy_score(yva, build_model("svm", C).fit(Xtr, ytr).predict(Xva))
        print(f"   C={C:<5} validation acc = {acc:.4f}")
        if acc > best_acc:
            best_c, best_acc = C, acc
    print(f"   -> meilleur C = {best_c}")
    return build_model("svm", best_c).fit(X, y)


def run_experiment(data_dir, kind, use_roi, use_clahe, ppc, report=False):
    t0 = time.time()
    Xtr, ytr = load_split(data_dir, "Train.csv", use_roi, use_clahe, ppc)
    Xte, yte = load_split(data_dir, "Test.csv", use_roi, use_clahe, ppc)
    print(f"   features: {Xtr.shape[1]} | train={len(ytr)} test={len(yte)}")
    model = tune_and_train(kind, Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    print(f"   TEST accuracy = {acc:.4f}  ({time.time() - t0:.0f}s)")
    if report:
        print(classification_report(yte, pred, digits=3))
        save_confusion(yte, pred)
    return model, acc


def save_confusion(y_true, y_pred, path="confusion_matrix.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 9))
    plt.imshow(cm, cmap="Blues")
    plt.title("Matrice de confusion (GTSRB, 43 classes)")
    plt.xlabel("Classe predite")
    plt.ylabel("Classe reelle")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   matrice de confusion sauvegardee : {path}")


def ablation(data_dir, kind):
    """Tableau d'ameliorations pour le rapport."""
    configs = [
        ("V1 baseline : image entiere, equalizeHist, HOG ppc=8", False, False, 8),
        ("V2 + recadrage ROI",                                    True,  False, 8),
        ("V3 + CLAHE",                                            True,  True,  8),
        ("V4 + HOG plus fin (ppc=4)",                             True,  True,  4),
    ]
    rows = []
    for name, roi, clahe, ppc in configs:
        print(f"\n== {name}")
        _, acc = run_experiment(data_dir, kind, roi, clahe, ppc)
        rows.append((name, acc))
    print("\n===== RESUME =====")
    for name, acc in rows:
        print(f"{acc * 100:6.2f} %  {name}")


# ----------------------------------------------------------------------------
# 4. Inference image / video
# ----------------------------------------------------------------------------
def candidate_boxes(frame):
    """Candidats panneaux par couleur (rouge / bleu) + forme quasi carree."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 70), (10, 255, 255)) | \
          cv2.inRange(hsv, (170, 90, 70), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 120, 70), (130, 255, 255))
    mask = cv2.morphologyEx(red | blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w > 25 and h > 25 and 0.7 < w / h < 1.4:
            boxes.append((x, y, w, h))
    return boxes


def run_video(source, model_file, ppc=4):
    model = joblib.load(model_file)
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        for (x, y, w, h) in candidate_boxes(frame):
            gray = preprocess(frame[y:y + h, x:x + w])
            cls = int(model.predict([extract_hog(gray, ppc)])[0])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"classe {cls}", (x, max(y - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Traffic Sign Recognition (q pour quitter)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="dossier du dataset GTSRB (Kaggle)")
    ap.add_argument("--model", choices=["svm", "rf"], default="svm")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--video", help="chemin video ou 0 pour la webcam")
    ap.add_argument("--model-file", default="best.joblib")
    a = ap.parse_args()

    if a.video is not None:
        run_video(a.video, a.model_file)
    elif a.ablation:
        ablation(a.data, a.model)
    else:
        print(f"== Entrainement final ({a.model}) : ROI + CLAHE + HOG ppc=4")
        mdl, _ = run_experiment(a.data, a.model, True, True, 4, report=True)
        joblib.dump(mdl, a.model_file)
        print(f"modele sauvegarde : {a.model_file}")