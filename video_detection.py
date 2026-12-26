import os
import sys
import time
import cv2
import numpy as np
import joblib
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from features import pretraiter, hog_features

# Source : rien = webcam, sinon un fichier  ->  python video_detection.py ma_video.mp4
SOURCE = sys.argv[1] if len(sys.argv) > 1 else 0
if isinstance(SOURCE, str) and SOURCE.isdigit():
    SOURCE = int(SOURCE)

SEUIL = 0.60                    # confiance minimale pour afficher une détection
MODELE = "svm_video.joblib"

NOMS = [
    "Limite 20", "Limite 30", "Limite 50", "Limite 60", "Limite 70",
    "Limite 80", "Fin limite 80", "Limite 100", "Limite 120", "Interdit depasser",
    "Interdit depasser PL", "Priorite intersection", "Route prioritaire", "Cedez le passage", "Stop",
    "Circulation interdite", "Interdit aux PL", "Sens interdit", "Danger", "Virage gauche",
    "Virage droite", "Double virage", "Chaussee cahoteuse", "Chaussee glissante", "Retrecissement",
    "Travaux", "Feux tricolores", "Pietons", "Enfants", "Cyclistes",
    "Neige / verglas", "Animaux sauvages", "Fin interdictions", "Tourner a droite", "Tourner a gauche",
    "Tout droit", "Tout droit ou droite", "Tout droit ou gauche", "Contourner par droite",
    "Contourner par gauche", "Giratoire", "Fin interdit depasser", "Fin interdit depasser PL",
]


def charger_modele():
    if os.path.exists(MODELE):
        return joblib.load(MODELE)
    print("Premier lancement : entraînement du SVM avec probabilités (1 à 3 min)...")
    d = np.load("features_hog.npz")
    m = Pipeline([
        ("pca", PCA(n_components=150, random_state=0)),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                    cache_size=1000, random_state=0)),
    ])
    m.fit(d["X_train"], d["y_train"])
    joblib.dump(m, MODELE)
    print("Modèle sauvegardé :", MODELE)
    return m


def candidats(frame):
    """Zones rouges ou bleues, à peu près carrées -> boîtes (x, y, w, h)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    rouge = cv2.inRange(hsv, (0, 100, 60), (10, 255, 255)) | \
            cv2.inRange(hsv, (160, 100, 60), (179, 255, 255))
    bleu = cv2.inRange(hsv, (100, 120, 50), (130, 255, 255))
    masque = rouge | bleu

    k = np.ones((5, 5), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, k)   # bouche les trous
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, k)    # enlève les petits points

    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = frame.shape[:2]
    boites = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 20 or h < 20 or w > W / 2 or h > H / 2:
            continue                                  # trop petit ou trop grand
        if not 0.75 <= w / h <= 1.33:
            continue                                  # pas assez carré
        if cv2.contourArea(cnt) / (w * h) < 0.35:
            continue                                  # forme trop "creuse" (ligne, bord...)
        boites.append((x, y, w, h))
    return boites, masque


modele = charger_modele()
cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    print("Impossible d'ouvrir la source :", SOURCE)
    sys.exit()

DELAI = 2.0          # secondes sans voir un panneau avant de le ré-annoncer
dernier_vu = {}      # classe -> dernier instant où le panneau a été vu

print("Appuie sur 'q' dans la fenêtre vidéo pour quitter.")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.time()

    if frame.shape[1] > 640:                          # on réduit pour aller plus vite
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
    hauteur, largeur = frame.shape[:2]

    boites, masque = candidats(frame)
    detections = {}                                   # classe -> meilleure confiance
    if boites:
        X = np.array([hog_features(pretraiter(frame[y:y + h, x:x + w]))
                      for x, y, w, h in boites])
        probas = modele.predict_proba(X)
        for (x, y, w, h), p in zip(boites, probas):
            c = int(np.argmax(p))
            if p[c] < SEUIL:
                continue
            detections[c] = max(detections.get(c, 0), p[c])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{NOMS[c]} {p[c]:.0%}", (x, max(y - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # --- Affichage dans le terminal (une fois par apparition) ---
    maintenant = time.time()
    for c, conf in detections.items():
        if maintenant - dernier_vu.get(c, 0) > DELAI:
            print(f"[{time.strftime('%H:%M:%S')}] Panneau détecté : {NOMS[c]} ({conf:.0%})")
        dernier_vu[c] = maintenant

    # --- Bande d'information en bas de la fenêtre ---
    if detections:
        texte = "Panneau : " + " | ".join(f"{NOMS[c]} ({conf:.0%})"
                                          for c, conf in detections.items())
    else:
        texte = "Aucun panneau detecte"
    cv2.rectangle(frame, (0, hauteur - 32), (largeur, hauteur), (0, 0, 0), -1)
    cv2.putText(frame, texte, (10, hauteur - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if detections else (180, 180, 180), 2)

    fps = 1 / (time.time() - t0 + 1e-6)
    cv2.putText(frame, f"{fps:.0f} FPS", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Detection", frame)
    cv2.imshow("Masque couleur", masque)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()