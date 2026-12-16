"""Baseline model (scikit-learn): fitur warna HSV + tekstur -> RandomForest. Jalan di CPU, tanpa deep learning."""
import numpy as np, glob, os, joblib, json, cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

CLASSES = ["normal", "acne", "eczema", "psoriasis", "melanoma"]

def features(path):
    return features_bgr(cv2.imread(path))

def features_bgr(bgr):
    bgr = cv2.resize(bgr, (128, 128))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    f = []
    h = cv2.calcHist([hsv], [0, 1, 2], None, [6, 4, 4], [0, 180, 0, 256, 0, 256]).flatten(); f += list(h / h.sum())
    for ch in cv2.split(bgr): f += [ch.mean(), ch.std(), np.percentile(ch, 5), np.percentile(ch, 95)]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1); mag = np.hypot(gx, gy)
    f += [mag.mean(), mag.std(), (mag > 40).mean(), cv2.Laplacian(gray, cv2.CV_32F).var()]
    # deviasi dari warna kulit dasar (median) -> ukuran & kontras lesi
    dev = np.abs(bgr.astype(float) - np.median(bgr.reshape(-1, 3), 0)).sum(2)
    f += [(dev > 40).mean(), (dev > 90).mean(), dev.mean(), (gray < 70).mean(), (gray > 225).mean()]
    n, _ = cv2.connectedComponents((dev > 60).astype(np.uint8)); f += [n]
    return np.array(f, np.float32)

def load(split):
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted(glob.glob(f"dataset/{split}/{c}/*.png")): X.append(features(p)); y.append(i)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test")
    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    print("Val acc :", accuracy_score(yva, clf.predict(Xva)))
    pte = clf.predict(Xte); print("Test acc:", accuracy_score(yte, pte))
    print(classification_report(yte, pte, target_names=CLASSES, digits=3))
    print("Confusion matrix:\n", confusion_matrix(yte, pte))
    os.makedirs("models", exist_ok=True); joblib.dump(clf, "models/skin_rf.joblib")
    json.dump(CLASSES, open("models/classes.json", "w"))
