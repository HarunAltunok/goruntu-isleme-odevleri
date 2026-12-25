# MADDE 4: SVM (doğrusal, RBF) ve RTrees eğitimi. Yalnızca eğitim kümesi kullanılır, modeller
# dosyaya kaydedilir. Test aşaması (madde5) modelleri bu dosyalardan yükler.
import os
import time
import cv2
import numpy as np
from ortak import (CIKTI, MODELLER, TOHUM, dogruluk, knn_egit, orman_egit, oznitelikleri_yukle, svm_egit, tahmin_et)

X, y, _, _ = oznitelikleri_yukle()                # test matrisi burada kullanılmaz


def svm_sabit(X, y, m):
    """trainAuto'nun seçtiği parametrelerle yeniden eğitim (çapraz doğrulama katları için)."""
    s = cv2.ml.SVM_create()
    s.setType(m.getType()); s.setKernel(m.getKernelType()); s.setC(m.getC()); s.setGamma(m.getGamma())
    s.setTermCriteria(m.getTermCriteria())
    s.train(X, cv2.ml.ROW_SAMPLE, y)
    return s


def destek_sayisi(m):
    """Doğrusal SVM destek vektörlerini tek vektöre sıkıştırır; asıl sayı 'uncompressed' olandadır."""
    v = m.getUncompressedSupportVectors()
    return len(m.getSupportVectors() if v is None else v)


def capraz_dogrulama(egit, kat=5):
    """Sınıf oranları korunarak 5 kat: en iyi model test kümesine bakılmadan seçilebilsin diye."""
    rng, katlar = np.random.default_rng(TOHUM), np.zeros(len(y), dtype=int)
    for s in np.unique(y):
        i = rng.permutation(np.flatnonzero(y == s))
        katlar[i] = np.arange(len(i)) % kat
    return np.mean([dogruluk(y[katlar == k], tahmin_et(egit(X[katlar != k], y[katlar != k]), X[katlar == k]))
                    for k in range(kat)])


satirlar = []
knn_cv = {k: capraz_dogrulama(lambda A, b: knn_egit(A, b, k)) for k in (1, 3, 5)}
en_iyi_k = max(knn_cv, key=knn_cv.get)
satirlar.append("knn çapraz doğrulama: " + ", ".join(f"k={k} %{100 * v:.2f}" for k, v in knn_cv.items()))
for ad, egit in {
    "knn": lambda X, y: knn_egit(X, y, en_iyi_k),
    "svm_dogrusal": lambda X, y: svm_egit(X, y, cv2.ml.SVM_LINEAR),
    "svm_rbf": lambda X, y: svm_egit(X, y, cv2.ml.SVM_RBF),
    "rtrees": orman_egit,
}.items():
    t0 = time.perf_counter()
    m = egit(X, y)
    sure = time.perf_counter() - t0
    if ad.startswith("svm"):
        ek = f"C={m.getC():g}" + (f", gamma={m.getGamma():g}" if ad == "svm_rbf" else "") + \
             f", destek vektörü {destek_sayisi(m)}"
        cv = capraz_dogrulama(lambda A, b, m=m: svm_sabit(A, b, m))
    else:
        cv = capraz_dogrulama(egit)
        ek = "k=" + str(m.getDefaultK()) if ad == "knn" else f"{m.getTermCriteria()[1]} ağaç"
    yol = os.path.join(MODELLER, f"{ad}.yml.gz")
    m.save(yol)
    satirlar.append(f"{ad:<14} eğitim {sure:6.2f} sn | çapraz doğrulama %{100 * cv:.2f} | {ek} | "
                    f"{os.path.getsize(yol) / 1e6:.2f} MB")
    print(satirlar[-1])
with open(os.path.join(CIKTI, "madde4_egitim.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
