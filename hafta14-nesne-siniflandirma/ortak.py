# Bu haftanın betiklerinin ortak kısmı: yollar, sınıflar, veri okuma, ölçümler
import os
import sys
import cv2
import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(KOK, "..", "hafta13-oznitelik-vektoru"))   # geçen haftanın öznitelikleri

VERI = os.path.join(KOK, "veri", "101_ObjectCategories")
MODELLER = os.path.join(KOK, "modeller")
CIKTI = os.path.join(KOK, "outputs")
SINIFLAR = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
TOHUM = 42
TURLER = ("renk", "lbp", "hog")


def oznitelikleri_yukle(turler=TURLER):
    """CV_32F öznitelik matrisi (satır = resim) ve CV_32S etiket vektörü döndürür."""
    d = np.load(os.path.join(CIKTI, "oznitelikler.npz"))
    X = {b: np.hstack([d[f"{t}_{b}"] for t in turler]).astype(np.float32) for b in ("egitim", "test")}
    return X["egitim"], d["y_egitim"].astype(np.int32), X["test"], d["y_test"].astype(np.int32)


def dogruluk(gercek, tahmin):
    return float((np.asarray(gercek) == np.asarray(tahmin)).mean())


def karisiklik(gercek, tahmin, n=len(SINIFLAR)):
    """Satır = gerçek sınıf, sütun = tahmin."""
    m = np.zeros((n, n), dtype=int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    return m


def tahmin_et(model, X):
    return model.predict(X)[1].ravel().astype(np.int32)


def svm_egit(X, y, cekirdek):
    """Parametreler yalnızca eğitim kümesinde 5 katlı çapraz doğrulama ile (trainAuto) seçilir."""
    cv2.setRNGSeed(TOHUM)
    m = cv2.ml.SVM_create()
    m.setType(cv2.ml.SVM_C_SVC)
    m.setKernel(cekirdek)
    m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 10000, 1e-6))
    m.trainAuto(X, cv2.ml.ROW_SAMPLE, y, kFold=5)
    return m


def orman_egit(X, y):
    cv2.setRNGSeed(TOHUM)
    m = cv2.ml.RTrees_create()
    m.setMaxDepth(15)
    m.setMinSampleCount(2)
    m.setActiveVarCount(0)                                       # 0 = sqrt(öznitelik sayısı)
    m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 300, 0))      # 300 ağaç
    m.train(X, cv2.ml.ROW_SAMPLE, y)
    return m


def knn_egit(X, y, k=1):
    m = cv2.ml.KNearest_create()
    m.setDefaultK(k)
    m.train(X, cv2.ml.ROW_SAMPLE, y)
    return m
