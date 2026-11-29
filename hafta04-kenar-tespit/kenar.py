# Hafta 4 ortak fonksiyonlar: çekirdekler, kenar haritası ve doğruluk ölçümü
import cv2
import numpy as np

# ------------------------------------------------------------------ çekirdekler
PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float32)      # madde 1 (dikey kenarlar)
PREWITT_Y = np.array([[-1, -1, -1],
                      [0, 0, 0],
                      [1, 1, 1]], dtype=np.float32)        # madde 2 (yatay kenarlar)
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = SOBEL_X.T.copy()
LAPLACIAN = np.array([[0, 1, 0],
                      [1, -4, 1],
                      [0, 1, 0]], dtype=np.float32)


def log_cekirdegi(boyut=7, sigma=1.0):
    """Laplacian of Gaussian:
        LoG(x, y) = -1/(pi*s^4) * (1 - (x^2+y^2)/(2 s^2)) * exp(-(x^2+y^2)/(2 s^2))
    Düz bölgede cevap 0 olsun diye çekirdeğin toplamı sıfıra çekilir."""
    r = boyut // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    q = (x ** 2 + y ** 2) / (2 * sigma ** 2)
    k = -1 / (np.pi * sigma ** 4) * (1 - q) * np.exp(-q)
    k -= k.mean()
    return k.astype(np.float32)


def gauss_yumusat(resim, boyut=5, sigma=1.0):
    return cv2.GaussianBlur(resim, (boyut, boyut), sigma)


def filtrele(resim, cekirdek):
    """float32 çıktı ile 2B filtre (negatif değerler kaybolmasın)."""
    return cv2.filter2D(resim.astype(np.float32), cv2.CV_32F, cekirdek)


def gradyan(resim, kx, ky):
    gx = filtrele(resim, kx)
    gy = filtrele(resim, ky)
    return gx, gy, np.hypot(gx, gy)


def sifir_gecisi(cevap, esik):
    """Laplacian/LoG gibi ikinci türev filtrelerinde kenar = işaret değişimi.
    Sağ veya alt komşusuyla işareti farklı ve farkı eşikten büyük olan pikseller."""
    kenar = np.zeros(cevap.shape, dtype=bool)
    sag = cevap[:, :-1] * cevap[:, 1:] < 0
    sag &= np.abs(cevap[:, :-1] - cevap[:, 1:]) > esik
    alt = cevap[:-1, :] * cevap[1:, :] < 0
    alt &= np.abs(cevap[:-1, :] - cevap[1:, :]) > esik
    kenar[:, :-1] |= sag
    kenar[:-1, :] |= alt
    return kenar


def goster(buyukluk):
    """Kenar büyüklüğünü 0..255'e ölçekler (görselleştirme için)."""
    b = np.abs(buyukluk)
    return np.clip(b * 255.0 / (np.percentile(b, 99.5) + 1e-9), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ doğruluk
def dogruluk(tahmin, gercek, tolerans=2):
    """Kenar piksellerini toleranslı eşleştirir.
    kesinlik (precision): bulunan kenarların kaçı gerçek bir kenara <= tolerans uzaklıkta
    duyarlılık (recall)  : gerçek kenarların kaçının <= tolerans yakınında bir tahmin var
    F1 = 2PR / (P + R)"""
    tahmin = tahmin.astype(bool)
    gercek = gercek.astype(bool)
    if tahmin.sum() == 0:
        return 0.0, 0.0, 0.0
    uzak_gercek = cv2.distanceTransform((~gercek).astype(np.uint8), cv2.DIST_L2, 3)
    uzak_tahmin = cv2.distanceTransform((~tahmin).astype(np.uint8), cv2.DIST_L2, 3)
    p = float(np.mean(uzak_gercek[tahmin] <= tolerans))
    r = float(np.mean(uzak_tahmin[gercek] <= tolerans))
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f1


def en_iyi_esik(kenar_uret, esikler, gercek):
    """Verilen eşik listesinde F1'i en yüksek yapan eşiği bulur.
    kenar_uret(esik) -> bool kenar haritası"""
    en_iyi = (-1, None, None)
    for e in esikler:
        p, r, f1 = dogruluk(kenar_uret(e), gercek)
        if f1 > en_iyi[0]:
            en_iyi = (f1, e, (p, r))
    f1, e, (p, r) = en_iyi
    return {"esik": e, "kesinlik": p, "duyarlilik": r, "f1": f1}
