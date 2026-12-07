# Hafta 12 ortak fonksiyonlar: kendi SSD / NCC eşleştirmem, NMS ve cep sınıflama
import json
import cv2
import numpy as np

YONTEMLER = [("TM_SQDIFF", cv2.TM_SQDIFF), ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED),
             ("TM_CCORR", cv2.TM_CCORR), ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
             ("TM_CCOEFF", cv2.TM_CCOEFF), ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED)]


def oku(yol):
    r = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if r is None:
        raise FileNotFoundError(yol)
    return r


def cevap_oku(yol):
    with open(yol) as f:
        return json.load(f)


# ------------------------------------------------------------------ kendi eşleştirmem
def _pencere_toplami(x, h, w):
    """Her (y, x) için x[y:y+h, x:x+w] toplamı (integral görüntü ile, 'valid' boyutta)."""
    ig = np.zeros((x.shape[0] + 1, x.shape[1] + 1), np.float64)
    ig[1:, 1:] = x.cumsum(0).cumsum(1)
    return ig[h:, w:] - ig[:-h, w:] - ig[h:, :-w] + ig[:-h, :-w]


def _korelasyon(resim, sablon):
    """Σ I(x+i, y+j) T(i, j) : FFT ile çapraz korelasyon ('valid' boyut).
    Doğrudan toplam her konumda h*w çarpma ister; FFT ile O(N log N)."""
    H, W = resim.shape
    h, w = sablon.shape
    fh, fw = H + h - 1, W + w - 1
    F = np.fft.rfft2(resim, (fh, fw)) * np.conj(np.fft.rfft2(sablon, (fh, fw)))
    return np.fft.irfft2(F, (fh, fw))[:H - h + 1, :W - w + 1]


def my_ssd(resim, sablon):
    """SSD(x, y) = Σ (I - T)^2 = Σ I^2 - 2 Σ I T + Σ T^2   (OpenCV TM_SQDIFF ile aynı tanım)"""
    I = resim.astype(np.float64)
    T = sablon.astype(np.float64)
    h, w = T.shape
    return _pencere_toplami(I * I, h, w) - 2 * _korelasyon(I, T) + np.sum(T * T)


def my_ncc(resim, sablon):
    """Sıfır ortalamalı normalize çapraz korelasyon (OpenCV TM_CCOEFF_NORMED ile aynı tanım):
        Σ (I - μI)(T - μT) / sqrt( Σ (I - μI)^2 · Σ (T - μT)^2 ),  sonuç [-1, 1]"""
    I = resim.astype(np.float64)
    T = sablon.astype(np.float64)
    h, w = T.shape
    n = h * w
    Tp = T - T.mean()
    pay = _korelasyon(I, Tp)                              # Σ I·(T-μT) = Σ (I-μI)(T-μT)
    toplam = _pencere_toplami(I, h, w)
    varI = _pencere_toplami(I * I, h, w) - toplam * toplam / n
    payda = np.sqrt(np.maximum(varI, 0) * np.sum(Tp * Tp))
    return np.where(payda > 1e-9, pay / np.maximum(payda, 1e-9), 0.0)


def my_ssd_dogrudan(resim, sablon):
    """Tanımın doğrudan uygulanışı (yavaş; yalnızca küçük görüntüde doğrulama için)."""
    I = resim.astype(np.float64)
    T = sablon.astype(np.float64)
    pencereler = np.lib.stride_tricks.sliding_window_view(I, T.shape)
    return ((pencereler - T) ** 2).sum(axis=(2, 3))


# ------------------------------------------------------------------ tespit
def tespit_et(skor, sablon_boyutu, esik, nms_esik=0.3):
    """Skor haritasında eşik üstü konumlar -> kutular -> NMS. Dönüş: [(x, y, w, h, skor)]"""
    h, w = sablon_boyutu
    ys, xs = np.nonzero(skor >= esik)
    if len(xs) == 0:
        return []
    kutular = [[int(x), int(y), w, h] for x, y in zip(xs, ys)]
    skorlar = [float(skor[y, x]) for x, y in zip(xs, ys)]
    secilen = cv2.dnn.NMSBoxes(kutular, skorlar, esik, nms_esik)
    return [(*kutular[i], skorlar[i]) for i in np.array(secilen).ravel()]


# ------------------------------------------------------------------ cep sınıflama
def dondurulmus_sablonlar(sablon, acilar=(180, -20, -15, 15, 20)):
    h, w = sablon.shape
    sonuc = []
    for a in acilar:
        R = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        sonuc.append((a, cv2.warpAffine(sablon, R, (w, h), borderMode=cv2.BORDER_REPLICATE)))
    return sonuc


def cep_olcumleri(resim, sablon, cep, skor_haritasi, donmus):
    """Bir cep için: düz şablonla en yüksek NCC, döndürülmüş şablonlarla en yüksek NCC ve
    cepte parça olup olmadığını gösteren parlaklık ölçüsü."""
    h, w = sablon.shape
    x0, y0, cw, ch = cep["x"], cep["y"], cep["w"], cep["h"]
    # şablonun sol üst köşesinin cebin içinde gezebileceği bölge (birkaç piksel payla)
    ya, yb = max(y0 - 6, 0), min(y0 + ch - h + 6, skor_haritasi.shape[0] - 1)
    xa, xb = max(x0 - 6, 0), min(x0 + cw - w + 6, skor_haritasi.shape[1] - 1)
    duz = float(skor_haritasi[ya:yb + 1, xa:xb + 1].max())
    bolge = resim[max(y0 - 4, 0):y0 + ch + 4, max(x0 - 4, 0):x0 + cw + 4]
    don = max(float(cv2.matchTemplate(bolge, t, cv2.TM_CCOEFF_NORMED).max()) for _, t in donmus)
    ic = resim[y0 + 6:y0 + ch - 6, x0 + 6:x0 + cw - 6].astype(np.float32)
    kontrast = float(np.percentile(ic, 95) - np.percentile(ic, 50))   # parça varsa parlak pikseller
    return duz, don, kontrast


# Sınıflama eşikleri (fikstür A ve B'deki cep ölçümlerinden):
#   boş cep kontrastı 6-8, parçalı cep en az 42      -> BOS_KONTRAST = 20
#   doğru parça düz NCC >= 0.949, kusurlu 0.82-0.91  -> DOGRU_ESIK = 0.93
#   ters/eğik: döndürülmüş şablon > düz şablon ve >= 0.85
BOS_KONTRAST, DOGRU_ESIK, DONUK_ESIK = 20, 0.93, 0.85


def cep_sinifla(duz, don, kontrast):
    if kontrast < BOS_KONTRAST:
        return "bos"
    if don > duz and don >= DONUK_ESIK:
        return "ters/egik"
    if duz >= DOGRU_ESIK:
        return "dogru"
    return "kusurlu"
