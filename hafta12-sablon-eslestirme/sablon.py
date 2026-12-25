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


CEP = 68                                      # cebin yaklaşık çapı (şablon boyutu kadar)


def fikstur_cevabi(ad):
    """Doğru cevap dosyasındaki merkezlerden cep kutularını ve durumları çıkarır.
    Dosyada eğik takılan parçalar "dolu" + "aci_derece" olarak yazılı; burada ters/egik sayılır."""
    cepler = []
    for c in cevap_oku(f"resimler/fikstur_{ad}_dogru_cevap.json")["cepler"]:
        mx, my = c["merkez_xy"]
        durum = c["durum"]
        if durum == "dolu":
            durum = "ters/egik" if c.get("aci_derece", 0) else "dogru"
        cepler.append({"satir": c["satir"], "sutun": c["sutun"], "x": mx - CEP // 2, "y": my - CEP // 2,
                       "w": CEP, "h": CEP, "durum": durum, "aci": c.get("aci_derece", 0)})
    return cepler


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
def dondurulmus_sablonlar(sablon, adim=2):
    """Şablonun -180..178 derece arası döndürülmüş halleri: [(açı, şablon)]"""
    h, w = sablon.shape
    sonuc = []
    for a in range(-180, 180, adim):
        R = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), a, 1.0)
        sonuc.append((a, cv2.warpAffine(sablon, R, (w, h), borderMode=cv2.BORDER_REPLICATE)))
    return sonuc


def cep_olcumleri(resim, cep, donmus, pay=8):
    """Bir cep için: düz şablonla NCC, bütün açılar içindeki en yüksek NCC ve o açı."""
    bolge = resim[cep["y"] - pay:cep["y"] + cep["h"] + pay, cep["x"] - pay:cep["x"] + cep["w"] + pay]
    skorlar = {a: float(cv2.matchTemplate(bolge, t, cv2.TM_CCOEFF_NORMED).max()) for a, t in donmus}
    aci = max(skorlar, key=skorlar.get)
    return skorlar[0], skorlar[aci], aci


# Sınıflama eşikleri (fikstür A ve B'deki cep ölçümlerinden):
#   boş cep en iyi NCC <= 0.08, kusurlu 0.68, sağlam parça >= 0.93
#   doğru takılan parçada bulunan açı en fazla 2 derece, en az eğik parça 6 derece
BOS_ESIK, SAGLAM_ESIK, ACI_ESIK = 0.3, 0.85, 4


def cep_sinifla(en_iyi, aci):
    if en_iyi < BOS_ESIK:
        return "bos"
    if en_iyi < SAGLAM_ESIK:
        return "kusurlu"
    return "ters/egik" if abs(aci) >= ACI_ESIK else "dogru"
