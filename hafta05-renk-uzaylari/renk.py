# Hafta 5'te kendi yazdığım renk fonksiyonları.
# Resimler OpenCV düzeninde (B, G, R) tutulur.
import numpy as np


# ------------------------------------------------------------------ MADDE 1
def calc_hist(resim, kanal=0, bin_sayisi=256, aralik=(0, 256)):
    """cv2.calcHist'in tek kanallı karşılığı.
    resim: (H, W) ya da (H, W, C); kanal: hangi kanalın histogramı çıkarılacak."""
    veri = resim if resim.ndim == 2 else resim[:, :, kanal]
    alt, ust = aralik
    veri = veri.ravel().astype(np.int64)
    veri = veri[(veri >= alt) & (veri < ust)]
    # her değerin hangi kutuya (bin) düştüğü: (değer - alt) * bin_sayisi / (ust - alt)
    kutu = (veri - alt) * bin_sayisi // (ust - alt)
    hist = np.zeros(bin_sayisi, dtype=np.int64)
    np.add.at(hist, kutu, 1)
    return hist


# ------------------------------------------------------------------ MADDE 2
def bgr2gray_float(resim):
    """ITU-R BT.601 parlaklık formülü: Y = 0.299 R + 0.587 G + 0.114 B (ondalıklı hesap)."""
    b, g, r = [resim[:, :, i].astype(np.float64) for i in range(3)]
    return np.clip(np.rint(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)


# OpenCV 8 bit dönüşümlerde katsayıları 2^n ile çarpılmış tam sayılar olarak kullanır
# (sabit noktalı aritmetik, ondalık sayıdan hızlı). Aynı yuvarlamayı yaparsak hata sıfır olur.
KAYDIRMA = 14
R2Y, G2Y, B2Y = 4899, 9617, 1868          # 0.299, 0.587, 0.114  * 2^14  (YCrCb için)
R2CR, B2CB = 11682, 9241                    # 0.713, 0.564         * 2^14
GRI_KAYDIRMA = 15
GRI_R, GRI_G, GRI_B = 9798, 19235, 3735     # 0.299, 0.587, 0.114  * 2^15  (gri için, toplam 32768)


def _olcek_dus(x, n=KAYDIRMA):
    """(x + 2^(n-1)) >> n : en yakın tam sayıya yuvarlayarak 2^n'e böler."""
    return (x + (1 << (n - 1))) >> n


def bgr2gray(resim):
    """Aynı BT.601 formülü, OpenCV'nin kullandığı 15 bitlik sabit noktalı katsayılarla."""
    b, g, r = [resim[:, :, i].astype(np.int32) for i in range(3)]
    return _olcek_dus(b * GRI_B + g * GRI_G + r * GRI_R, GRI_KAYDIRMA).astype(np.uint8)


# ------------------------------------------------------------------ MADDE 3
def bgr2ycrcb(resim):
    """Y = 0.299R + 0.587G + 0.114B,  Cr = 0.713(R - Y) + 128,  Cb = 0.564(B - Y) + 128"""
    b, g, r = [resim[:, :, i].astype(np.int32) for i in range(3)]
    y = _olcek_dus(b * B2Y + g * G2Y + r * R2Y)
    yarim = 128 << KAYDIRMA
    cr = _olcek_dus((r - y) * R2CR + yarim)
    cb = _olcek_dus((b - y) * B2CB + yarim)
    return np.clip(np.dstack([y, cr, cb]), 0, 255).astype(np.uint8)


HSV_KAYDIRMA = 12
# H için bölme yerine tablodan çarpan okunur: 180 / (6 * fark), 2^12 ile ölçeklenmiş
_H_TABLO = np.array([0] + [int(np.rint((180 << HSV_KAYDIRMA) / (6.0 * i))) for i in range(1, 256)], dtype=np.int64)


def bgr2hsv(resim):
    """8 bit HSV (OpenCV düzeni): H 0..179 (derece / 2), S 0..255, V 0..255
        V = max(R,G,B),  S = (V - min) / V,
        H = 60 * (G-B)/fark           (V = R ise)
            60 * (2 + (B-R)/fark)     (V = G ise)
            60 * (4 + (R-G)/fark)     (V = B ise)"""
    b, g, r = [resim[:, :, i].astype(np.int64) for i in range(3)]
    v = np.maximum(np.maximum(b, g), r)
    vmin = np.minimum(np.minimum(b, g), r)
    fark = v - vmin
    yarim = 1 << (HSV_KAYDIRMA - 1)
    # S = round(255 * fark / V), tam sayılarla: (2*255*fark + V) // (2V)
    s = np.where(v == 0, 0, (2 * 255 * fark + v) // (2 * np.maximum(v, 1)))
    h = np.where(v == r, g - b, np.where(v == g, b - r + 2 * fark, r - g + 4 * fark))
    h = (h * _H_TABLO[fark] + yarim) >> HSV_KAYDIRMA
    h = np.where(h < 0, h + 180, h)
    return np.dstack([h, s, v]).astype(np.uint8)


def bgr2lab_float(resim):
    """CIE L*a*b* (D65 beyaz noktası). Giriş float32 BGR [0, 1].
    1) sRGB gama düzeltmesi geri alınır (doğrusal ışık)
    2) doğrusal RGB -> XYZ, beyaz noktaya bölünür
    3) f(t) = t^(1/3) (t > 0.008856) ya da 7.787 t + 16/116
    4) L = 116 f(Y) - 16,  a = 500 (f(X) - f(Y)),  b = 200 (f(Y) - f(Z))"""
    x = resim.astype(np.float64)[:, :, ::-1]          # RGB sırasına çevir
    dogrusal = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.412453, 0.357580, 0.180423],
                  [0.212671, 0.715160, 0.072169],
                  [0.019334, 0.119193, 0.950227]])
    beyaz = np.array([0.950456, 1.0, 1.088754])
    xyz = dogrusal @ m.T / beyaz
    esik = 0.008856
    f = np.where(xyz > esik, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = np.where(xyz[:, :, 1] > esik, 116 * f[:, :, 1] - 16, 903.3 * xyz[:, :, 1])
    a = 500 * (f[:, :, 0] - f[:, :, 1])
    b = 200 * (f[:, :, 1] - f[:, :, 2])
    return np.dstack([L, a, b]).astype(np.float32)


def donustur(resim, donusum_fonksiyonu):
    """Dönüşüm fonksiyonunu parametre olarak alır (C++'taki fonksiyon pointer'ının karşılığı).
    Python'da fonksiyonlar birinci sınıf nesnedir; değişkene atanabilir, listede tutulabilir."""
    return donusum_fonksiyonu(resim)
