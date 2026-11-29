# Hafta 3'te kendi yazdığım fonksiyonlar (hazır OpenCV fonksiyonu kullanılmadan).
# madde*.py dosyaları, madde6_multithread.py ve CUDA defteri bu fonksiyonları kullanır.
import numpy as np


# ------------------------------------------------------------------ MADDE 1
def min_max_bul(resim):
    """Resmi tek tek dolaşmak yerine NumPy ile en küçük ve en büyük değeri bulur."""
    return int(resim.min()), int(resim.max())


def kontrast_germe(resim, en_kucuk=None, en_buyuk=None):
    """[min, max] aralığını doğrusal olarak [0, 255]'e taşır:
        yeni = (eski - min) * 255 / (max - min)
    """
    if en_kucuk is None or en_buyuk is None:
        en_kucuk, en_buyuk = min_max_bul(resim)
    if en_buyuk == en_kucuk:                 # tek renkli resim: bölme sıfır olmasın
        return np.zeros_like(resim)
    olcek = 255.0 / (en_buyuk - en_kucuk)
    yeni = (resim.astype(np.float32) - en_kucuk) * olcek
    return np.clip(np.rint(yeni), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ MADDE 2
def histogram_hesapla(resim):
    """256 elemanlı histogram: hist[v] = v değerli piksel sayısı."""
    hist = np.zeros(256, dtype=np.int64)
    # np.add.at, aynı indekse gelen her piksel için +1 yapar (tek tek sayma)
    np.add.at(hist, resim.ravel(), 1)
    return hist


def cdf_hesapla(hist):
    """Kümülatif dağılım: cdf[v] = hist[0] + hist[1] + ... + hist[v]."""
    cdf = np.zeros(256, dtype=np.int64)
    toplam = 0
    for v in range(256):
        toplam += hist[v]
        cdf[v] = toplam
    return cdf


def esitleme_tablosu(hist):
    """Histogram eşitleme dönüşüm tablosu (LUT).
        lut[v] = round( (cdf[v] - cdf_min) * 255 / (N - cdf_min) )
    cdf_min: ilk sıfır olmayan değerin cdf'i. Böylece en koyu seviye 0'a gider.
    """
    cdf = cdf_hesapla(hist)
    n = cdf[-1]
    cdf_min = cdf[np.nonzero(hist)[0][0]]
    if n == cdf_min:                          # resimde tek bir seviye var
        return np.zeros(256, dtype=np.uint8)
    lut = (cdf - cdf_min) * 255.0 / (n - cdf_min)
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


def histogram_esitle(resim):
    lut = esitleme_tablosu(histogram_hesapla(resim))
    return lut[resim]                          # her piksel tablodan yeni değerini alır


# ------------------------------------------------------------------ MADDE 3
def clahe_tablolari(resim, kirpma_limiti=2.0, izgara=(8, 8)):
    """Her karo (tile) için kırpılmış histogramdan eşitleme tablosu çıkarır.
    Dönüş: (karo_y, karo_x, 256) boyutlu uint8 tablo.
    Adımlar OpenCV'nin CLAHE tanımıyla aynı:
      1) karonun histogramı
      2) limit = kirpma_limiti * karo_alani / 256, bunun üstü kırpılır
      3) kırpılan fazlalık 256 seviyeye eşit dağıtılır, artan kısım aralıklı dağıtılır
      4) CDF * 255 / karo_alani ile tablo
    """
    h, w = resim.shape
    ky, kx = izgara
    karo_h, karo_w = h // ky, w // kx
    alan = karo_h * karo_w
    limit = max(int(kirpma_limiti * alan / 256), 1)
    olcek = 255.0 / alan
    tablolar = np.zeros((ky, kx, 256), dtype=np.uint8)
    for ty in range(ky):
        for tx in range(kx):
            karo = resim[ty * karo_h:(ty + 1) * karo_h, tx * karo_w:(tx + 1) * karo_w]
            hist = np.bincount(karo.ravel(), minlength=256).astype(np.int64)
            tablolar[ty, tx] = _kirp_ve_tablo(hist, limit, olcek)
    return tablolar


def _kirp_ve_tablo(hist, limit, olcek):
    fazla = int(np.sum(np.maximum(hist - limit, 0)))
    hist = np.minimum(hist, limit)
    hist += fazla // 256                       # fazlalığı eşit dağıt
    kalan = fazla - (fazla // 256) * 256
    if kalan:
        adim = max(256 // kalan, 1)
        i = 0
        while i < 256 and kalan > 0:           # artanı aralıklarla birer birer ekle
            hist[i] += 1
            i += adim
            kalan -= 1
    cdf = np.cumsum(hist)
    return np.clip(np.rint(cdf * olcek), 0, 255).astype(np.uint8)


def clahe_interpolasyon(resim, tablolar, satir_bas=0, satir_son=None):
    """Her piksel, en yakın 4 karo merkezinin tablolarından bilineer ağırlıkla değer alır.
    Böylece karo sınırlarında blok görüntüsü oluşmaz.
    satir_bas/satir_son verilirse yalnız o satırlar hesaplanır (çok thread'li sürüm için)."""
    h, w = resim.shape
    ky, kx, _ = tablolar.shape
    karo_h, karo_w = h // ky, w // kx
    satir_son = h if satir_son is None else satir_son

    def eksen_agirliklari(boy, karo_boyu, karo_sayisi):
        f = np.arange(boy, dtype=np.float32) * np.float32(1.0 / karo_boyu) - np.float32(0.5)
        i1 = np.floor(f).astype(np.int64)
        a = (f - i1).astype(np.float32)         # ikinci karonun ağırlığı
        i2 = np.minimum(i1 + 1, karo_sayisi - 1)
        i1 = np.maximum(i1, 0)
        return i1, i2, a

    y1, y2, ya = eksen_agirliklari(h, karo_h, ky)
    x1, x2, xa = eksen_agirliklari(w, karo_w, kx)
    y1, y2, ya = y1[satir_bas:satir_son], y2[satir_bas:satir_son], ya[satir_bas:satir_son]
    resim = resim[satir_bas:satir_son]
    Y1, Y2, YA = y1[:, None], y2[:, None], ya[:, None]
    X1, X2, XA = x1[None, :], x2[None, :], xa[None, :]
    t = tablolar.astype(np.float32)
    ust = t[Y1, X1, resim] * (1 - XA) + t[Y1, X2, resim] * XA
    alt = t[Y2, X1, resim] * (1 - XA) + t[Y2, X2, resim] * XA
    sonuc = ust * (1 - YA) + alt * YA
    return np.clip(np.rint(sonuc), 0, 255).astype(np.uint8)


def clahe(resim, kirpma_limiti=2.0, izgara=(8, 8)):
    return clahe_interpolasyon(resim, clahe_tablolari(resim, kirpma_limiti, izgara))


# ------------------------------------------------------------------ MADDE 4
def konvolusyon(resim, cekirdek):
    """2B konvolüsyon. Kenarlarda yansıtma (reflect-101) ile dolgu yapılır.
    Çekirdek 180 derece çevrilir (konvolüsyonun tanımı), sonra her çekirdek
    elemanı için kaydırılmış resim ağırlıkla toplanır."""
    cekirdek = np.flipud(np.fliplr(np.asarray(cekirdek, dtype=np.float32)))
    kh, kw = cekirdek.shape
    py, px = kh // 2, kw // 2
    dolgu = np.pad(resim.astype(np.float32), ((py, py), (px, px)), mode="reflect")
    h, w = resim.shape
    sonuc = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            sonuc += cekirdek[i, j] * dolgu[i:i + h, j:j + w]
    return sonuc


def ortalama_filtre(resim, boyut=3):
    cekirdek = np.ones((boyut, boyut), dtype=np.float32) / (boyut * boyut)
    return np.clip(np.rint(konvolusyon(resim, cekirdek)), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ MADDE 5
def medyan_filtre(resim, boyut=5):
    """Her pikselin boyut x boyut komşuluğundaki değerleri sıralayıp ortadakini alır.
    Kenarlarda en yakın piksel tekrarlanır (OpenCV medianBlur ile aynı)."""
    p = boyut // 2
    dolgu = np.pad(resim, p, mode="edge")
    pencereler = np.lib.stride_tricks.sliding_window_view(dolgu, (boyut, boyut))
    h, w = resim.shape
    duz = pencereler.reshape(h, w, boyut * boyut)
    sirali = np.sort(duz, axis=2)              # her pikselin 25 komşusu sıralanır
    return sirali[:, :, (boyut * boyut) // 2]  # ortanca eleman
