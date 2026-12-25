# Bir ROI'den öznitelik vektörü çıkaran fonksiyonlar ve yakınlık ölçütleri.
# Histogram, LBP, HOG ve ölçütler hazır fonksiyon kullanılmadan yazıldı (renk dönüşümü ve
# yeniden boyutlandırma OpenCV ile). Hafta 14'teki sınıflandırıcı da bu dosyayı kullanır.
import cv2
import numpy as np

BOYUT = 128          # her ROI önce 128x128'e getirilir, böylece vektör boyutu sabit kalır
EPS = 1e-12


def roi_al(resim, roi=None, boyut=BOYUT):
    """roi = (x, y, w, h). None ise resmin tamamı ROI kabul edilir."""
    if roi is not None:
        x, y, w, h = roi
        resim = resim[y:y + h, x:x + w]
    if resim.size == 0:
        raise ValueError(f"ROI resmin dışında: {roi}")
    kuculuyor = resim.shape[0] > boyut or resim.shape[1] > boyut
    return cv2.resize(resim, (boyut, boyut), interpolation=cv2.INTER_AREA if kuculuyor else cv2.INTER_LINEAR)


def l1(v):
    return v / (np.abs(v).sum() + EPS)


def l2(v):
    return v / (np.sqrt((v * v).sum()) + EPS)


# ------------------------------------------------------------------ histogram
def histogram_dongu(kanal, sele, ust):
    """Tanımın kendisi: her piksel için ait olduğu seleyi bir artırır."""
    hist = np.zeros(sele, dtype=np.int64)
    for deger in kanal.ravel():
        hist[int(deger) * sele // ust] += 1
    return hist


def histogram(kanal, sele, ust):
    """Aynı sayımın hızlı hali: her sele için o seleye düşen pikseller sayılır."""
    indis = kanal.astype(np.int32) * sele // ust
    return np.array([np.count_nonzero(indis == s) for s in range(sele)], dtype=np.int64)


# ------------------------------------------------------------------ 1) renk histogramı
RENK_SELE = (16, 8, 8)       # H, S, V


def renk_vektoru(roi, izgara=2):
    """HSV renk histogramı. ROI izgara x izgara bölgeye ayrılır; her bölgede H, S ve V için
    ayrı histogram çıkarılıp L1 ile normalize edilir ve uç uca eklenir (2x2x32 = 128 boyut)."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    adim = roi.shape[0] // izgara
    parcalar = []
    for i in range(izgara):
        for j in range(izgara):
            hucre = hsv[i * adim:(i + 1) * adim, j * adim:(j + 1) * adim]
            for k, (sele, ust) in enumerate(zip(RENK_SELE, (180, 256, 256))):
                parcalar.append(l1(histogram(hucre[:, :, k], sele, ust).astype(np.float64)))
    return np.concatenate(parcalar)


# ------------------------------------------------------------------ 2) LBP histogramı
KOMSULAR = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp(gri):
    """3x3 LBP (Hafta 11 ile aynı): komşu >= merkez ise ilgili bit 1."""
    g = np.pad(gri.astype(np.int16), 1, mode="edge")
    h, w = gri.shape
    merkez = g[1:-1, 1:-1]
    kod = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(KOMSULAR):
        kod |= (g[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] >= merkez).astype(np.uint8) << (7 - bit)
    return kod


def _uniform_tablo():
    """Dairesel olarak en fazla 2 kez 0-1 geçişi olan 58 kod kendi selesini alır,
    geri kalan bütün kodlar 59. selede toplanır."""
    tablo, sira = np.full(256, 58, dtype=np.uint8), 0
    for kod in range(256):
        bitler = [(kod >> b) & 1 for b in range(8)]
        if sum(bitler[b] != bitler[(b + 1) % 8] for b in range(8)) <= 2:
            tablo[kod] = sira
            sira += 1
    return tablo


UNIFORM = _uniform_tablo()


def lbp_vektoru(roi, izgara=4):
    """Uniform LBP histogramı, izgara x izgara bölgede ayrı ayrı (4x4x59 = 944 boyut)."""
    kod = UNIFORM[lbp(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))]
    adim = roi.shape[0] // izgara
    return np.concatenate([l1(histogram(kod[i * adim:(i + 1) * adim, j * adim:(j + 1) * adim], 59, 59)
                              .astype(np.float64)) for i in range(izgara) for j in range(izgara)])


# ------------------------------------------------------------------ 3) HOG
def hog_vektoru(roi, hucre=16, yon=9, blok=2):
    """Gradyan -> hücre başına 9 yönlü, büyüklükle ağırlıklı histogram -> 2x2 hücrelik
    bloklarda L2-Hys normalizasyonu. 128x128 ROI'de 7x7 blok x 4 hücre x 9 yön = 1764 boyut."""
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx, gy = np.zeros_like(g), np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    buyukluk = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180                      # işaretsiz yön
    sele = np.minimum((aci / (180 / yon)).astype(int), yon - 1)

    n = g.shape[0] // hucre
    hist = np.zeros((n, n, yon))
    for y in range(n):
        for x in range(n):
            pencere = (slice(y * hucre, (y + 1) * hucre), slice(x * hucre, (x + 1) * hucre))
            for s in range(yon):
                hist[y, x, s] = buyukluk[pencere][sele[pencere] == s].sum() / hucre ** 2

    bloklar = []
    for y in range(n - blok + 1):
        for x in range(n - blok + 1):
            v = hist[y:y + blok, x:x + blok].ravel()
            v = np.minimum(v / np.sqrt((v * v).sum() + 1e-10), 0.2)  # 0.2'de kırpma (Hys)
            bloklar.append(v / np.sqrt((v * v).sum() + 1e-10))
    return np.concatenate(bloklar)


# ------------------------------------------------------------------ 4) diğer öznitelikler
def renk_momentleri(roi):
    """B, G, R için ortalama, standart sapma ve çarpıklık (9 boyut, 0-1 ölçeğinde)."""
    p = roi.reshape(-1, 3).astype(np.float64) / 255
    ort = p.mean(axis=0)
    fark = p - ort
    return np.concatenate([ort, np.sqrt((fark ** 2).mean(axis=0)), np.cbrt((fark ** 3).mean(axis=0))])


def hu_vektoru(roi):
    """Gri ROI'nin 7 Hu momenti. Değerler çok farklı büyüklükte olduğu için log ölçeğine alınır."""
    hu = cv2.HuMoments(cv2.moments(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))).ravel()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30) / 30


# ------------------------------------------------------------------ birleştirme
CIKARICILAR = {"renk": renk_vektoru, "lbp": lbp_vektoru, "hog": hog_vektoru}


def oznitelik_vektoru(roi, turler=("renk", "lbp", "hog")):
    """Her öznitelik ayrı ayrı L2 ile birim uzunluğa getirilip uç uca eklenir. Böylece 1764
    boyutlu HOG, 128 boyutlu renk histogramını yalnızca uzun olduğu için bastırmaz."""
    return np.concatenate([l2(CIKARICILAR[t](roi)) for t in turler]).astype(np.float32)


# ------------------------------------------------------------------ yakınlık ölçütleri
def oklid(a, b):
    """d = sqrt(sum (a-b)^2). 0 = aynı."""
    f = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(np.sqrt((f * f).sum()))


def yakinlik(a, b):
    """Ana ölçüt: Öklid uzaklığının 0-1 arası benzerliğe çevrilmiş hali. 1 = aynı vektör."""
    return 1.0 / (1.0 + oklid(a, b))


def kosinus(a, b):
    """Vektörler arasındaki açının kosinüsü. 1 = aynı yön."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + EPS))


def ki_kare(a, b):
    """0.5 * sum (a-b)^2 / (a+b). Histogramlar için; 0 = aynı."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    t = a + b
    dolu = t > 0
    return float(0.5 * ((a - b)[dolu] ** 2 / t[dolu]).sum())


def kesisim(a, b):
    """sum min(a, b) / sum a. Histogramların örtüşen oranı; 1 = aynı."""
    return float(np.minimum(a, b).sum() / (np.sum(a) + EPS))
