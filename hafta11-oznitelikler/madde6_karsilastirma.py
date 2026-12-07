# MADDE 6 (deneysel kısım): FAST, BRIEF, ORB, SIFT, HOG, LBP ve renk histogramının
# aynı dönüşümler altında ölçülmesi. Rapor: madde6_rapor.md
#
# Yerel (anahtar noktalı) yöntemler: dönüşüm bilindiği için her eşleşmenin doğru olup
# olmadığı ölçülür (3 piksel tolerans).
# Global (histogram) yöntemler: orijinal ile dönüştürülmüş görüntünün benzerliği ölçülür;
# karşılaştırma için tamamen farklı bir görüntüyle benzerlik de verilir (ayırt edicilik).
import time
import cv2
import numpy as np
from skimage.feature import BRIEF, hog, local_binary_pattern
from skimage import data

resim = cv2.imread("resimler/renkli.png")
H, W = resim.shape[:2]
baska = cv2.resize(cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR), (W, H))   # farklı bir sahne
rng = np.random.default_rng(0)


def afin(aci, olcek):
    return cv2.getRotationMatrix2D((W / 2, H / 2), aci, olcek)


I = afin(0, 1.0)
DONUSUMLER = {
    "Döndürme 30°": (lambda r: cv2.warpAffine(r, afin(30, 1.0), (W, H)), afin(30, 1.0)),
    "Ölçek 0.6": (lambda r: cv2.warpAffine(r, afin(0, 0.6), (W, H)), afin(0, 0.6)),
    "Parlaklık x0.6+60": (lambda r: cv2.convertScaleAbs(r, alpha=0.6, beta=60), I),
    "Gauss gürültü σ=20": (lambda r: np.clip(r + rng.normal(0, 20, r.shape), 0, 255).astype(np.uint8), I),
    "Bulanıklık 7x7": (lambda r: cv2.GaussianBlur(r, (7, 7), 2), I),
}


# ------------------------------------------------------------------ yerel öznitelikler
def gri(r):
    return cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)


fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)
sift = cv2.SIFT_create(nfeatures=1000)
orb = cv2.ORB_create(nfeatures=1000)


def en_guclu(noktalar, n=1000):
    return sorted(noktalar, key=lambda k: -k.response)[:n]


def brief_cikar(g):
    """FAST köşeleri + scikit-image BRIEF (256 bit). BRIEF kendi başına dedektör değildir."""
    kp = en_guclu(fast.detect(g, None))
    koord = np.array([[k.pt[1], k.pt[0]] for k in kp])            # (satır, sütun)
    b = BRIEF(descriptor_size=256, patch_size=49, mode="normal")
    b.extract(g, koord)
    koord = koord[b.mask]
    pts = [cv2.KeyPoint(float(c), float(r), 7) for r, c in koord]
    d = np.packbits(b.descriptors.astype(np.uint8), axis=1)        # Hamming için bayt dizisi
    return pts, d


YEREL = {
    "SIFT": (lambda g: sift.detectAndCompute(g, None), cv2.NORM_L2),
    "ORB": (lambda g: orb.detectAndCompute(g, None), cv2.NORM_HAMMING),
    "BRIEF (FAST+BRIEF)": (brief_cikar, cv2.NORM_HAMMING),
}


def eslesme_dogrulugu(n1, d1, n2, d2, norm, M):
    if d1 is None or d2 is None or len(n1) < 2 or len(n2) < 2:
        return 0, 0.0
    iyi = [m for p in cv2.BFMatcher(norm).knnMatch(d1, d2, k=2) if len(p) == 2
           for m, n in [p] if m.distance < 0.75 * n.distance]
    dogru = sum(np.hypot(*(np.array(n2[m.trainIdx].pt) - M @ np.array([*n1[m.queryIdx].pt, 1]))) < 3 for m in iyi)
    return dogru, dogru / max(len(iyi), 1)


def fast_tekrarlanabilirlik(g1, g2, M):
    """FAST sadece dedektör: orijinaldeki köşelerin ne kadarı dönüşümden sonra da (3 px) bulunuyor?"""
    k1 = en_guclu(fast.detect(g1, None))
    k2 = np.array([k.pt for k in en_guclu(fast.detect(g2, None))])
    if len(k2) == 0:
        return 0.0
    tekrar = 0
    gorunen = 0
    for k in k1:
        p = M @ np.array([*k.pt, 1])
        if 0 <= p[0] < W and 0 <= p[1] < H:
            gorunen += 1
            tekrar += np.min(np.hypot(*(k2 - p).T)) < 3
    return tekrar / max(gorunen, 1)


# ------------------------------------------------------------------ global öznitelikler
def hog_vektor(r):
    return hog(cv2.resize(gri(r), (256, 192)), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def lbp_hist(r):
    l = local_binary_pattern(gri(r), P=8, R=1, method="uniform")
    h = np.bincount(l.astype(int).ravel(), minlength=10).astype(np.float32)
    return h / h.sum()


def renk_hist(r):
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    return h / h.sum()


def benzerlik(a, b):
    """Korelasyon (-1..1): 1 = aynı dağılım."""
    return float(np.corrcoef(a, b)[0, 1])


GLOBAL = {"HOG": hog_vektor, "LBP (uniform hist.)": lbp_hist, "Renk histogramı (HSV 8x8x8)": renk_hist}


def zaman(f, r, tekrar=5):
    f(r)
    t = []
    for _ in range(tekrar):
        b = time.perf_counter(); f(r); t.append(time.perf_counter() - b)
    return np.median(t) * 1000


satirlar = ["YEREL ÖZNİTELİKLER: doğru eşleşme sayısı / doğru oranı (FAST: tekrarlanabilirlik)",
            f"{'Dönüşüm':<20}" + "".join(f"{a:>22}" for a in ["FAST (tekrar.)", *YEREL])]
for ad, (f, M) in DONUSUMLER.items():
    d = f(resim)
    hucreler = [f"%{fast_tekrarlanabilirlik(gri(resim), gri(d), M) * 100:.0f}"]
    for yad, (cikar, norm) in YEREL.items():
        n1, d1 = cikar(gri(resim))
        n2, d2 = cikar(gri(d))
        dogru, oran = eslesme_dogrulugu(n1, d1, n2, d2, norm, M)
        hucreler.append(f"{dogru} / %{oran * 100:.0f}")
    satirlar.append(f"{ad:<20}" + "".join(f"{h:>22}" for h in hucreler))

satirlar += ["", "GLOBAL ÖZNİTELİKLER: orijinal ile dönüştürülmüş görüntünün benzerliği (korelasyon, 1 = aynı)",
             f"{'Dönüşüm':<20}" + "".join(f"{a:>30}" for a in GLOBAL)]
temel = {a: f(resim) for a, f in GLOBAL.items()}
for ad, (f, _) in DONUSUMLER.items():
    d = f(resim)
    satirlar.append(f"{ad:<20}" + "".join(f"{benzerlik(temel[a], g(d)):30.3f}" for a, g in GLOBAL.items()))
satirlar.append(f"{'FARKLI SAHNE (kahve)':<20}" + "".join(f"{benzerlik(temel[a], g(baska)):30.3f}" for a, g in GLOBAL.items()))

satirlar += ["", "SÜRE (1024x768, 5 tekrar medyanı) ve VEKTÖR BOYU"]
g0 = gri(resim)
satirlar.append(f"  FAST (yalnız dedektör)  {zaman(lambda r: fast.detect(r, None), g0):7.1f} ms")
for yad, (cikar, _) in YEREL.items():
    n, dd = cikar(g0)
    satirlar.append(f"  {yad:<22}  {zaman(cikar, g0):7.1f} ms   {len(n)} nokta x {dd.shape[1]} "
                    f"{'float' if dd.dtype == np.float32 else 'bayt'}")
for a, f in GLOBAL.items():
    satirlar.append(f"  {a:<22}  {zaman(f, resim):7.1f} ms   {temel[a].size} boyut")
print("\n".join(satirlar))
with open("outputs/madde6_olcumler.txt", "w") as fh:
    fh.write("\n".join(satirlar) + "\n")
