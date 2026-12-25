# MADDE 3: İki öznitelik vektörünün yakınlığını ölçen ölçüt ve denenmesi
#  a) Hazır fonksiyonlarla doğrulama
#  b) Aynı ROI'nin değiştirilmiş halleri ile farklı ROI'ler ayrılıyor mu?
#  c) 5 sınıftan 15 resimde her resmin en yakını aynı sınıftan mı?
import glob
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from oznitelik import (hog_vektoru, kesisim, ki_kare, kosinus, lbp_vektoru, oklid, oznitelik_vektoru,
                       renk_vektoru, roi_al, yakinlik)
from roiler import ROILER

rapor = []


def yaz(s=""):
    print(s)
    rapor.append(s)


resim = cv2.imread("resimler/renkli.png")
H, W = resim.shape[:2]
kutu = ROILER["yüz"]
x, y, w, h = kutu
yuz, bayrak = roi_al(resim, kutu), roi_al(resim, ROILER["bayrak"])

# ---------------- a) doğrulama
a, b = renk_vektoru(yuz).astype(np.float32), renk_vektoru(bayrak).astype(np.float32)
yaz("a) Kendi ölçütlerim ile hazır fonksiyonların farkı (yüz - bayrak, renk vektörü)")
yaz(f"   Öklid    : {abs(oklid(a, b) - cv2.norm(a, b, cv2.NORM_L2)):.1e}  (cv2.norm)")
yaz(f"   ki-kare  : {abs(ki_kare(a, b) - cv2.compareHist(a, b, cv2.HISTCMP_CHISQR_ALT) / 4):.1e}  (cv2.compareHist CHISQR_ALT / 4)")
yaz(f"   kesişim  : {abs(kesisim(a, b) * a.sum() - cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT)):.1e}  (cv2.compareHist INTERSECT)")
yaz(f"   kosinüs  : {abs(kosinus(a, b) - a @ b / np.linalg.norm(a) / np.linalg.norm(b)):.1e}  (numpy)")

# ---------------- b) değiştirilmiş ROI'ler
rng = np.random.default_rng(0)
don = cv2.getRotationMatrix2D((x + w / 2, y + h / 2), 15, 1.0)
adaylar = {
    "aynı ROI": yuz,
    "10 piksel kaymış": roi_al(resim, (x + 10, y + 10, w, h)),
    "%20 geniş ROI": roi_al(resim, (x - w // 10, y - h // 10, w * 6 // 5, h * 6 // 5)),
    "15° dönmüş": roi_al(cv2.warpAffine(resim, don, (W, H)), kutu),
    "parlaklık x0.7": roi_al(cv2.convertScaleAbs(resim, alpha=0.7), kutu),
    "gürültü σ=15": roi_al(np.clip(resim + rng.normal(0, 15, resim.shape), 0, 255).astype(np.uint8), kutu),
    "FARKLI: bayrak": bayrak,
    "FARKLI: giysi": roi_al(resim, ROILER["giysi"]),
}
turler = [("renk",), ("lbp",), ("hog",), ("renk", "lbp", "hog")]
yaz("\nb) 'yüz' ROI'sine yakınlık = 1 / (1 + Öklid)  (1 = aynı)")
yaz(f"   {'aday':<18}" + "".join(f"{'+'.join(t):>14}" for t in turler))
tablo = np.array([[yakinlik(oznitelik_vektoru(yuz, t), oznitelik_vektoru(r, t)) for t in turler]
                  for r in adaylar.values()])
for ad, satir in zip(adaylar, tablo):
    yaz(f"   {ad:<18}" + "".join(f"{d:>14.3f}" for d in satir))
yaz("   pay (en kötü benzer - en iyi farklı):" + "".join(f"  {'+'.join(t)} {d:+.3f}" for t, d in
                                                        zip(turler, tablo[1:6].min(axis=0) - tablo[6:].max(axis=0))))

fig, eksen = plt.subplots(1, len(adaylar), figsize=(3 * len(adaylar), 3.6))
for e, (ad, r), satir in zip(eksen, adaylar.items(), tablo):
    e.imshow(r[:, :, ::-1]); e.set_title(f"{ad}\nyakınlık {satir[-1]:.3f}"); e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde3_roi_yakinlik.png", dpi=65, bbox_inches="tight")

# ---------------- c) küçük resim arama deneyi
yollar = sorted(glob.glob("resimler/caltech/*.jpg"))
siniflar = [os.path.basename(p).rsplit("_", 1)[0] for p in yollar]
roiler = [roi_al(cv2.imread(p)) for p in yollar]
yaz("\nc) 15 resimde (5 sınıf x 3) en yakın komşusu aynı sınıftan olan resim sayısı")
olcutler = {"Öklid": oklid, "kosinüs": lambda p, q: 1 - kosinus(p, q), "ki-kare": ki_kare,
            "kesişim": lambda p, q: 1 - kesisim(p, q)}
yaz(f"   {'':<18}" + "".join(f"{o:>10}" for o in olcutler))
for t in turler:
    X = [oznitelik_vektoru(r, t) for r in roiler]
    satir = []
    for f in olcutler.values():
        D = np.array([[f(p, q) for q in X] for p in X])
        np.fill_diagonal(D, np.inf)
        satir.append(sum(siniflar[i] == siniflar[j] for i, j in enumerate(D.argmin(axis=1))))
    yaz(f"   {'+'.join(t):<18}" + "".join(f"{s:>7}/15" for s in satir))

X = [oznitelik_vektoru(r) for r in roiler]
D = np.array([[yakinlik(p, q) for q in X] for p in X])
ayni = np.array([[p == q for q in siniflar] for p in siniflar])
kosegen = np.eye(len(X), dtype=bool)
yaz(f"   birleşik vektörde ortalama yakınlık: aynı sınıf {D[ayni & ~kosegen].mean():.3f}, farklı sınıf {D[~ayni].mean():.3f}")
fig, e = plt.subplots(figsize=(9, 8))
goster = np.where(kosegen, np.nan, D)
im = e.imshow(goster, cmap="viridis"); plt.colorbar(im, label="yakınlık = 1 / (1 + Öklid)")
e.set_xticks(range(len(X)), siniflar, rotation=90); e.set_yticks(range(len(X)), siniflar)
e.set_title("Birleşik vektörler arası yakınlık (köşegen boş bırakıldı)")
plt.tight_layout()
plt.savefig("outputs/madde3_yakinlik_matrisi.png", dpi=75)
with open("outputs/madde3_sonuclar.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(rapor) + "\n")
