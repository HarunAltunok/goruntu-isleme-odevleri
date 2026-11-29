# MADDE 3: OpenCV CLAHE ile düzeltme, ardından CLAHE'nin hazır fonksiyonsuz gerçeklenmesi
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from fonksiyonlar import clahe, clahe_tablolari, histogram_esitle

KIRPMA_LIMITI = 2.0
IZGARA = (8, 8)

resim = cv2.imread("resimler/ay.png", cv2.IMREAD_GRAYSCALE)

# 1) OpenCV'nin hazır CLAHE fonksiyonu
bas = time.perf_counter()
opencv_sonuc = cv2.createCLAHE(clipLimit=KIRPMA_LIMITI, tileGridSize=IZGARA).apply(resim)
sure_opencv = (time.perf_counter() - bas) * 1000

# 2) Kendi CLAHE gerçeklemem
bas = time.perf_counter()
benim_sonuc = clahe(resim, KIRPMA_LIMITI, IZGARA)
sure_benim = (time.perf_counter() - bas) * 1000

# 3) Karşılaştırma için interpolasyonsuz hali (her karo yalnız kendi tablosuyla)
tablolar = clahe_tablolari(resim, KIRPMA_LIMITI, IZGARA)
kh, kw = resim.shape[0] // IZGARA[0], resim.shape[1] // IZGARA[1]
interpolasyonsuz = np.empty_like(resim)
for ty in range(IZGARA[0]):
    for tx in range(IZGARA[1]):
        dilim = (slice(ty * kh, (ty + 1) * kh), slice(tx * kw, (tx + 1) * kw))
        interpolasyonsuz[dilim] = tablolar[ty, tx][resim[dilim]]

fark = np.abs(benim_sonuc.astype(int) - opencv_sonuc)
satirlar = [
    f"Kırpma limiti {KIRPMA_LIMITI}, ızgara {IZGARA}",
    f"OpenCV CLAHE: {sure_opencv:.2f} ms   kendi CLAHE: {sure_benim:.2f} ms",
    f"En büyük fark: {fark.max()}   farklı piksel: {(fark > 0).sum()} / {fark.size}"
    f"   ortalama mutlak fark: {fark.mean():.5f}",
]
print("\n".join(satirlar))
with open("outputs/madde3_karsilastirma.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

cv2.imwrite("outputs/madde3_clahe_opencv.png", opencv_sonuc)
cv2.imwrite("outputs/madde3_clahe_kendi.png", benim_sonuc)

fig, eksen = plt.subplots(2, 3, figsize=(17, 9.5))
goruntuler = [(resim, "Giriş"), (histogram_esitle(resim), "Global histogram eşitleme"),
              (interpolasyonsuz, "Karo tabloları, interpolasyonsuz"),
              (opencv_sonuc, "OpenCV CLAHE"), (benim_sonuc, "Kendi CLAHE"),
              (fark * 255, f"Fark (en fazla {fark.max()}, {(fark > 0).sum()} piksel)")]
for e, (g, ad) in zip(eksen.ravel(), goruntuler):
    e.imshow(g, cmap="gray", vmin=0, vmax=255); e.set_title(ad); e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde3_karsilastirma.png", dpi=90)
