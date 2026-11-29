# MADDE 1: [[-1 0 1],[-1 0 1],[-1 0 1]] Prewitt filtresi (önce Gauss ile hafif yumuşatma)
# MADDE 2: [[-1 -1 -1],[0 0 0],[1 1 1]] Prewitt filtresi (önce Gauss ile hafif yumuşatma)
# MADDE 3: 3x3 yatay ve dikey Sobel filtreleri (önce Gauss ile hafif yumuşatma)
import cv2
import numpy as np
import matplotlib.pyplot as plt
from kenar import PREWITT_X, PREWITT_Y, SOBEL_X, SOBEL_Y, gauss_yumusat, gradyan, goster

resim = cv2.imread("resimler/gercek.png", cv2.IMREAD_GRAYSCALE)
yumusak = gauss_yumusat(resim, 5, 1.0)          # hafif yumuşatma: 5x5, sigma = 1

px, py, prewitt = gradyan(yumusak, PREWITT_X, PREWITT_Y)
sx, sy, sobel = gradyan(yumusak, SOBEL_X, SOBEL_Y)

# Doğrulama: kendi Sobel çekirdeğim OpenCV'nin cv2.Sobel'i ile aynı sonucu veriyor mu?
sx_cv = cv2.Sobel(yumusak.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
print(f"cv2.Sobel ile en büyük fark: {np.abs(sx - sx_cv).max():.4f}")
print(f"Prewitt büyüklük ortalaması: {prewitt.mean():.2f}   Sobel: {sobel.mean():.2f}"
      f"   oran: {sobel.mean() / prewitt.mean():.3f}")

for ad, g in [("madde1_prewitt_x", px), ("madde2_prewitt_y", py), ("madde3_sobel_x", sx),
              ("madde3_sobel_y", sy), ("madde1_2_prewitt_buyukluk", prewitt), ("madde3_sobel_buyukluk", sobel)]:
    cv2.imwrite(f"outputs/{ad}.png", goster(g))

fig, eksen = plt.subplots(2, 4, figsize=(20, 8.5))
eksen[0, 0].imshow(resim, cmap="gray"); eksen[0, 0].set_title("Giriş")
eksen[1, 0].imshow(yumusak, cmap="gray"); eksen[1, 0].set_title("Gauss 5x5, σ=1")
paneller = [(px, "Prewitt X (madde 1)"), (py, "Prewitt Y (madde 2)"), (prewitt, "Prewitt büyüklük"),
            (sx, "Sobel X (madde 3)"), (sy, "Sobel Y (madde 3)"), (sobel, "Sobel büyüklük")]
for e, (g, ad) in zip([eksen[0, 1], eksen[0, 2], eksen[0, 3], eksen[1, 1], eksen[1, 2], eksen[1, 3]], paneller):
    # X/Y yanıtları işaretli: gri = 0, beyaz = pozitif, siyah = negatif
    if "büyüklük" in ad:
        e.imshow(goster(g), cmap="gray")
    else:
        s = np.percentile(np.abs(g), 99.5)
        e.imshow(g, cmap="gray", vmin=-s, vmax=s)
    e.set_title(ad)
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde1_2_3_karsilastirma.png", dpi=80)
