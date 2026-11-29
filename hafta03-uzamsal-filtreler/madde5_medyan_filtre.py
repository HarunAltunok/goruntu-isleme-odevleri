# MADDE 5: Tuz-biber gürültüsünü önce OpenCV medianBlur, sonra kendi 5x5 medyan filtremle bastırma
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from fonksiyonlar import medyan_filtre, ortalama_filtre

temiz = cv2.imread("resimler/temiz.png", cv2.IMREAD_GRAYSCALE)
gurultulu = cv2.imread("resimler/tuz_biber.png", cv2.IMREAD_GRAYSCALE)

bas = time.perf_counter()
opencv_medyan = cv2.medianBlur(gurultulu, 5)
sure_opencv = (time.perf_counter() - bas) * 1000

bas = time.perf_counter()
benim_medyan = medyan_filtre(gurultulu, 5)
sure_benim = (time.perf_counter() - bas) * 1000

ortalama_5 = ortalama_filtre(gurultulu, 5)    # kıyas için: aynı boyutta ortalama filtre

cv2.imwrite("outputs/madde5_medyan_opencv.png", opencv_medyan)
cv2.imwrite("outputs/madde5_medyan_kendi.png", benim_medyan)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


satirlar = [
    f"Tuz-biber (%10)   PSNR: {psnr(gurultulu, temiz):.2f} dB",
    f"5x5 ortalama      PSNR: {psnr(ortalama_5, temiz):.2f} dB",
    f"OpenCV medyan 5x5 PSNR: {psnr(opencv_medyan, temiz):.2f} dB   süre: {sure_opencv:.2f} ms",
    f"Kendi medyan 5x5  PSNR: {psnr(benim_medyan, temiz):.2f} dB   süre: {sure_benim:.2f} ms",
    f"İki medyan arasındaki en büyük fark: {np.abs(benim_medyan.astype(int) - opencv_medyan).max()}",
]
print("\n".join(satirlar))
with open("outputs/madde5_psnr.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 4, figsize=(20, 8.5))
goruntuler = [(gurultulu, "Tuz-biber %10"), (ortalama_5, "5x5 ortalama"),
              (opencv_medyan, "OpenCV medianBlur 5x5"), (benim_medyan, "Kendi medyan 5x5")]
kesit = (slice(150, 330), slice(380, 620))
for i, (g, ad) in enumerate(goruntuler):
    eksen[0, i].imshow(g, cmap="gray", vmin=0, vmax=255)
    eksen[0, i].set_title(f"{ad}, {psnr(g, temiz):.1f} dB"); eksen[0, i].axis("off")
    eksen[1, i].imshow(g[kesit], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    eksen[1, i].axis("off")
plt.tight_layout()
plt.savefig("outputs/madde5_karsilastirma.png", dpi=80)
