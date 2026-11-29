# MADDE 4: 3x3 ortalama filtresini konvolüsyon ile gezdirip gürültüyü bastırma
import cv2
import numpy as np
import matplotlib.pyplot as plt
from fonksiyonlar import konvolusyon

temiz = cv2.imread("resimler/temiz.png", cv2.IMREAD_GRAYSCALE)
gurultulu = cv2.imread("resimler/gurultulu_gauss.png", cv2.IMREAD_GRAYSCALE)

cekirdek = np.ones((3, 3), dtype=np.float32) / 9      # 3x3 ortalama çekirdeği
print("Çekirdek:\n", cekirdek)
filtreli = np.clip(np.rint(konvolusyon(gurultulu, cekirdek)), 0, 255).astype(np.uint8)
cv2.imwrite("outputs/madde4_ortalama_3x3.png", filtreli)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


satirlar = [
    f"Gürültülü  PSNR: {psnr(gurultulu, temiz):.2f} dB",
    f"3x3 ortalama PSNR: {psnr(filtreli, temiz):.2f} dB",
    f"cv2.blur ile en büyük fark: {np.abs(filtreli.astype(int) - cv2.blur(gurultulu, (3, 3))).max()}",
]
print("\n".join(satirlar))
with open("outputs/madde4_psnr.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 3, figsize=(17, 9))
ust = [(temiz, "Temiz"), (gurultulu, f"Gauss gürültülü (σ=25), {psnr(gurultulu, temiz):.1f} dB"),
       (filtreli, f"3x3 ortalama, {psnr(filtreli, temiz):.1f} dB")]
kesit = (slice(150, 330), slice(380, 620))          # kafa ve kamera bölgesi
for i, (g, ad) in enumerate(ust):
    eksen[0, i].imshow(g, cmap="gray", vmin=0, vmax=255); eksen[0, i].set_title(ad); eksen[0, i].axis("off")
    eksen[1, i].imshow(g[kesit], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    eksen[1, i].set_title("Yakın plan"); eksen[1, i].axis("off")
plt.tight_layout()
plt.savefig("outputs/madde4_karsilastirma.png", dpi=90)
