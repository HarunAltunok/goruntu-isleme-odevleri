# MADDE 5: 3x3 Laplacian ile kenar tespiti (önce Gauss ile hafif yumuşatma)
# MADDE 6: 7x7 Laplacian of Gaussian (LoG) ile kenar tespiti
# Görsel karşılaştırma gerçek fotoğrafta; sayısal karşılaştırma madde7_karsilastirma.py'de.
import cv2
import numpy as np
import matplotlib.pyplot as plt
from kenar import (LAPLACIAN, PREWITT_X, PREWITT_Y, SOBEL_X, SOBEL_Y, log_cekirdegi,
                   gauss_yumusat, filtrele, gradyan, sifir_gecisi, goster)

resim = cv2.imread("resimler/gercek.png", cv2.IMREAD_GRAYSCALE)
yumusak = gauss_yumusat(resim, 5, 1.0)

log7 = log_cekirdegi(7, 1.0)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("7x7 LoG çekirdeği (sigma=1, toplam=%.1e):\n" % log7.sum(), log7)

lap = filtrele(yumusak, LAPLACIAN)               # madde 5: Gauss + Laplacian
lap_ham = filtrele(resim, LAPLACIAN)             # karşılaştırma: Gauss'suz Laplacian
log_cevap = filtrele(resim, log7)                # madde 6: LoG zaten Gauss içerir

# Sıfır geçişi eşikleri: cevabın büyüklüğüne göre (en güçlü %10'luk dilim civarı)
lap_kenar = sifir_gecisi(lap, np.percentile(np.abs(lap), 90))
lap_ham_kenar = sifir_gecisi(lap_ham, np.percentile(np.abs(lap_ham), 90))
log_kenar = sifir_gecisi(log_cevap, np.percentile(np.abs(log_cevap), 90))

_, _, prewitt = gradyan(yumusak, PREWITT_X, PREWITT_Y)
_, _, sobel = gradyan(yumusak, SOBEL_X, SOBEL_Y)

cv2.imwrite("outputs/madde5_laplacian_cevap.png", goster(lap))
cv2.imwrite("outputs/madde5_laplacian_kenar.png", lap_kenar.astype(np.uint8) * 255)
cv2.imwrite("outputs/madde6_log_cevap.png", goster(log_cevap))
cv2.imwrite("outputs/madde6_log_kenar.png", log_kenar.astype(np.uint8) * 255)

fig, eksen = plt.subplots(2, 4, figsize=(20, 8.5))
paneller = [
    (goster(prewitt), "Gauss + Prewitt büyüklük"), (goster(sobel), "Gauss + Sobel büyüklük"),
    (goster(lap), "Gauss + Laplacian |cevap|"), (goster(log_cevap), "LoG 7x7 |cevap|"),
    (lap_ham_kenar, "Laplacian sıfır geçişi (Gauss YOK)"), (lap_kenar, "Gauss + Laplacian sıfır geçişi"),
    (log_kenar, "LoG sıfır geçişi"), (None, "LoG 7x7 çekirdeği"),
]
for e, (g, ad) in zip(eksen.ravel(), paneller):
    if g is None:
        e.imshow(log7, cmap="coolwarm"); e.set_title(ad)
        for (i, j), v in np.ndenumerate(log7):
            e.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        e.set_xticks([]); e.set_yticks([])
        continue
    e.imshow(g, cmap="gray"); e.set_title(ad); e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde5_6_karsilastirma.png", dpi=80)

# Yakın plan: yüz bölgesi
kesit = (slice(80, 330), slice(300, 600))
fig, eksen = plt.subplots(1, 4, figsize=(20, 4.6))
for e, (g, ad) in zip(eksen, [(resim, "Giriş"), (goster(sobel), "Gauss + Sobel"),
                               (lap_kenar, "Gauss + Laplacian"), (log_kenar, "LoG 7x7")]):
    e.imshow(g[kesit], cmap="gray", interpolation="nearest"); e.set_title(ad); e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde5_6_yakin_plan.png", dpi=80)
