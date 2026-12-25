# MADDE 2: Aynı ROI'lerden LBP histogramı, HOG ve diğer özniteliklerin (renk momentleri, Hu
# momentleri) vektöre çevrilmesi ve hepsinin tek vektörde birleştirilmesi
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog as sk_hog
from oznitelik import (CIKARICILAR, hog_vektoru, hu_vektoru, lbp, lbp_vektoru, oznitelik_vektoru,
                       renk_momentleri, roi_al)
from roiler import ROILER

resim = cv2.imread("resimler/renkli.png")
satirlar = []
fig, eksen = plt.subplots(len(ROILER), 5, figsize=(26, 4.6 * len(ROILER)))
birlesik = {}
for i, (ad, kutu) in enumerate(ROILER.items()):
    roi = roi_al(resim, kutu)
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    v_lbp, v_hog, v_mom, v_hu = lbp_vektoru(roi), hog_vektoru(roi), renk_momentleri(roi), hu_vektoru(roi)
    birlesik[ad] = oznitelik_vektoru(roi)

    # Kendi HOG'um scikit-image'in aynı parametreli HOG'u ile karşılaştırılır
    sk, sk_resim = sk_hog(gri, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                          block_norm="L2-Hys", visualize=True)
    satirlar.append(f"{ad:<7} LBP {v_lbp.size}, HOG {v_hog.size}, renk momenti {v_mom.size}, Hu {v_hu.size}, "
                    f"birleşik {birlesik[ad].size} | HOG - skimage en büyük fark {np.abs(v_hog - sk).max():.1e}")
    satirlar.append(f"        renk momentleri: {np.round(v_mom, 3)}")
    satirlar.append(f"        Hu (log): {np.round(v_hu, 3)}")

    eksen[i, 0].imshow(roi[:, :, ::-1]); eksen[i, 0].set_title(f"ROI: {ad}")
    eksen[i, 1].imshow(lbp(gri), cmap="gray"); eksen[i, 1].set_title("LBP kodları")
    eksen[i, 3].imshow(np.sqrt(sk_resim), cmap="gray"); eksen[i, 3].set_title("HOG yönleri")
    for j in (0, 1, 3):
        eksen[i, j].axis("off")
    eksen[i, 2].plot(v_lbp, lw=0.7); eksen[i, 2].set_title(f"LBP vektörü ({v_lbp.size})")
    eksen[i, 4].plot(v_hog, lw=0.5); eksen[i, 4].set_title(f"HOG vektörü ({v_hog.size})")
    for j, etiket in ((2, "Piksel oranı"), (4, "Normalize gradyan")):
        eksen[i, j].set_xlabel("Vektör indisi"); eksen[i, j].set_ylabel(etiket)
plt.tight_layout()
plt.savefig("outputs/madde2_vektorler.png", dpi=50)

# Birleştirirken neden her blok ayrı normalize ediliyor?
yuz = roi_al(resim, ROILER["yüz"])
ham = {t: f(yuz) for t, f in CIKARICILAR.items()}
toplam = sum((v ** 2).sum() for v in ham.values())
satirlar.append("Normalizasyonsuz birleşimde kare toplamının payı: " +
                ", ".join(f"{t} %{100 * (v ** 2).sum() / toplam:.1f}" for t, v in ham.items()) +
                " | blok bazında L2 sonrası her biri %33.3")
print("\n".join(satirlar))
with open("outputs/madde2_boyutlar.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
np.savez_compressed("outputs/madde2_birlesik_vektorler.npz", adlar=list(birlesik), vektorler=np.array(list(birlesik.values())))
