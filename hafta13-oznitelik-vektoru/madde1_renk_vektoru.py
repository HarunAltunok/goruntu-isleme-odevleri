# MADDE 1: Resmin belli bir bölgesinden (ROI) çıkarılan renk histogramını öznitelik vektörüne çevirme
import cv2
import numpy as np
import matplotlib.pyplot as plt
from oznitelik import RENK_SELE, histogram, histogram_dongu, renk_vektoru, roi_al
from roiler import ROILER

resim = cv2.imread("resimler/renkli.png")
hsv = cv2.cvtColor(roi_al(resim, ROILER["yüz"]), cv2.COLOR_BGR2HSV)
for k, (sele, ust) in enumerate(zip(RENK_SELE, (180, 256, 256))):
    benim = histogram(hsv[:, :, k], sele, ust)
    assert np.array_equal(benim, histogram_dongu(hsv[:, :, k], sele, ust))
    opencv = cv2.calcHist([hsv], [k], None, [sele], [0, ust]).ravel()
    print(f"{'HSV'[k]}: {sele} sele, toplam {benim.sum()}, döngüyle aynı, cv2.calcHist ile en büyük fark "
          f"{np.abs(benim - opencv).max():.0f}")

fig, eksen = plt.subplots(2, len(ROILER) + 1, figsize=(5 * (len(ROILER) + 1), 8))
cizim = resim.copy()
for (ad, (x, y, w, h)), renk in zip(ROILER.items(), [(0, 0, 255), (0, 200, 0), (255, 0, 0)]):
    cv2.rectangle(cizim, (x, y), (x + w, y + h), renk, 5)
eksen[0, 0].imshow(cizim[:, :, ::-1]); eksen[0, 0].set_title("Seçilen ROI'ler"); eksen[0, 0].axis("off")
eksen[1, 0].axis("off")
vektorler = {}
for i, (ad, roi) in enumerate(ROILER.items(), 1):
    parca = roi_al(resim, roi)
    v = vektorler[ad] = renk_vektoru(parca)
    eksen[0, i].imshow(parca[:, :, ::-1]); eksen[0, i].set_title(f"{ad} (128x128)"); eksen[0, i].axis("off")
    eksen[1, i].bar(range(v.size), v, width=1)
    for s in (32, 64, 96):
        eksen[1, i].axvline(s - 0.5, color="gray", lw=0.8, ls="--")
    eksen[1, i].set_title(f"Renk vektörü ({v.size} boyut)")
    eksen[1, i].set_xlabel("Vektör indisi (4 bölge x [16 H + 8 S + 8 V])"); eksen[1, i].set_ylabel("Piksel oranı")
    eksen[1, i].set_ylim(0, 1)
plt.tight_layout()
plt.savefig("outputs/madde1_renk_vektoru.png", dpi=65)
np.savetxt("outputs/madde1_renk_vektorleri.csv", np.array(list(vektorler.values())), delimiter=",", fmt="%.5f",
           header=" ; ".join(vektorler), encoding="utf-8")
