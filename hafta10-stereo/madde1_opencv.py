# MADDE 1: OpenCV StereoBM ve StereoSGBM ile fark haritası (disparity map)
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from stereo import MAKS_FARK, veri_oku, sag_referansli, dogruluk, renkli_fark

sol, sag, gt, gecerli = veri_oku()
BLOK = 9


def opencv_bm(l, r):
    bm = cv2.StereoBM_create(numDisparities=MAKS_FARK, blockSize=BLOK)
    d = bm.compute(l, r).astype(np.float32) / 16        # çıktı 16 ile çarpılmış tam sayı
    d[d < 0] = np.nan                                   # güvenilmez/eşleşmeyen pikseller
    return d


def opencv_sgbm(l, r, blok=5):
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=MAKS_FARK, blockSize=blok,
                               P1=8 * blok * blok, P2=32 * blok * blok,
                               uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
                               mode=cv2.STEREO_SGBM_MODE_HH)
    d = sg.compute(l, r).astype(np.float32) / 16
    d[d < 0] = np.nan
    return d


satirlar = [f"{'Yöntem':<12}{'süre':>9}{'hatalı %':>10}{'kapsama %':>11}{'hatalı (bulunanlarda) %':>25}{'ort. hata':>11}"]
haritalar = {}
for ad, f in [("StereoBM", opencv_bm), ("StereoSGBM", opencv_sgbm)]:
    t0 = time.perf_counter()
    haritalar[ad] = f(sol, sag)                          # ödevdeki gibi: sol (1.) görüntüye hizalı
    sure = (time.perf_counter() - t0) * 1000
    o = dogruluk(sag_referansli(f, sol, sag), gt, gecerli)
    satirlar.append(f"{ad:<12}{sure:7.1f}ms{o['hatali_%']:10.2f}{o['kapsama_%']:11.2f}"
                    f"{o['hatali_bulunanlarda_%']:25.2f}{o['ort_hata']:11.2f}")
    cv2.imwrite(f"outputs/madde1_{ad}.png", renkli_fark(haritalar[ad]))
print("\n".join(satirlar))
with open("outputs/madde1_olcumler.txt", "w") as f:
    f.write("Hatalı: |fark - gerçek| > 1 piksel, 3. görüntüye hizalı gerçek fark haritasına göre\n")
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 3, figsize=(16, 8.4))
eksen[0, 0].imshow(sol, cmap="gray"); eksen[0, 0].set_title("Sol (1. görüntü)")
eksen[0, 1].imshow(sag, cmap="gray"); eksen[0, 1].set_title("Sağ (3. görüntü)")
eksen[0, 2].imshow(np.abs(sol.astype(int) - sag), cmap="gray"); eksen[0, 2].set_title("|sol - sağ|: kayma yakın nesnede büyük")
for e, ad in zip(eksen[1, :2], ["StereoBM", "StereoSGBM"]):
    im = e.imshow(haritalar[ad], cmap="jet", vmin=0, vmax=MAKS_FARK); e.set_title(f"{ad} (siyah/beyaz = geçersiz)")
    e.set_facecolor("black")
im = eksen[1, 2].imshow(np.where(gecerli, gt, np.nan), cmap="jet", vmin=0, vmax=MAKS_FARK)
eksen[1, 2].set_title("Gerçek fark (3. görüntüye hizalı)"); eksen[1, 2].set_facecolor("black")
for e in eksen.ravel():
    e.axis("off")
fig.colorbar(im, ax=eksen[1, :], fraction=0.02, label="fark (piksel): kırmızı = yakın, mavi = uzak")
plt.savefig("outputs/madde1_karsilastirma.png", dpi=85, bbox_inches="tight")
