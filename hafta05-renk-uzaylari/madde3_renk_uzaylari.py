# MADDE 3: Renk uzayı dönüşüm fonksiyonları ve OpenCV ile sayısal karşılaştırma
# Dönüşüm fonksiyonları bir listede tutulup tek bir çağırıcıya parametre olarak verilir
# (C++'taki fonksiyon pointer'ı dizisinin Python karşılığı).
import cv2
import numpy as np
import matplotlib.pyplot as plt
from renk import bgr2gray, bgr2ycrcb, bgr2hsv, bgr2lab_float, donustur

resim = cv2.imread("resimler/renkli.png")

# (ad, kendi fonksiyonum, OpenCV kodu, float girdi mi)
DONUSUMLER = [
    ("GRAY", bgr2gray, cv2.COLOR_BGR2GRAY, False),
    ("YCrCb", bgr2ycrcb, cv2.COLOR_BGR2YCrCb, False),
    ("HSV", bgr2hsv, cv2.COLOR_BGR2HSV, False),
    ("Lab (float32)", bgr2lab_float, cv2.COLOR_BGR2Lab, True),
]

# 2^24 = 16 777 216 olası rengin hepsi (her rengi bir kez test etmek için)
tum_renkler = np.stack(np.meshgrid(np.arange(256), np.arange(256), np.arange(256), indexing="ij"),
                       axis=-1).reshape(4096, 4096, 3).astype(np.uint8)


def hata(benim, opencv):
    fark = np.abs(benim.astype(np.float64) - opencv)
    return fark.sum(), fark.max(), int(np.count_nonzero(fark.reshape(fark.shape[0], fark.shape[1], -1).max(axis=2)))


satirlar = [f"{'Dönüşüm':<15}{'Görüntü SAD':>14}{'en büyük':>10}  |  {'16.7M renk: farklı renk':>24}{'en büyük':>10}"]
ciktilar = {}
for ad, fonksiyon, kod, float_mi in DONUSUMLER:
    girdi = resim.astype(np.float32) / 255 if float_mi else resim
    benim = donustur(girdi, fonksiyon)                # fonksiyon parametre olarak geçiyor
    opencv = cv2.cvtColor(girdi, kod)
    sad, enb, _ = hata(benim, opencv)
    tg = tum_renkler.astype(np.float32) / 255 if float_mi else tum_renkler
    _, t_enb, t_farkli = hata(donustur(tg, fonksiyon), cv2.cvtColor(tg, kod))
    ciktilar[ad] = (benim, opencv)
    satirlar.append(f"{ad:<15}{sad:14.2f}{enb:10.4f}  |  {t_farkli:>12} / 16777216{t_enb:10.4f}")
print("\n".join(satirlar))
with open("outputs/madde3_hatalar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

# Kanalların görselleştirilmesi (kendi dönüşümlerimle)
fig, eksen = plt.subplots(3, 4, figsize=(19, 11))
eksen[0, 0].imshow(resim[:, :, ::-1]); eksen[0, 0].set_title("Giriş (RGB)")
eksen[0, 1].imshow(ciktilar["GRAY"][0], cmap="gray"); eksen[0, 1].set_title("GRAY")
eksen[0, 2].axis("off"); eksen[0, 3].axis("off")
for satir, (ad, adlar) in enumerate([("YCrCb", ["Y", "Cr", "Cb"]), ("HSV", ["H (0-179)", "S", "V"])], start=1):
    for k in range(3):
        eksen[satir, k].imshow(ciktilar[ad][0][:, :, k], cmap="hsv" if adlar[k].startswith("H") else "gray")
        eksen[satir, k].set_title(f"{ad}: {adlar[k]}")
lab = ciktilar["Lab (float32)"][0]
eksen[1, 3].imshow(lab[:, :, 0], cmap="gray"); eksen[1, 3].set_title("Lab: L (0-100)")
eksen[2, 3].imshow(lab[:, :, 1], cmap="RdYlGn_r"); eksen[2, 3].set_title("Lab: a (yeşil ↔ kırmızı)")
for e in eksen.ravel():
    e.set_xticks([]); e.set_yticks([])
plt.tight_layout()
plt.savefig("outputs/madde3_kanallar.png", dpi=75)
