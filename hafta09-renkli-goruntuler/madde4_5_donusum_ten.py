# MADDE 4: RGB BMP görüntüyü HSV, HSI, YUV ve CIE Lab uzaylarına çevirip BMP olarak kaydetme
# MADDE 5: İnsan tenini RGB'de ayırma, ten dışını tam kırmızı gösterme; aynısını YCrCb ve HSV'de yapma
import cv2
import numpy as np
import matplotlib.pyplot as plt
from renk9 import bgr2hsi, ten_rgb, ten_ycrcb, ten_hsv, temizle, ten_disini_kirmizi_yap

resim = cv2.imread("resimler/renkli_1000.bmp", cv2.IMREAD_COLOR)

# ------------------------------------------------------------------ Madde 4
donusumler = {
    "HSV": cv2.cvtColor(resim, cv2.COLOR_BGR2HSV),         # H 0-179, S, V 0-255
    "HSI": bgr2hsi(resim),                                  # kendi fonksiyonum (OpenCV'de yok)
    "YUV": cv2.cvtColor(resim, cv2.COLOR_BGR2YUV),
    "Lab": cv2.cvtColor(resim, cv2.COLOR_BGR2Lab),          # 8 bit: L*255/100, a+128, b+128
}
kanal_adlari = {"HSV": "HSV", "HSI": "HSI", "YUV": "YUV", "Lab": "Lab"}
fig, eksen = plt.subplots(4, 4, figsize=(16, 16))
for satir, (ad, d) in enumerate(donusumler.items()):
    cv2.imwrite(f"outputs/madde4_{ad}.bmp", d)              # 3 kanallı BMP; görüntüleyici BGR sanar
    eksen[satir, 0].imshow(d[:, :, ::-1]); eksen[satir, 0].set_title(f"{ad} (3 kanal BGR gibi gösterilirse)")
    for k in range(3):
        eksen[satir, k + 1].imshow(d[:, :, k], cmap="gray"); eksen[satir, k + 1].set_title(f"{ad}: {kanal_adlari[ad][k]}")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde4_donusumler.png", dpi=60)

# ------------------------------------------------------------------ Madde 5
maskeler = {"RGB": temizle(ten_rgb(resim)), "YCrCb": temizle(ten_ycrcb(resim)), "HSV": temizle(ten_hsv(resim))}
fig, eksen = plt.subplots(2, 4, figsize=(20, 10.5))
eksen[0, 0].imshow(resim[:, :, ::-1]); eksen[0, 0].set_title("Giriş")
eksen[1, 0].axis("off")
satirlar = []
for j, (ad, m) in enumerate(maskeler.items(), start=1):
    sonuc = ten_disini_kirmizi_yap(resim, m)
    cv2.imwrite(f"outputs/madde5_ten_{ad}.bmp", sonuc)
    eksen[0, j].imshow(sonuc[:, :, ::-1]); eksen[0, j].set_title(f"{ad}: ten dışı kırmızı (%{m.mean() * 100:.1f} ten)")
    eksen[1, j].imshow(sonuc[250:600, 300:650, ::-1]); eksen[1, j].set_title(f"{ad}: yüz yakın plan")
    satirlar.append(f"{ad:<6} ten olarak işaretlenen: %{m.mean() * 100:.2f}")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde5_ten.png", dpi=65)

# Kurallar arasındaki anlaşma
a, b, c = maskeler["RGB"], maskeler["YCrCb"], maskeler["HSV"]
satirlar.append(f"Üç kuralın da ten dediği: %{(a & b & c).mean() * 100:.2f}, "
                f"yalnız RGB: %{(a & ~b & ~c).mean() * 100:.2f}, yalnız YCrCb: %{(b & ~a & ~c).mean() * 100:.2f}, "
                f"yalnız HSV: %{(c & ~a & ~b).mean() * 100:.2f}")
print("\n".join(satirlar))
with open("outputs/madde5_ten.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
