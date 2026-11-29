# MADDE 1: Gri seviye görüntüde 8-bit -> 6-bit parlaklık nicemleme
import cv2
import numpy as np
import matplotlib.pyplot as plt

RESIM_YOLU = "resimler/gri.png"

gri = cv2.imread(RESIM_YOLU, cv2.IMREAD_GRAYSCALE)
gri = cv2.resize(gri, (1024, 768))

# 8 bit = 256 seviye, 6 bit = 64 seviye. Her 4 komşu seviye tek seviyeye düşer.
# Alt 2 biti atıyoruz: 0-3 -> 0, 4-7 -> 4, ..., 252-255 -> 252
# (sağa 2 kaydırınca 0..63 arası 6 bitlik kod elde edilir, sola 2 kaydırınca
#  tekrar 0..255 ölçeğinde gösterilebilir hale gelir)
kod_6bit = gri >> 2              # 0..63
nicemli = kod_6bit << 2          # 0..252, ekranda gösterim için

# Gösterimde siyah-beyaz aralığı tam kullansın diye 0..255'e de gerilebilir:
nicemli_gerilmis = (kod_6bit.astype(np.float32) * 255 / 63).round().astype(np.uint8)

fark = np.abs(gri.astype(np.int16) - nicemli.astype(np.int16))
mse = np.mean(fark.astype(np.float64) ** 2)
psnr = 10 * np.log10(255 ** 2 / mse)

print(f"Orijinal farklı seviye sayısı : {len(np.unique(gri))}")
print(f"6-bit farklı seviye sayısı    : {len(np.unique(nicemli))}")
print(f"En büyük piksel hatası        : {fark.max()}")
print(f"MSE = {mse:.3f}   PSNR = {psnr:.2f} dB")

cv2.imwrite("outputs/madde1_6bit.png", nicemli)
cv2.imwrite("outputs/madde1_6bit_gerilmis.png", nicemli_gerilmis)

fig, eksen = plt.subplots(2, 3, figsize=(15, 8))
eksen[0, 0].imshow(gri, cmap="gray", vmin=0, vmax=255); eksen[0, 0].set_title("Orijinal (8 bit, 256 seviye)")
eksen[0, 1].imshow(nicemli, cmap="gray", vmin=0, vmax=255); eksen[0, 1].set_title("Nicemlenmiş (6 bit, 64 seviye)")
eksen[0, 2].imshow(fark * 60, cmap="gray"); eksen[0, 2].set_title("Fark x60 (en fazla 3)")
for e in eksen[0]:
    e.axis("off")
eksen[1, 0].bar(range(256), np.bincount(gri.ravel(), minlength=256), width=1)
eksen[1, 0].set_title("8 bit histogram")
eksen[1, 1].bar(range(256), np.bincount(nicemli.ravel(), minlength=256), width=1)
eksen[1, 1].set_title("6 bit histogram (her 4 seviyede bir çubuk)")
# Yakından bakınca kademeler görünsün: küçük bir bölgeyi büyüt
eksen[1, 2].imshow(np.hstack([gri[300:340, 400:440], nicemli[300:340, 400:440]]),
                   cmap="gray", interpolation="nearest")
eksen[1, 2].set_title("Yakın plan: sol 8 bit, sağ 6 bit"); eksen[1, 2].axis("off")
plt.tight_layout()
plt.savefig("outputs/madde1_karsilastirma.png", dpi=100)
print("Kaydedildi: outputs/madde1_*.png")
