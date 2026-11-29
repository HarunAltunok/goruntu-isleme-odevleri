# MADDE 1: Min/max değerlerini bulup parlaklığı doğrusal olarak [0, 255]'e ölçekleme
# (ölçekleme için hazır fonksiyon kullanılmadı, bkz. fonksiyonlar.kontrast_germe)
import cv2
import numpy as np
import matplotlib.pyplot as plt
from fonksiyonlar import min_max_bul, kontrast_germe

resim = cv2.imread("resimler/dusuk_kontrast.png", cv2.IMREAD_GRAYSCALE)

en_kucuk, en_buyuk = min_max_bul(resim)
gerilmis = kontrast_germe(resim, en_kucuk, en_buyuk)
print(f"Giriş aralığı : [{en_kucuk}, {en_buyuk}]  ({en_buyuk - en_kucuk + 1} seviye)")
print(f"Çıkış aralığı : [{gerilmis.min()}, {gerilmis.max()}]")
print(f"Ölçek: 255 / ({en_buyuk} - {en_kucuk}) = {255 / (en_buyuk - en_kucuk):.3f}")

# Sadece doğrulama için: OpenCV normalize ile aynı mı?
opencv = cv2.normalize(resim, None, 0, 255, cv2.NORM_MINMAX)
print(f"cv2.normalize ile en büyük fark: {np.abs(gerilmis.astype(int) - opencv).max()}")

cv2.imwrite("outputs/madde1_gerilmis.png", gerilmis)

fig, eksen = plt.subplots(2, 2, figsize=(12, 9))
eksen[0, 0].imshow(resim, cmap="gray", vmin=0, vmax=255)
eksen[0, 0].set_title(f"Düşük kontrast [{en_kucuk}, {en_buyuk}]")
eksen[0, 1].imshow(gerilmis, cmap="gray", vmin=0, vmax=255)
eksen[0, 1].set_title("Doğrusal germe sonrası [0, 255]")
for e in eksen[0]:
    e.axis("off")
eksen[1, 0].bar(range(256), np.bincount(resim.ravel(), minlength=256), width=1, color="gray")
eksen[1, 0].set_xlim(0, 255); eksen[1, 0].set_title("Giriş histogramı")
eksen[1, 1].bar(range(256), np.bincount(gerilmis.ravel(), minlength=256), width=1, color="gray")
eksen[1, 1].set_xlim(0, 255); eksen[1, 1].set_title("Çıkış histogramı")
plt.tight_layout()
plt.savefig("outputs/madde1_karsilastirma.png", dpi=90)
