# MADDE 2: 256 değerli histogram -> CDF -> histogram eşitleme
# (histogram, CDF ve eşitleme için hazır fonksiyon kullanılmadı, bkz. fonksiyonlar.py)
import cv2
import numpy as np
import matplotlib.pyplot as plt
from fonksiyonlar import histogram_hesapla, cdf_hesapla, esitleme_tablosu

resim = cv2.imread("resimler/ay.png", cv2.IMREAD_GRAYSCALE)

hist = histogram_hesapla(resim)
cdf = cdf_hesapla(hist)
lut = esitleme_tablosu(hist)
esit = lut[resim]
cv2.imwrite("outputs/madde2_esitlenmis.png", esit)

hist_yeni = histogram_hesapla(esit)
cdf_yeni = cdf_hesapla(hist_yeni)

# Sadece doğrulama: OpenCV equalizeHist ile aynı mı?
fark = np.abs(esit.astype(int) - cv2.equalizeHist(resim))
print(f"Toplam piksel: {cdf[-1]},  cv2.equalizeHist ile en büyük fark: {fark.max()}")
print(f"Giriş std: {resim.std():.1f}  ->  çıkış std: {esit.std():.1f}")

fig, eksen = plt.subplots(2, 3, figsize=(17, 9))
eksen[0, 0].imshow(resim, cmap="gray", vmin=0, vmax=255); eksen[0, 0].set_title("Giriş"); eksen[0, 0].axis("off")
eksen[1, 0].imshow(esit, cmap="gray", vmin=0, vmax=255); eksen[1, 0].set_title("Histogram eşitleme"); eksen[1, 0].axis("off")
for satir, (h, c, ad) in enumerate([(hist, cdf, "Giriş"), (hist_yeni, cdf_yeni, "Çıkış")]):
    eksen[satir, 1].bar(range(256), h, width=1, color="gray")
    eksen[satir, 1].set_xlim(0, 255); eksen[satir, 1].set_title(f"{ad} histogramı")
    eksen[satir, 2].plot(c / c[-1]); eksen[satir, 2].set_xlim(0, 255)
    eksen[satir, 2].set_title(f"{ad} CDF (normalize)"); eksen[satir, 2].grid(alpha=0.3)
eksen[0, 2].plot(lut / 255, "r--", label="LUT / 255"); eksen[0, 2].legend()
plt.tight_layout()
plt.savefig("outputs/madde2_karsilastirma.png", dpi=90)
