# MADDE 1: Renkli görüntünün her kanalı için kendi calcHist fonksiyonumla histogram
# MADDE 2: RGB -> gri dönüşümü, OpenCV ve kendi fonksiyonum; mutlak farkların toplamı (SAD)
import cv2
import numpy as np
import matplotlib.pyplot as plt
from renk import calc_hist, bgr2gray, bgr2gray_float

resim = cv2.imread("resimler/renkli.png")          # B, G, R

# ---------------- Madde 1
kanallar = ["Mavi (B)", "Yeşil (G)", "Kırmızı (R)"]
renkler = ["tab:blue", "tab:green", "tab:red"]
histler = [calc_hist(resim, k) for k in range(3)]  # her kanal için ayrı ayrı çalıştırılır
for k in range(3):
    opencv = cv2.calcHist([resim], [k], None, [256], [0, 256]).ravel().astype(np.int64)
    print(f"{kanallar[k]:<12} toplam={histler[k].sum()}  cv2.calcHist ile aynı: {np.array_equal(histler[k], opencv)}")

fig, eksen = plt.subplots(1, 4, figsize=(21, 4.2))
eksen[0].imshow(resim[:, :, ::-1]); eksen[0].set_title("Giriş"); eksen[0].axis("off")
for k in range(3):
    eksen[k + 1].fill_between(range(256), histler[k], color=renkler[k], alpha=0.6)
    eksen[k + 1].set_xlim(0, 255); eksen[k + 1].set_title(f"{kanallar[k]} histogramı (kendi calcHist)")
plt.tight_layout()
plt.savefig("outputs/madde1_kanal_histogramlari.png", dpi=85)

# ---------------- Madde 2
gri_opencv = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)
gri_benim = bgr2gray(resim)                       # sabit noktalı, OpenCV ile aynı katsayılar
gri_float = bgr2gray_float(resim)                 # aynı formül, ondalıklı hesap
gri_ortalama = np.rint(resim.mean(axis=2)).astype(np.uint8)   # YANLIŞ yöntem (kıyas için)


def sad(a, b):
    return int(np.abs(a.astype(np.int64) - b).sum())


satirlar = [
    f"Kendi bgr2gray (sabit noktalı)  SAD = {sad(gri_benim, gri_opencv)}",
    f"Kendi bgr2gray_float            SAD = {sad(gri_float, gri_opencv)}   "
    f"(farklı piksel: {(gri_float != gri_opencv).sum()}, en büyük fark: {np.abs(gri_float.astype(int) - gri_opencv).max()})",
    f"Kanal ortalaması (R+G+B)/3       SAD = {sad(gri_ortalama, gri_opencv)}   "
    f"(piksel başına {sad(gri_ortalama, gri_opencv) / gri_opencv.size:.2f})",
]
print("\n".join(satirlar))
with open("outputs/madde2_hata.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
cv2.imwrite("outputs/madde2_gri_kendi.png", gri_benim)

fig, eksen = plt.subplots(1, 4, figsize=(21, 4.4))
for e, (g, ad) in zip(eksen, [(gri_opencv, "cv2.cvtColor BGR2GRAY"), (gri_benim, f"Kendi (SAD={sad(gri_benim, gri_opencv)})"),
                               (gri_ortalama, f"(R+G+B)/3 (SAD={sad(gri_ortalama, gri_opencv)})"),
                               (np.abs(gri_ortalama.astype(int) - gri_opencv), "|ortalama - OpenCV|")]):
    e.imshow(g, cmap="gray" if "|" not in ad else "magma"); e.set_title(ad); e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde2_gri_karsilastirma.png", dpi=85)
