# MADDE 6: Pikselleri 0.75 ile çarpıp 20 ekleme ve sadece 0.75 ile çarpma ile karşılaştırma
import cv2
import numpy as np
import matplotlib.pyplot as plt

RESIM_YOLU = "resimler/gri.png"

gri = cv2.imread(RESIM_YOLU, cv2.IMREAD_GRAYSCALE)
gri = cv2.resize(gri, (1024, 768))
g = gri.astype(np.float32)

# Hesap float'ta yapılır, sonra yuvarlanıp 0..255'e kırpılır
sadece_carp = np.clip(np.round(0.75 * g), 0, 255).astype(np.uint8)
carp_ekle = np.clip(np.round(0.75 * g + 20), 0, 255).astype(np.uint8)


def ozet(ad, resim):
    return (f"{ad:<22} min={resim.min():3d} max={resim.max():3d} "
            f"ortalama={resim.mean():6.2f} std={resim.std():6.2f} "
            f"kullanılan seviye={len(np.unique(resim))}")


satirlar = [ozet("Orijinal", gri), ozet("0.75 * x", sadece_carp), ozet("0.75 * x + 20", carp_ekle)]
fark = carp_ekle.astype(np.int16) - sadece_carp.astype(np.int16)
satirlar.append(f"İki sonuç arasındaki fark: min={fark.min()} max={fark.max()} "
                f"(her pikselde tam 20, kırpma olmadığı için)")
print("\n".join(satirlar))
with open("outputs/madde6_istatistik.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

cv2.imwrite("outputs/madde6_carp075.png", sadece_carp)
cv2.imwrite("outputs/madde6_carp075_arti20.png", carp_ekle)

fig, eksen = plt.subplots(2, 3, figsize=(16, 8))
for i, (ad, resim) in enumerate([("Orijinal", gri), ("0.75 * x", sadece_carp), ("0.75 * x + 20", carp_ekle)]):
    eksen[0, i].imshow(resim, cmap="gray", vmin=0, vmax=255)
    eksen[0, i].set_title(f"{ad}  (ortalama {resim.mean():.1f})"); eksen[0, i].axis("off")
    eksen[1, i].bar(range(256), np.bincount(resim.ravel(), minlength=256), width=1, color="gray")
    eksen[1, i].set_xlim(0, 255); eksen[1, i].set_title(f"{ad} histogramı")
plt.tight_layout()
plt.savefig("outputs/madde6_karsilastirma.png", dpi=100)

# Dönüşüm eğrileri: giriş seviyesi -> çıkış seviyesi
plt.figure(figsize=(5, 5))
x = np.arange(256)
plt.plot(x, x, "k--", label="y = x")
plt.plot(x, 0.75 * x, label="y = 0.75x")
plt.plot(x, 0.75 * x + 20, label="y = 0.75x + 20")
plt.xlabel("giriş"); plt.ylabel("çıkış"); plt.legend(); plt.grid(alpha=0.3)
plt.title("Dönüşüm fonksiyonları")
plt.tight_layout()
plt.savefig("outputs/madde6_donusum_egrileri.png", dpi=100)
