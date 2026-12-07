# MADDE 1: Her pikselin n x n komşuluğu için 8 selelik (bin) parlaklık histogramı çıkarıp
# pikseli histogramın en yüksek değerli selesinin numarası (0..7) ile değiştirme.
# Çıktının parlaklığı 32 ile çarpılarak kaydedilir (0..7 -> 0..224).
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

SELE = 8                      # 256 / 8 = her sele 32 parlaklık seviyesi

resim = cv2.imread("resimler/gri.png", cv2.IMREAD_GRAYSCALE)


def histogram_modu(resim, n):
    """Hızlı sürüm: her sele için 'bu pikselin selesi b mi' maskesinin n x n pencere toplamı
    o selenin komşuluktaki sayısını verir. 8 sayım haritasında en büyüğü seçilir.
    Eşitlikte küçük numaralı sele seçilir (argmax ilkini döndürür)."""
    sele = resim // (256 // SELE)                                      # 0..7
    sayimlar = np.stack([cv2.boxFilter((sele == b).astype(np.float32), -1, (n, n),
                                       normalize=False, borderType=cv2.BORDER_REFLECT_101)
                         for b in range(SELE)])
    return np.argmax(sayimlar, axis=0).astype(np.uint8)


def histogram_modu_dongu(resim, n):
    """Doğrudan tanım: her piksel için komşuluk histogramını tek tek sayar (doğrulama için)."""
    sele = resim // (256 // SELE)
    r = n // 2
    dolgu = np.pad(sele, r, mode="reflect")
    cikti = np.zeros_like(sele)
    for y in range(sele.shape[0]):
        for x in range(sele.shape[1]):
            hist = np.bincount(dolgu[y:y + n, x:x + n].ravel(), minlength=SELE)
            cikti[y, x] = np.argmax(hist)
    return cikti


# Doğrulama: hızlı sürüm, tanımı birebir uygulayan döngüyle aynı mı? (küçük parçada)
parca = resim[200:280, 300:400]
for n in (3, 7):
    assert np.array_equal(histogram_modu(parca, n), histogram_modu_dongu(parca, n))
print("Hızlı sürüm döngü sürümüyle birebir aynı (n=3, n=7).")

boyutlar = [3, 7, 15, 31]
sonuclar = {}
satirlar = [f"Görüntü {resim.shape[1]}x{resim.shape[0]}"]
for n in boyutlar:
    t0 = time.perf_counter()
    sonuclar[n] = histogram_modu(resim, n)
    sure = (time.perf_counter() - t0) * 1000
    cv2.imwrite(f"outputs/madde1_mod_n{n}.png", sonuclar[n] * 32)       # ödevin istediği x32
    farkli = len(np.unique(sonuclar[n]))
    satirlar.append(f"n={n:>2}: {sure:6.1f} ms, kullanılan sele sayısı {farkli}")
print("\n".join(satirlar))
with open("outputs/madde1_sureler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 3, figsize=(18, 10))
eksen[0, 0].imshow(resim, cmap="gray", vmin=0, vmax=255); eksen[0, 0].set_title("Giriş")
eksen[0, 1].imshow((resim // 32) * 32, cmap="gray", vmin=0, vmax=255)
eksen[0, 1].set_title("Sadece 8 seleye nicemleme (komşuluksuz)")
for e, n in zip([eksen[0, 2], eksen[1, 0], eksen[1, 1], eksen[1, 2]], boyutlar):
    e.imshow(sonuclar[n] * 32, cmap="gray", vmin=0, vmax=255); e.set_title(f"{n}x{n} komşuluk histogram modu x32")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde1_karsilastirma.png", dpi=70)
