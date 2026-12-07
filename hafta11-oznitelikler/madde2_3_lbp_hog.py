# MADDE 2: LBP (Local Binary Patterns) öznitelikleri ve görselleştirmesi
# MADDE 3: HOG (Histogram of Oriented Gradients) öznitelikleri ve görselleştirmesi
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern, hog

resim = cv2.imread("resimler/gri.png", cv2.IMREAD_GRAYSCALE)


# ------------------------------------------------------------------ LBP (kendi gerçeklemem)
def lbp(resim):
    """3x3 LBP: her pikselin 8 komşusu merkezle karşılaştırılır; komşu >= merkez ise 1.
    Bitler sol üstten saat yönünde dizilip 8 bitlik bir sayı (0..255) oluşturur."""
    g = np.pad(resim.astype(np.int16), 1, mode="edge")
    merkez = g[1:-1, 1:-1]
    h, w = resim.shape
    # saat yönünde komşular (dy, dx), en anlamlı bit sol üst
    komsular = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    kod = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(komsular):
        komsu = g[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        kod |= ((komsu >= merkez).astype(np.uint8) << (7 - bit))
    return kod


benim = lbp(resim)


def lbp_dongu(resim):
    """Tanımın piksel piksel uygulanışı (doğrulama için)."""
    g = np.pad(resim.astype(np.int16), 1, mode="edge")
    komsular = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    kod = np.zeros(resim.shape, dtype=np.uint8)
    for y in range(resim.shape[0]):
        for x in range(resim.shape[1]):
            m = g[y + 1, x + 1]
            kod[y, x] = sum(int(g[y + 1 + dy, x + 1 + dx] >= m) << (7 - b) for b, (dy, dx) in enumerate(komsular))
    return kod


parca = resim[200:260, 300:380]
print(f"Vektörel LBP, piksel piksel döngüyle aynı: {np.array_equal(lbp(parca), lbp_dongu(parca))}")
# Not: scikit-image'in 'default' LBP'si komşuları R=1 yarıçaplı bir çember üzerinden örnekler;
# çapraz komşular (0.707, 0.707) konumunda interpolasyonla hesaplandığı için 3x3 kare LBP'den farklıdır.

uniform = local_binary_pattern(resim, P=8, R=1, method="uniform")   # dönmeye dayanıklı, 10 desen
hist_lbp = np.bincount(benim.ravel(), minlength=256)
hist_uni = np.bincount(uniform.astype(int).ravel(), minlength=10)
cv2.imwrite("outputs/madde2_lbp.png", benim)

fig, eksen = plt.subplots(2, 3, figsize=(18, 10))
eksen[0, 0].imshow(resim, cmap="gray"); eksen[0, 0].set_title("Giriş")
eksen[0, 1].imshow(benim, cmap="gray"); eksen[0, 1].set_title("LBP kodu (8 komşu, 0-255)")
eksen[0, 2].imshow(uniform, cmap="nipy_spectral"); eksen[0, 2].set_title("Uniform LBP (P=8, R=1, 10 desen)")
for e in eksen[0]:
    e.axis("off")
eksen[1, 0].bar(range(256), hist_lbp, width=1); eksen[1, 0].set_title("LBP histogramı (256 sele) = öznitelik vektörü")
eksen[1, 1].bar(range(10), hist_uni); eksen[1, 1].set_title("Uniform LBP histogramı (10 sele)")
kesit = (slice(120, 260), slice(330, 480))
eksen[1, 2].imshow(benim[kesit], cmap="gray", interpolation="nearest"); eksen[1, 2].set_title("LBP yakın plan"); eksen[1, 2].axis("off")
plt.tight_layout()
plt.savefig("outputs/madde2_lbp_karsilastirma.png", dpi=70)

# ------------------------------------------------------------------ HOG
vektor, hog_resmi = hog(resim, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                        block_norm="L2-Hys", visualize=True, feature_vector=True)
hucre_y, hucre_x = resim.shape[0] // 16, resim.shape[1] // 16
blok = (hucre_y - 1) * (hucre_x - 1)
print(f"HOG: {hucre_x}x{hucre_y} hücre, {blok} blok x 2x2 hücre x 9 yön = {vektor.size} boyutlu vektör")

with open("outputs/madde2_3_bilgi.txt", "w") as f:
    f.write(f"LBP: 256 selelik histogram; uniform LBP: 10 selelik histogram\n"
            f"HOG: {hucre_x}x{hucre_y} hücre (16x16 piksel), {blok} blok (2x2 hücre), 9 yön -> {vektor.size} boyut\n")

hog_goster = np.clip(hog_resmi / hog_resmi.max() * 4, 0, 1)        # çizgiler görünsün diye parlatıldı
cv2.imwrite("outputs/madde3_hog.png", (hog_goster * 255).astype(np.uint8))
fig, eksen = plt.subplots(1, 3, figsize=(20, 5.5))
eksen[0].imshow(resim, cmap="gray"); eksen[0].set_title("Giriş")
eksen[1].imshow(hog_goster, cmap="gray"); eksen[1].set_title(f"HOG (16x16 hücre, 9 yön) — {vektor.size} boyut")
eksen[2].imshow(hog_goster[kesit], cmap="gray"); eksen[2].set_title("HOG yakın plan (yüz)")
for e in eksen:
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde3_hog_karsilastirma.png", dpi=70)
