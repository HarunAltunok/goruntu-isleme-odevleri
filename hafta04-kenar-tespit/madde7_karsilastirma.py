# MADDE 6 (sayısal kısım): LoG'u Gauss'lu ve Gauss'suz diğer kenar filtreleriyle kıyaslama
# MADDE 7: OpenCV Canny ve diğer algoritmaların çalışma zamanı ve doğruluk karşılaştırması
#
# Doğruluk: kenarları kesin bilinen gürültülü sentetik görüntüde (resimler/sentetik.png),
# gerçek kenar haritasına (resimler/sentetik_kenar.png) göre 2 piksel toleranslı F1.
# Her yöntem kendi en iyi eşiğiyle değerlendirilir (adil kıyas için eşik taraması).
# Çalışma zamanı: 1024x768 gerçek fotoğrafta, 30 tekrarın medyanı.
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from kenar import (PREWITT_X, PREWITT_Y, SOBEL_X, SOBEL_Y, LAPLACIAN, log_cekirdegi,
                   gauss_yumusat, filtrele, gradyan, sifir_gecisi, en_iyi_esik)

sentetik = cv2.imread("resimler/sentetik.png", cv2.IMREAD_GRAYSCALE)
gercek_kenar = cv2.imread("resimler/sentetik_kenar.png", cv2.IMREAD_GRAYSCALE) > 0
foto = cv2.imread("resimler/gercek.png", cv2.IMREAD_GRAYSCALE)
LOG7 = log_cekirdegi(7, 1.0)


def yuzdelik_esikler(deger, n=40):
    return np.percentile(np.abs(deger), np.linspace(70, 99.5, n))


# ---- Her yöntem: (ön işlem) -> cevap -> eşik ile ikili kenar haritası ----
def gradyan_yontemi(kx, ky):
    def cevap(r):
        return gradyan(r, kx, ky)[2]

    def kenar(c, e):
        return c > e
    return cevap, kenar


def ikinci_turev_yontemi(cekirdek):
    def cevap(r):
        return filtrele(r, cekirdek)

    def kenar(c, e):
        return sifir_gecisi(c, e)
    return cevap, kenar


yontemler = {
    "Prewitt": gradyan_yontemi(PREWITT_X, PREWITT_Y),
    "Sobel": gradyan_yontemi(SOBEL_X, SOBEL_Y),
    "Laplacian 3x3": ikinci_turev_yontemi(LAPLACIAN),
    "LoG 7x7": ikinci_turev_yontemi(LOG7),
}

sonuclar = []          # (yöntem, gauss, f1, kesinlik, duyarlılık, eşik)
haritalar = {}
for gauss in (False, True):
    girdi = gauss_yumusat(sentetik, 5, 1.0) if gauss else sentetik
    for ad, (cevap_f, kenar_f) in yontemler.items():
        c = cevap_f(girdi)
        if ad in ("Prewitt", "Sobel"):          # eşik: gradyan büyüklüğü
            esikler = yuzdelik_esikler(c)
        else:                                   # eşik: sıfır geçişindeki komşu farkı
            esikler = np.linspace(0, np.percentile(np.abs(np.diff(c, axis=1)), 99.99), 60)
        s = en_iyi_esik(lambda e: kenar_f(c, e), esikler, gercek_kenar)
        sonuclar.append((ad, gauss, s["f1"], s["kesinlik"], s["duyarlilik"], s["esik"]))
        haritalar[(ad, gauss)] = kenar_f(c, s["esik"])
    # Canny: yüksek eşik taranır, düşük eşik = 0.4 * yüksek
    s = en_iyi_esik(lambda e: cv2.Canny(girdi, 0.4 * e, e, L2gradient=True) > 0,
                    np.linspace(20, 400, 39), gercek_kenar)
    sonuclar.append(("Canny (OpenCV)", gauss, s["f1"], s["kesinlik"], s["duyarlilik"], s["esik"]))
    haritalar[("Canny (OpenCV)", gauss)] = cv2.Canny(girdi, 0.4 * s["esik"], s["esik"], L2gradient=True) > 0


# ---- Çalışma zamanı (Gauss dahil, tam işlem hattı) ----
def zamanla(f, tekrar=30):
    f()
    t = []
    for _ in range(tekrar):
        b = time.perf_counter(); f(); t.append(time.perf_counter() - b)
    return np.median(t) * 1000


boru_hatlari = {
    "Prewitt": lambda: gradyan(gauss_yumusat(foto), PREWITT_X, PREWITT_Y)[2] > 100,
    "Sobel": lambda: gradyan(gauss_yumusat(foto), SOBEL_X, SOBEL_Y)[2] > 100,
    "Laplacian 3x3": lambda: sifir_gecisi(filtrele(gauss_yumusat(foto), LAPLACIAN), 10),
    "LoG 7x7": lambda: sifir_gecisi(filtrele(foto, LOG7), 1),
    "Canny (OpenCV)": lambda: cv2.Canny(gauss_yumusat(foto), 40, 100, L2gradient=True),
}
sureler = {ad: zamanla(f) for ad, f in boru_hatlari.items()}

satirlar = ["DOĞRULUK (gürültülü sentetik görüntü, σ_gürültü=15, 2 px tolerans, en iyi eşik)",
            f"{'Yöntem':<16}{'Gauss':>7}{'F1':>8}{'Kesinlik':>10}{'Duyarlılık':>12}{'Eşik':>10}"]
for ad, g, f1, p, r, e in sonuclar:
    satirlar.append(f"{ad:<16}{'var' if g else 'yok':>7}{f1:8.3f}{p:10.3f}{r:12.3f}{e:10.1f}")
satirlar += ["", "ÇALIŞMA ZAMANI (1024x768, Gauss + filtre + eşik, 30 tekrar medyanı)"]
for ad, t in sureler.items():
    satirlar.append(f"{ad:<16}{t:8.2f} ms")
print("\n".join(satirlar))
with open("outputs/madde6_7_olcumler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

# ---- Grafikler ----
adlar = list(yontemler) + ["Canny (OpenCV)"]
f1_yok = [next(s[2] for s in sonuclar if s[0] == a and not s[1]) for a in adlar]
f1_var = [next(s[2] for s in sonuclar if s[0] == a and s[1]) for a in adlar]
fig, eksen = plt.subplots(1, 2, figsize=(15, 4.8))
x = np.arange(len(adlar))
eksen[0].bar(x - 0.2, f1_yok, 0.4, label="Gauss yok")
eksen[0].bar(x + 0.2, f1_var, 0.4, label="Gauss 5x5 var")
eksen[0].set_xticks(x, adlar, rotation=15); eksen[0].set_ylim(0, 1); eksen[0].set_ylabel("F1")
eksen[0].set_title("Doğruluk (gürültülü sentetik görüntü)"); eksen[0].legend()
eksen[1].bar(adlar, [sureler[a] for a in adlar], color="tab:green")
eksen[1].set_ylabel("ms"); eksen[1].set_title("Çalışma zamanı (1024x768)")
eksen[1].tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.savefig("outputs/madde7_dogruluk_sure.png", dpi=90)

fig, eksen = plt.subplots(2, 6, figsize=(24, 7.2))
eksen[0, 0].imshow(sentetik, cmap="gray"); eksen[0, 0].set_title("Gürültülü sentetik")
eksen[1, 0].imshow(gercek_kenar, cmap="gray"); eksen[1, 0].set_title("Gerçek kenar")
for satir, g in enumerate((False, True)):
    for j, a in enumerate(adlar):
        f1 = f1_var[j] if g else f1_yok[j]
        eksen[satir, j + 1].imshow(haritalar[(a, g)], cmap="gray")
        eksen[satir, j + 1].set_title(f"{a}, Gauss {'var' if g else 'yok'}\nF1={f1:.3f}")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde6_7_kenar_haritalari.png", dpi=70)

# Gerçek fotoğrafta OpenCV Canny
canny_foto = cv2.Canny(gauss_yumusat(foto), 40, 100, L2gradient=True)
cv2.imwrite("outputs/madde7_canny_opencv.png", canny_foto)
