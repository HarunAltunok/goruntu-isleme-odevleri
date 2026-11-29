# Canny tartışma belgesi için deneyler: her adımın etkisini gösteren görseller ve sayılar.
# Yorum içermez; yalnızca gözlem malzemesi üretir.
#   1) Gauss sigma'sının etkisi
#   2) Histerezis eşiklerinin etkisi
#   3) Bir adım atlanırsa ne olur (Gauss yok / NMS yok / histerezis yerine tek eşik)
import cv2
import numpy as np
import matplotlib.pyplot as plt
from odev_canny import gurultu_bastir, sobel_gradyan, non_maximum_suppression, histerezis_esikleme, canny
from kenar import dogruluk

foto = cv2.imread("resimler/gercek.png", cv2.IMREAD_GRAYSCALE)
sentetik = cv2.imread("resimler/sentetik.png", cv2.IMREAD_GRAYSCALE)
gercek_kenar = cv2.imread("resimler/sentetik_kenar.png", cv2.IMREAD_GRAYSCALE) > 0
KESIT = (slice(60, 330), slice(300, 640))        # yüz bölgesi (yakın plan)
satirlar = []


def ozet(ad, kenar_foto, kenar_sentetik):
    p, r, f1 = dogruluk(kenar_sentetik, gercek_kenar)
    satirlar.append(f"{ad:<38} kenar pikseli (foto): {int(kenar_foto.sum()):>6}   "
                    f"sentetik: kesinlik {p:.3f}  duyarlılık {r:.3f}  F1 {f1:.3f}")


# ---------------------------------------------------------------- Deney 1: sigma
satirlar.append("DENEY 1 - Gauss sigma (eşikler 40/100)")
fig, eksen = plt.subplots(2, 4, figsize=(20, 9))
for j, s in enumerate([0.5, 1.0, 1.4, 3.0]):
    kf, ks = canny(foto, 40, 100, sigma=s), canny(sentetik, 40, 100, sigma=s)
    ozet(f"sigma={s}", kf, ks)
    eksen[0, j].imshow(kf, cmap="gray"); eksen[0, j].set_title(f"sigma = {s}")
    eksen[1, j].imshow(kf[KESIT], cmap="gray", interpolation="nearest"); eksen[1, j].set_title("yakın plan")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout(); plt.savefig("outputs/deney1_sigma.png", dpi=70)

# ---------------------------------------------------------------- Deney 2: eşikler
satirlar.append("\nDENEY 2 - Histerezis eşikleri (sigma 1.4)")
fig, eksen = plt.subplots(2, 4, figsize=(20, 9))
for j, (d, y) in enumerate([(10, 30), (20, 50), (40, 100), (80, 200)]):
    kf, ks = canny(foto, d, y), canny(sentetik, d, y)
    ozet(f"düşük={d}, yüksek={y}", kf, ks)
    eksen[0, j].imshow(kf, cmap="gray"); eksen[0, j].set_title(f"düşük {d} / yüksek {y}")
    eksen[1, j].imshow(kf[KESIT], cmap="gray", interpolation="nearest"); eksen[1, j].set_title("yakın plan")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout(); plt.savefig("outputs/deney2_esikler.png", dpi=70)

# ---------------------------------------------------------------- Deney 3: adım atlama
satirlar.append("\nDENEY 3 - Bir adım atlanırsa (sigma 1.4, eşikler 40/100)")


def varyantlar(resim):
    yumusak = gurultu_bastir(resim, 1.4)
    b, yon = sobel_gradyan(yumusak)
    nms = non_maximum_suppression(b, yon)
    b_ham, yon_ham = sobel_gradyan(resim.astype(np.float64))
    return {
        "Tam Canny": histerezis_esikleme(nms, 40, 100)[0],
        "Gauss YOK": histerezis_esikleme(non_maximum_suppression(b_ham, yon_ham), 40, 100)[0],
        "NMS YOK": histerezis_esikleme(b, 40, 100)[0],
        "Histerezis YOK (tek eşik 100)": nms >= 100,
        "Histerezis YOK (tek eşik 40)": nms >= 40,
    }


vf, vs = varyantlar(foto), varyantlar(sentetik)
fig, eksen = plt.subplots(2, 5, figsize=(25, 9))
for j, ad in enumerate(vf):
    ozet(ad, vf[ad], vs[ad])
    eksen[0, j].imshow(vf[ad][KESIT], cmap="gray", interpolation="nearest"); eksen[0, j].set_title(f"{ad} (foto)")
    eksen[1, j].imshow(vs[ad], cmap="gray"); eksen[1, j].set_title(f"{ad} (sentetik)")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout(); plt.savefig("outputs/deney3_adim_atlama.png", dpi=70)

print("\n".join(satirlar))
with open("outputs/deney_sayilar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
