# MADDE 4: SGBM algoritmasının kendi gerçeklemesi ve yumuşak geçiş (smoothness) parametrelerinin etkisi
import time
import numpy as np
import matplotlib.pyplot as plt
from stereo import (MAKS_FARK, YONLER_8, veri_oku, sag_referansli, dogruluk, sgbm, blok_eslestirme, sad)

sol, sag, gt, gecerli = veri_oku()

t0 = time.perf_counter()
fark = sgbm(sol, sag, P1=8, P2=32)                       # sol görüntüye hizalı
sure = time.perf_counter() - t0
ana = dogruluk(sag_referansli(lambda l, r: sgbm(l, r, 8, 32), sol, sag), gt, gecerli)
bm = dogruluk(sag_referansli(lambda l, r: blok_eslestirme(l, r, sad, 5), sol, sag), gt, gecerli)

# P1 / P2 taraması
deneyler = [(0, 0), (2, 8), (8, 32), (8, 96), (8, 256), (32, 512)]
satirlar = [f"Kendi SGBM (P1=8, P2=32, 8 yön, 5x5 SAD): hatalı %{ana['hatali_%']:.2f}, ort. hata {ana['ort_hata']:.2f}, "
            f"süre {sure:.2f} s",
            f"Aynı maliyetle yalnız blok eşleştirme (5x5 SAD): hatalı %{bm['hatali_%']:.2f}, ort. hata {bm['ort_hata']:.2f}",
            "", f"{'P1':>4}{'P2':>6}{'hatalı %':>10}{'ort. hata':>11}"]
p_haritalar = []
for P1, P2 in deneyler:
    o = dogruluk(sag_referansli(lambda l, r: sgbm(l, r, P1, P2), sol, sag), gt, gecerli)
    satirlar.append(f"{P1:>4}{P2:>6}{o['hatali_%']:10.2f}{o['ort_hata']:11.2f}")
    p_haritalar.append((P1, P2, sgbm(sol, sag, P1, P2), o["hatali_%"]))

# Yön sayısının etkisi
satirlar += ["", "Yön sayısı (P1=8, P2=32):"]
for ad, yonler in [("1 yön (soldan sağa)", YONLER_8[:1]), ("4 yön (yatay+dikey)", YONLER_8[:4]), ("8 yön", YONLER_8)]:
    o = dogruluk(sag_referansli(lambda l, r: sgbm(l, r, 8, 32, yonler=yonler), sol, sag), gt, gecerli)
    satirlar.append(f"  {ad:<22} hatalı %{o['hatali_%']:.2f}")
print("\n".join(satirlar))
with open("outputs/madde4_olcumler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 4, figsize=(21, 8.6))
eksen[0, 0].imshow(fark, cmap="jet", vmin=0, vmax=MAKS_FARK); eksen[0, 0].set_title(f"Kendi SGBM (P1=8, P2=32), %{ana['hatali_%']:.1f} hatalı")
eksen[0, 1].imshow(np.where(gecerli, gt, np.nan), cmap="jet", vmin=0, vmax=MAKS_FARK); eksen[0, 1].set_title("Gerçek fark (3. görüntü)")
for e, (P1, P2, h, hata) in zip(list(eksen[0, 2:]) + list(eksen[1]), p_haritalar):
    e.imshow(h, cmap="jet", vmin=0, vmax=MAKS_FARK); e.set_title(f"P1={P1}, P2={P2}: %{hata:.1f} hatalı")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde4_sgbm.png", dpi=80)
