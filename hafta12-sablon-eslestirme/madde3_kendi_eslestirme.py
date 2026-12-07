# MADDE 3: Kendi my_ssd ve my_ncc fonksiyonlarım; OpenCV TM_SQDIFF ve TM_CCOEFF_NORMED ile
# piksel farkı ve süre karşılaştırması; fikstur_B'deki eğimli ışıkta dayanıklılık.
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sablon import oku, cevap_oku, my_ssd, my_ncc, my_ssd_dogrudan

sablon = oku("resimler/sablon_parca.png")
h, w = sablon.shape


def sure(f, tekrar=5):
    f()
    t = []
    for _ in range(tekrar):
        b = time.perf_counter(); s = f(); t.append(time.perf_counter() - b)
    return s, np.median(t) * 1000


satirlar = []
A = oku("resimler/fikstur_A.png")
# Doğrudan tanımla (kayan pencere) küçük bir parçada doğrulama
kucuk = A[:200, :300]
fark = np.abs(my_ssd(kucuk, sablon) - my_ssd_dogrudan(kucuk, sablon)).max()
satirlar.append(f"my_ssd (FFT + integral görüntü) ile doğrudan tanım arasındaki en büyük fark: {fark:.2e}")

ssd_benim, t_ssd_b = sure(lambda: my_ssd(A, sablon))
ssd_cv, t_ssd_cv = sure(lambda: cv2.matchTemplate(A, sablon, cv2.TM_SQDIFF))
ncc_benim, t_ncc_b = sure(lambda: my_ncc(A, sablon))
ncc_cv, t_ncc_cv = sure(lambda: cv2.matchTemplate(A, sablon, cv2.TM_CCOEFF_NORMED))
# Doğrudan (kayan pencere) hesap tüm görüntüde ~4 milyar çarpma ve dev bir ara dizi ister;
# süresi küçük parçada ölçülüp konum sayısıyla orantılanır.
_, t_kucuk = sure(lambda: my_ssd_dogrudan(kucuk, sablon), tekrar=1)
konum_kucuk = (kucuk.shape[0] - h + 1) * (kucuk.shape[1] - w + 1)
konum_tum = (A.shape[0] - h + 1) * (A.shape[1] - w + 1)
t_dogrudan = t_kucuk * konum_tum / konum_kucuk
ssd_bagil = np.abs(ssd_benim - ssd_cv).max() / ssd_cv.max()
satirlar += [
    "",
    f"{'':<22}{'en büyük fark':>16}{'bağıl fark':>13}{'kendi':>12}{'OpenCV':>11}{'oran':>8}",
    f"{'SSD / TM_SQDIFF':<22}{np.abs(ssd_benim - ssd_cv).max():16.2f}{ssd_bagil:13.1e}{t_ssd_b:10.1f}ms{t_ssd_cv:9.1f}ms{t_ssd_b / t_ssd_cv:7.1f}x",
    f"{'NCC / TM_CCOEFF_NORMED':<22}{np.abs(ncc_benim - ncc_cv).max():16.2e}{'':>13}{t_ncc_b:10.1f}ms{t_ncc_cv:9.1f}ms{t_ncc_b / t_ncc_cv:7.1f}x",
    f"En iyi konum aynı mı? SSD: {np.unravel_index(ssd_benim.argmin(), ssd_benim.shape) == np.unravel_index(ssd_cv.argmin(), ssd_cv.shape)}, "
    f"NCC: {np.unravel_index(ncc_benim.argmax(), ncc_benim.shape) == np.unravel_index(ncc_cv.argmax(), ncc_cv.shape)}",
    f"(Karşılaştırma: SSD'nin kayan pencereyle doğrudan hesabı tüm görüntüde tahminen {t_dogrudan:.0f} ms;"
    f" 200x300 parçada {t_kucuk:.0f} ms ölçüldü)",
]

# ------------------------------------------------------------------ fikstur_B, eğimli ışık
B = oku("resimler/fikstur_B.png")
cevap = cevap_oku("resimler/fikstur_B_dogru_cevap.json")
ssd_B, ncc_B = my_ssd(B, sablon), my_ncc(B, sablon)


def cep_en_iyisi(harita, c, kucuk_iyi):
    bolge = harita[max(c["y"] - 6, 0):c["y"] + c["h"] - h + 7, max(c["x"] - 6, 0):c["x"] + c["w"] - w + 7]
    return float(bolge.min() if kucuk_iyi else bolge.max())


satirlar += ["", "fikstur_B (eğimli ışık): her cepteki en iyi skor, cep sütunu soldan (karanlık) sağa (parlak)"]
for ad, harita, kucuk_iyi in [("SSD", ssd_B, True), ("NCC", ncc_B, False)]:
    dogru = [cep_en_iyisi(harita, c, kucuk_iyi) for c in cevap["cepler"] if c["durum"] == "dogru"]
    diger = [cep_en_iyisi(harita, c, kucuk_iyi) for c in cevap["cepler"] if c["durum"] != "dogru"]
    # Doğru parçaları tek bir eşikle diğerlerinden ayırmak mümkün mü?
    if kucuk_iyi:
        ayrilabilir = max(dogru) < min(diger)
        en_kotu_dogru, en_iyi_diger = max(dogru), min(diger)
    else:
        ayrilabilir = min(dogru) > max(diger)
        en_kotu_dogru, en_iyi_diger = min(dogru), max(diger)
    sutun_ort = [np.mean([cep_en_iyisi(harita, c, kucuk_iyi) for c in cevap["cepler"]
                          if c["durum"] == "dogru" and c["sutun"] == s]) for s in range(6)]
    satirlar.append(f"  {ad}: doğru parçaların sütun ortalaması (sol->sağ): " + ", ".join(f"{v:.3g}" for v in sutun_ort))
    satirlar.append(f"       en kötü doğru parça {en_kotu_dogru:.3g}, en iyi doğru olmayan cep {en_iyi_diger:.3g} -> "
                    f"tek eşikle ayrılabilir: {'EVET' if ayrilabilir else 'HAYIR'}")
    k = np.unravel_index(harita.argmin() if kucuk_iyi else harita.argmax(), harita.shape)
    satirlar.append(f"       en iyi konum (x={k[1]}, y={k[0]})")
print("\n".join(satirlar))
with open("outputs/madde3_sonuclar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(1, 3, figsize=(27, 6.5))
eksen[0].imshow(B, cmap="gray"); eksen[0].set_title("fikstur_B (soldan sağa eğimli ışık)")
im = eksen[1].imshow(ssd_B, cmap="jet"); eksen[1].set_title("my_ssd (küçük = iyi): sağdaki parlak parçalar kaybolur")
fig.colorbar(im, ax=eksen[1], fraction=0.03)
im = eksen[2].imshow(ncc_B, cmap="jet", vmin=-0.5, vmax=1); eksen[2].set_title("my_ncc (büyük = iyi): her sütunda aynı tepe")
fig.colorbar(im, ax=eksen[2], fraction=0.03)
for e in eksen:
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde3_egimli_isik.png", dpi=55)
