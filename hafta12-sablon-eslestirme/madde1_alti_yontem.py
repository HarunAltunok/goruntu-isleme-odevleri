# MADDE 1: fikstur_A üzerinde sablon_parca'yı 6 farklı matchTemplate yöntemiyle arama,
# cv2.minMaxLoc ile en iyi konumu işaretleme, skor haritalarını yan yana gösterme.
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sablon import YONTEMLER, oku, cevap_oku

resim = oku("resimler/fikstur_A.png")
sablon = oku("resimler/sablon_parca.png")
cevap = cevap_oku("resimler/fikstur_A_dogru_cevap.json")
h, w = sablon.shape


def dogru_mu(x, y):
    """Bulunan kutunun merkezi 'doğru' durumundaki bir cebin içinde mi?"""
    mx, my = x + w / 2, y + h / 2
    for c in cevap["cepler"]:
        if c["x"] <= mx <= c["x"] + c["w"] and c["y"] <= my <= c["y"] + c["h"]:
            return c["durum"] == "dogru", f"cep ({c['satir']},{c['sutun']}) {c['detay']}"
    return False, "cep dışı"


satirlar = [f"{'Yöntem':<20}{'en iyi konum':>14}{'skor':>16}  sonuç"]
fig, eksen = plt.subplots(2, 6, figsize=(30, 8.5))
for j, (ad, kod) in enumerate(YONTEMLER):
    skor = cv2.matchTemplate(resim, sablon, kod)
    en_kucuk, en_buyuk, k_konum, b_konum = cv2.minMaxLoc(skor)
    # SQDIFF yöntemlerinde en iyi eşleşme EN KÜÇÜK değer, diğerlerinde EN BÜYÜK değer
    konum, deger = (k_konum, en_kucuk) if kod in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED) else (b_konum, en_buyuk)
    dogru, yer = dogru_mu(*konum)
    satirlar.append(f"{ad:<20}{str(konum):>14}{deger:16.4g}  {'DOĞRU' if dogru else 'YANLIŞ'} ({yer})")

    eksen[0, j].imshow(skor, cmap="jet"); eksen[0, j].set_title(f"{ad}\n({'min' if 'SQDIFF' in ad else 'max'} = en iyi)")
    eksen[0, j].plot(*konum, "w+", ms=18, mew=3)
    renkli = cv2.cvtColor(resim, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(renkli, konum, (konum[0] + w, konum[1] + h), (0, 255, 0) if dogru else (255, 0, 0), 5)
    eksen[1, j].imshow(renkli); eksen[1, j].set_title(f"{'DOĞRU' if dogru else 'YANLIŞ'}: {yer}")
for e in eksen.ravel():
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/madde1_alti_yontem.png", dpi=55)
print("\n".join(satirlar))
with open("outputs/madde1_sonuclar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
