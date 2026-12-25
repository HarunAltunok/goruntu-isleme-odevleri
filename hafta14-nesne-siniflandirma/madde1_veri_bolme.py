# MADDE 1: 5 sınıf, sınıf başına en fazla 100 resim, sınıf oranları korunarak %70 eğitim / %30 test
import glob
import json
import os
import numpy as np
from ortak import CIKTI, SINIFLAR, TOHUM, VERI

rng = np.random.default_rng(TOHUM)                # sabit tohum: her çalıştırmada aynı bölme
bolme = {"tohum": TOHUM, "egitim": [], "test": []}
satirlar = [f"{'sınıf':<12}{'toplam':>8}{'alınan':>8}{'eğitim':>8}{'test':>6}"]
for no, sinif in enumerate(SINIFLAR):
    yollar = sorted(glob.glob(os.path.join(VERI, sinif, "*.jpg")))
    if not yollar:
        raise SystemExit(f"{sinif} bulunamadı: veri kümesini README'deki gibi {VERI} altına açın")
    secilen = rng.permutation(len(yollar))[:100]
    n_egitim = round(0.7 * len(secilen))
    for i, k in enumerate(secilen):
        bolme["egitim" if i < n_egitim else "test"].append([f"{sinif}/{os.path.basename(yollar[k])}", no])
    satirlar.append(f"{sinif:<12}{len(yollar):>8}{len(secilen):>8}{n_egitim:>8}{len(secilen) - n_egitim:>6}")

egitim, test = ({p for p, _ in bolme[b]} for b in ("egitim", "test"))
assert not egitim & test, "aynı resim iki kümede birden olamaz"
satirlar.append(f"{'toplam':<12}{'':>8}{len(egitim) + len(test):>8}{len(egitim):>8}{len(test):>6}")
print("\n".join(satirlar))
with open(os.path.join(CIKTI, "bolme.json"), "w") as f:
    json.dump(bolme, f, indent=0)
with open(os.path.join(CIKTI, "madde1_bolme.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
