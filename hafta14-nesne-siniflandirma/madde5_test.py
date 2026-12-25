# MADDE 5: Modeller dosyadan yüklenir; test kümesinde doğruluk ve karışıklık matrisi, en iyi
# modelin öznitelik gruplarıyla yeniden eğitilmesi ve yanlış sınıflandırılan resimler
import json
import os
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ortak import (CIKTI, MODELLER, SINIFLAR, TURLER, VERI, dogruluk, karisiklik, knn_egit, orman_egit,
                   oznitelikleri_yukle, svm_egit, tahmin_et)

rapor = []


def yaz(s=""):
    print(s)
    rapor.append(s)


_, _, Xt, yt = oznitelikleri_yukle()
YUKLE = {"knn": cv2.ml.KNearest_load, "svm_dogrusal": cv2.ml.SVM_load, "svm_rbf": cv2.ml.SVM_load,
         "rtrees": cv2.ml.RTrees_load}
tahminler = {ad: tahmin_et(yukle(os.path.join(MODELLER, f"{ad}.yml.gz")), Xt) for ad, yukle in YUKLE.items()}

# ---------------- doğruluk ve karışıklık matrisleri
fig, eksen = plt.subplots(1, 4, figsize=(24, 6))
for e, (ad, t) in zip(eksen, tahminler.items()):
    m = karisiklik(yt, t)
    yaz(f"{ad}: doğruluk %{100 * dogruluk(yt, t):.2f} ({(yt == t).sum()}/{len(yt)})")
    yaz("  gerçek \\ tahmin" + "".join(f"{s:>12}" for s in SINIFLAR))
    for s, satir in zip(SINIFLAR, m):
        yaz(f"  {s:<15}" + "".join(f"{d:>12}" for d in satir))
    e.imshow(m, cmap="Blues", vmin=0, vmax=30)
    for (i, j), d in np.ndenumerate(m):
        e.text(j, i, d, ha="center", va="center", color="white" if d > 15 else "black", fontsize=13)
    e.set_xticks(range(5), SINIFLAR, rotation=30); e.set_yticks(range(5), SINIFLAR)
    e.set_xlabel("Tahmin"); e.set_ylabel("Gerçek"); e.set_title(f"{ad}: %{100 * dogruluk(yt, t):.1f}")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "madde5_karisiklik.png"), dpi=60)

# ---------------- en iyi model, eğitim kümesindeki çapraz doğrulamaya göre seçilir
with open(os.path.join(CIKTI, "madde4_egitim.txt"), encoding="utf-8") as f:
    cv = {a: float(b) for a, b in re.findall(r"^(\w+) +eğitim.*?çapraz doğrulama %([\d.]+)", f.read(), re.M)}
en_iyi = max(cv, key=cv.get)
yaz(f"\nÇapraz doğrulamaya göre en iyi model: {en_iyi} (%{cv[en_iyi]:.2f})")

egit = {"knn": knn_egit, "rtrees": orman_egit, "svm_dogrusal": lambda X, y: svm_egit(X, y, cv2.ml.SVM_LINEAR),
        "svm_rbf": lambda X, y: svm_egit(X, y, cv2.ml.SVM_RBF)}[en_iyi]
yaz(f"\n{'öznitelik':<16}{'boyut':>7}{'doğruluk':>11}   sınıf bazında doğru")
for turler in [(t,) for t in TURLER] + [TURLER]:
    A, b, At, bt = oznitelikleri_yukle(turler)
    t = tahmin_et(egit(A, b), At)
    m = karisiklik(bt, t)
    yaz(f"{'+'.join(turler):<16}{A.shape[1]:>7}{100 * dogruluk(bt, t):>10.2f}%   " +
        ", ".join(f"{s} {m[i, i]}/{m[i].sum()}" for i, s in enumerate(SINIFLAR)))

# ---------------- yanlış sınıflandırılanlar: önce en iyi modelin, sonra diğer modellerin hataları
with open(os.path.join(CIKTI, "bolme.json")) as f:
    test = json.load(f)["test"]
yaz("\nYanlış sınıflandırılan resimler")
hatalar = []
for ad in sorted(tahminler, key=lambda a: -cv[a]):
    for i in np.flatnonzero(tahminler[ad] != yt):
        yaz(f"  {ad:<13} {test[i][0]:<28} -> {SINIFLAR[tahminler[ad][i]]}")
        if i not in [h[1] for h in hatalar]:
            hatalar.append((ad, i))
hatalar = hatalar[:10]
fig, eksen = plt.subplots(2, 5, figsize=(20, 8.5))
for e in eksen.ravel():
    e.axis("off")
for e, (ad, i) in zip(eksen.ravel(), hatalar):
    e.imshow(cv2.imread(os.path.join(VERI, test[i][0]))[:, :, ::-1])
    e.set_title(f"{test[i][0]}\ntahmin: {SINIFLAR[tahminler[ad][i]]} ({ad})")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "madde5_yanlislar.png"), dpi=65)
with open(os.path.join(CIKTI, "madde5_test.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rapor) + "\n")
