# MADDE 3: Kendi en yakın komşu sınıflandırıcım ve cv2.ml.KNearest ile karşılaştırılması
import os
import time
import numpy as np
from ortak import CIKTI, SINIFLAR, dogruluk, knn_egit, oznitelikleri_yukle
from oznitelik import ki_kare, oklid

TEKRAR = 10
X, y, Xt, yt = oznitelikleri_yukle()


def uzakliklar(X, Xt, olcut):
    """Her test vektörünün bütün eğitim vektörlerine uzaklığı (geçen haftaki ölçütle)."""
    return np.array([[olcut(t, e) for e in X] for t in Xt])


def knn(D, y, k):
    """En yakın k komşunun oy çokluğu. Eşitlikte, eşit oy alan sınıflardan en yakın komşusu olan kazanır."""
    tahmin = np.zeros(len(D), dtype=np.int32)
    for i, satir in enumerate(D):
        komsu = y[np.argsort(satir, kind="stable")[:k]]
        oy = [0] * len(SINIFLAR)
        for e in komsu:
            oy[e] += 1
        tahmin[i] = next(e for e in komsu if oy[e] == max(oy))
    return tahmin


t0 = time.perf_counter()
D = uzakliklar(X, Xt, oklid)
sure_benim = (time.perf_counter() - t0) * 1000
D_ki = uzakliklar(X, Xt, ki_kare)
model = knn_egit(X, y)
sureler = []
for _ in range(TEKRAR):
    t0 = time.perf_counter()
    model.findNearest(Xt, 5)
    sureler.append((time.perf_counter() - t0) * 1000)

satirlar = [f"{'k':<4}{'kendi (Öklid)':>15}{'cv2 KNearest':>15}{'aynı tahmin':>14}{'kendi (ki-kare)':>18}"]
for k in (1, 3, 5):
    benim = knn(D, y, k)
    _, cv, komsular, uzaklik = model.findNearest(Xt, k)
    cv = cv.ravel().astype(np.int32)
    satirlar.append(f"{k:<4}{100 * dogruluk(yt, benim):>14.2f}%{100 * dogruluk(yt, cv):>14.2f}%"
                    f"{(benim == cv).sum():>10}/{len(yt)}{100 * dogruluk(yt, knn(D_ki, y, k)):>17.2f}%")
    for i in np.flatnonzero(benim != cv):
        satirlar.append(f"      farklı: test {i}, gerçek {SINIFLAR[yt[i]]}, kendi {SINIFLAR[benim[i]]}, cv2 {SINIFLAR[cv[i]]}, "
                        f"komşular {[SINIFLAR[e] for e in y[np.argsort(D[i], kind='stable')[:k]]]}")
satirlar.append(f"en yakın 5 uzaklıkta en büyük fark (cv2 uzaklığın karesini verir): "
                f"{np.abs(np.sort(D, axis=1)[:, :5] ** 2 - np.sort(uzaklik, axis=1)).max():.1e}")
satirlar.append(f"süre ({len(yt)} test x {len(y)} eğitim): kendi {sure_benim:.0f} ms, cv2 {np.mean(sureler):.1f} ms "
                f"({TEKRAR} tekrar ortalaması)")
print("\n".join(satirlar))
with open(os.path.join(CIKTI, "madde3_knn.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
