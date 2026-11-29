# EV ÖDEVİ: Seyrek (sparse) stereo: yalnızca kenar piksellerinde eşleştirme;
# yoğun (dense) yöntemlerle hız ve doğruluk karşılaştırması.
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from stereo import MAKS_FARK, veri_oku, dogruluk, blok_eslestirme, sgbm, sad

sol, sag, gt, gecerli = veri_oku()
BLOK = 9
r = BLOK // 2


def kenarlari_bul(resim):
    return cv2.Canny(cv2.GaussianBlur(resim, (5, 5), 1.2), 30, 90) > 0


def seyrek_eslestirme(ref, diger, kenar, yon):
    """Yalnız kenar piksellerinde SAD blok eşleştirme.
    ref: farkın hesaplandığı görüntü, yon: diğer görüntüde aranacak kayma yönü (-1: x-d, +1: x+d).
    Her kenar pikseli için 32 aday blok tek tek karşılaştırılır (integral görüntü yok:
    sadece gereken bloklar hesaplanır)."""
    a = np.pad(ref.astype(np.float32), r, mode="edge")
    b = np.pad(diger.astype(np.float32), r, mode="edge")
    ys, xs = np.nonzero(kenar)
    pencereler_a = np.lib.stride_tricks.sliding_window_view(a, (BLOK, BLOK))
    pencereler_b = np.lib.stride_tricks.sliding_window_view(b, (BLOK, BLOK))
    bloklar = pencereler_a[ys, xs]                               # (N, 9, 9)
    w = ref.shape[1]
    maliyet = np.full((len(ys), MAKS_FARK), np.inf, dtype=np.float32)
    for d in range(MAKS_FARK):
        xd = xs + yon * d
        icerde = (xd >= 0) & (xd < w)
        aday = pencereler_b[ys[icerde], xd[icerde]]
        maliyet[icerde, d] = np.abs(bloklar[icerde] - aday).sum(axis=(1, 2))
    fark = np.full(ref.shape, np.nan, dtype=np.float32)
    fark[ys, xs] = np.argmin(maliyet, axis=1)
    return fark, len(ys)


# Değerlendirme gerçek fark haritasının hizalı olduğu 3. görüntü (sağ) üzerinde yapılır:
# sağdaki x pikseli, soldaki x + d pikseline karşılık gelir.
kenar = kenarlari_bul(sag)
t0 = time.perf_counter()
seyrek, n = seyrek_eslestirme(sag, sol, kenar, +1)
t_seyrek = time.perf_counter() - t0


def sag_ref(f):
    return np.fliplr(f(np.fliplr(sag).copy(), np.fliplr(sol).copy()))


yogun = {}
# Adil kıyas: aynı doğrudan blok karşılaştırma kodu tüm piksellere uygulanırsa (integral görüntüsüz)
t0 = time.perf_counter()
yogun["Yoğun BM (doğrudan, aynı kod)"] = (seyrek_eslestirme(sag, sol, np.ones_like(kenar), +1)[0],
                                          time.perf_counter() - t0)
for ad, f in [("Yoğun BM (kendi, SAD 9x9)", lambda l, rr: blok_eslestirme(l, rr, sad, BLOK)),
              ("Yoğun SGBM (kendi)", lambda l, rr: sgbm(l, rr, 8, 32))]:
    t0 = time.perf_counter()
    yogun[ad] = (sag_ref(f), time.perf_counter() - t0)

kenar_gecerli = gecerli & kenar
satirlar = [f"Kenar pikseli: {n} / {kenar.size} (%{n / kenar.size * 100:.1f})", "",
            f"{'Yöntem':<28}{'süre':>9}{'kenarlarda hatalı %':>21}{'tüm görüntüde kapsama %':>25}"]
o = dogruluk(seyrek, gt, kenar_gecerli)
satirlar.append(f"{'Seyrek (yalnız kenarlar)':<28}{t_seyrek * 1000:7.0f}ms{o['hatali_%']:21.2f}"
                f"{np.isfinite(seyrek)[gecerli].mean() * 100:25.1f}")
for ad, (fark, sure) in yogun.items():
    o = dogruluk(fark, gt, kenar_gecerli)
    satirlar.append(f"{ad:<28}{sure * 1000:7.0f}ms{o['hatali_%']:21.2f}{100.0:25.1f}")
o_tum_bm = dogruluk(yogun["Yoğun BM (kendi, SAD 9x9)"][0], gt, gecerli)
satirlar.append(f"(Kıyas: yoğun BM tüm görüntüde hatalı %{o_tum_bm['hatali_%']:.2f})")
print("\n".join(satirlar))
with open("outputs/odev_seyrek_olcumler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(1, 4, figsize=(21, 4.6))
eksen[0].imshow(kenar, cmap="gray"); eksen[0].set_title(f"Kenarlar (Canny), {n} piksel")
kalin = cv2.dilate(np.nan_to_num(seyrek, nan=-1), np.ones((2, 2)))   # görünür olsun diye kalınlaştırıldı
eksen[1].imshow(np.where(kalin >= 0, kalin, np.nan), cmap="jet", vmin=0, vmax=MAKS_FARK)
eksen[1].set_facecolor("black"); eksen[1].set_title("Seyrek fark (yalnız kenarlar)")
eksen[2].imshow(yogun["Yoğun SGBM (kendi)"][0], cmap="jet", vmin=0, vmax=MAKS_FARK); eksen[2].set_title("Yoğun SGBM")
eksen[3].imshow(np.where(gecerli, gt, np.nan), cmap="jet", vmin=0, vmax=MAKS_FARK)
eksen[3].set_facecolor("black"); eksen[3].set_title("Gerçek fark")
for e in eksen:
    e.axis("off")
plt.tight_layout()
plt.savefig("outputs/odev_seyrek_stereo.png", dpi=85)
