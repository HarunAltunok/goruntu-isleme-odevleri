# MADDE 2: 1000x1000 renkli BMP'yi açma, gösterme, griye çevirip BMP kaydetme, dosya boyutlarını kıyaslama
# MADDE 3: 8K (7680x4320) 3 kanallı BMP oluşturma, her pikseli 2'ye bölme, düzenleme süresini ölçme
#   Ekranda göstermek için:  python madde2_3_bmp.py --goster
import os
import sys
import time
import cv2
import numpy as np
from skimage import data

GOSTER = "--goster" in sys.argv

# ------------------------------------------------------------------ Madde 2
yol = "resimler/renkli_1000.bmp"
if not os.path.exists(yol):                           # bir kez üretilir (astronot fotoğrafı, 1000x1000)
    cv2.imwrite(yol, cv2.resize(cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR), (1000, 1000),
                                interpolation=cv2.INTER_CUBIC))

renkli = cv2.imread(yol, cv2.IMREAD_COLOR)
if GOSTER:
    cv2.imshow("1000x1000 renkli BMP", renkli)
    cv2.waitKey(0)
gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
cv2.imwrite("outputs/madde2_gri_1000.bmp", gri)
if GOSTER:
    cv2.imshow("Gri BMP", gri)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

satirlar = ["MADDE 2 - dosya boyutları",
            f"{'Dosya':<26}{'çözünürlük':>12}{'kanal':>7}{'piksel verisi':>15}{'disk boyutu':>14}{'fark (başlık+palet)':>21}"]
for ad, p, resim in [("renkli_1000.bmp", yol, renkli), ("madde2_gri_1000.bmp", "outputs/madde2_gri_1000.bmp", gri)]:
    kanal = 1 if resim.ndim == 2 else resim.shape[2]
    veri = resim.shape[0] * resim.shape[1] * kanal
    disk = os.path.getsize(p)
    satirlar.append(f"{ad:<26}{resim.shape[1]:>6}x{resim.shape[0]:<5}{kanal:>7}{veri:>15,}{disk:>14,}{disk - veri:>21,}")
satirlar.append(f"Oran (renkli / gri): {os.path.getsize(yol) / os.path.getsize('outputs/madde2_gri_1000.bmp'):.3f}")

# ------------------------------------------------------------------ Madde 3
yol_8k = "resimler/sentetik_8k.bmp"                    # ~100 MB, repoya eklenmez (.gitignore)
G, Y = 7680, 4320
if not os.path.exists(yol_8k):
    # Yumuşak renk geçişleri + fotoğraf: her kanalın tüm değerleri kullanılsın
    x = np.linspace(0, 255, G, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, Y, dtype=np.float32)[:, None]
    kanallar = [np.broadcast_to(x, (Y, G)), np.broadcast_to(y, (Y, G)), (x + y) / 2]
    resim_8k = np.dstack([np.rint(k) for k in kanallar]).astype(np.uint8)
    resim_8k[1000:3048, 2000:4048] = cv2.resize(renkli, (2048, 2048))
    cv2.imwrite(yol_8k, resim_8k)

t0 = time.perf_counter()
resim_8k = cv2.imread(yol_8k, cv2.IMREAD_COLOR)
t_okuma = time.perf_counter() - t0


def olc(fonksiyon, tekrar=10):
    """Yalnızca düzenleme süresi: nanosaniye çözünürlüklü sayaç, 10 tekrarın medyanı ve en iyisi."""
    sureler = []
    for _ in range(tekrar):
        bas = time.perf_counter_ns()
        sonuc = fonksiyon()
        sureler.append(time.perf_counter_ns() - bas)
    return sonuc, np.median(sureler) / 1e6, np.min(sureler) / 1e6


yontemler = [
    ("NumPy bit kaydırma (x >> 1)", lambda: resim_8k >> 1),
    ("NumPy tam sayı bölme (x // 2)", lambda: resim_8k // 2),
    ("OpenCV cv2.divide(x, 2)", lambda: cv2.divide(resim_8k, 2)),
    ("OpenCV convertScaleAbs(0.5)", lambda: cv2.convertScaleAbs(resim_8k, alpha=0.5)),
]
satirlar += ["", f"MADDE 3 - 8K BMP: {G}x{Y}x3 = {resim_8k.size:,} bayt, dosya {os.path.getsize(yol_8k):,} bayt, "
             f"okuma {t_okuma * 1000:.0f} ms (ölçüme dahil değil)",
             f"{'Yöntem':<34}{'medyan':>11}{'en iyi':>11}{'GB/s':>11}  sonuç"]
referans = None
for ad, f in yontemler:
    sonuc, medyan, en_iyi = olc(f)
    if referans is None:
        referans = sonuc
    fark = int(np.abs(sonuc.astype(np.int16) - referans).max())
    satirlar.append(f"{ad:<34}{medyan:9.2f}ms{en_iyi:9.2f}ms{resim_8k.size / medyan / 1e6:11.2f}  "
                    f"{'aşağı yuvarlama' if fark == 0 else f'en fazla {fark} fark (en yakına yuvarlama)'}")
t0 = time.perf_counter()
cv2.imwrite("outputs/madde3_8k_yarim.bmp", referans)
satirlar.append(f"Kaydetme: {(time.perf_counter() - t0) * 1000:.0f} ms (ölçüme dahil değil)")
os.remove("outputs/madde3_8k_yarim.bmp")              # 100 MB, repoya eklenmez
cv2.imwrite("outputs/madde3_8k_yarim_onizleme.png", cv2.resize(referans, (960, 540), interpolation=cv2.INTER_AREA))
print("\n".join(satirlar))
with open("outputs/madde2_3_olcumler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
