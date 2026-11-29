# MADDE 2: Görüntüyü 4 parçaya bölüp 4 thread ile her parçaya farklı parlaklık verme
# MADDE 3: Aynı işin 1 thread ve 4 thread süre karşılaştırması
import time
import threading
import cv2
import numpy as np
import matplotlib.pyplot as plt

RESIM_YOLU = "resimler/gri.png"
PARLAKLIK = [-60, -20, 20, 60]   # sol üst, sağ üst, sol alt, sağ alt parçaya eklenecek değer
TEKRAR_NUMPY = 50                # süre ölçümü kaç kez tekrarlanıp ortalaması alınacak
TEKRAR_DONGU = 3                 # saf Python döngüsü yavaş olduğu için daha az tekrar

gri = cv2.imread(RESIM_YOLU, cv2.IMREAD_GRAYSCALE)
gri = cv2.resize(gri, (1024, 768))
yukseklik, genislik = gri.shape


def dort_parca(h, w):
    """Görüntüyü 4 eşit parçaya bölen dilimleri (satır, sütun) döndürür."""
    yh, yw = h // 2, w // 2
    return [(slice(0, yh), slice(0, yw)), (slice(0, yh), slice(yw, w)),
            (slice(yh, h), slice(0, yw)), (slice(yh, h), slice(yw, w))]


PARCALAR = dort_parca(yukseklik, genislik)


# ---- İki farklı parlaklık fonksiyonu ----
def parlaklik_numpy(kaynak, hedef, dilim, deger):
    # int16'ya çevirip ekliyoruz, sonra 0..255'e kırpıyoruz (uint8'de taşma olmasın)
    parca = kaynak[dilim].astype(np.int16) + deger
    hedef[dilim] = np.clip(parca, 0, 255).astype(np.uint8)


def parlaklik_dongu(kaynak, hedef, dilim, deger):
    # Piksel piksel saf Python döngüsü (karşılaştırma için)
    satirlar = range(dilim[0].start, dilim[0].stop)
    sutunlar = range(dilim[1].start, dilim[1].stop)
    for y in satirlar:
        for x in sutunlar:
            v = int(kaynak[y, x]) + deger
            hedef[y, x] = 0 if v < 0 else (255 if v > 255 else v)


def tek_thread(fonksiyon):
    cikti = np.empty_like(gri)
    for dilim, deger in zip(PARCALAR, PARLAKLIK):
        fonksiyon(gri, cikti, dilim, deger)
    return cikti


def dort_thread(fonksiyon):
    cikti = np.empty_like(gri)
    threadler = [threading.Thread(target=fonksiyon, args=(gri, cikti, dilim, deger))
                 for dilim, deger in zip(PARCALAR, PARLAKLIK)]
    for t in threadler:
        t.start()
    for t in threadler:
        t.join()
    return cikti


def sure_olc(is_fonksiyonu, tekrar):
    sureler = []
    for _ in range(tekrar):
        bas = time.perf_counter()
        sonuc = is_fonksiyonu()
        sureler.append(time.perf_counter() - bas)
    return sonuc, np.median(sureler) * 1000   # ms


sonuc_1, sure_np_1 = sure_olc(lambda: tek_thread(parlaklik_numpy), TEKRAR_NUMPY)
sonuc_4, sure_np_4 = sure_olc(lambda: dort_thread(parlaklik_numpy), TEKRAR_NUMPY)
_, sure_dg_1 = sure_olc(lambda: tek_thread(parlaklik_dongu), TEKRAR_DONGU)
sonuc_dg_4, sure_dg_4 = sure_olc(lambda: dort_thread(parlaklik_dongu), TEKRAR_DONGU)

assert np.array_equal(sonuc_1, sonuc_4) and np.array_equal(sonuc_1, sonuc_dg_4), "Sonuçlar farklı!"

satirlar = [
    f"Görüntü: {genislik}x{yukseklik}, parça başına {PARLAKLIK} eklendi",
    f"NumPy   1 thread: {sure_np_1:8.3f} ms   4 thread: {sure_np_4:8.3f} ms   hızlanma: {sure_np_1 / sure_np_4:.2f}x",
    f"Döngü   1 thread: {sure_dg_1:8.1f} ms   4 thread: {sure_dg_4:8.1f} ms   hızlanma: {sure_dg_1 / sure_dg_4:.2f}x",
    "Tüm yöntemlerin çıktısı birebir aynı.",
]
print("\n".join(satirlar))
with open("outputs/madde3_sureler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

cv2.imwrite("outputs/madde2_parlaklik_4thread.png", sonuc_4)

fig, eksen = plt.subplots(1, 3, figsize=(17, 4.5))
eksen[0].imshow(gri, cmap="gray", vmin=0, vmax=255); eksen[0].set_title("Orijinal"); eksen[0].axis("off")
eksen[1].imshow(sonuc_4, cmap="gray", vmin=0, vmax=255); eksen[1].axis("off")
eksen[1].set_title(f"4 thread, parçalara {PARLAKLIK}")
x = np.arange(2)
eksen[2].bar(x - 0.2, [sure_np_1, sure_dg_1], 0.4, label="1 thread")
eksen[2].bar(x + 0.2, [sure_np_4, sure_dg_4], 0.4, label="4 thread")
eksen[2].set_xticks(x, ["NumPy", "Saf Python döngüsü"]); eksen[2].set_yscale("log")
eksen[2].set_ylabel("süre (ms, log)"); eksen[2].legend(); eksen[2].set_title("Çalışma süresi")
plt.tight_layout()
plt.savefig("outputs/madde2_3_karsilastirma.png", dpi=100)
