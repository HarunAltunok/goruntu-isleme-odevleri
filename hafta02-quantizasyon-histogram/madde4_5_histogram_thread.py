# MADDE 4: Görüntüyü 4 parçaya bölüp her parçanın histogramını 4 thread ile hesaplama
#          ve parça histogramlarını toplayarak ana histogramı elde etme
# MADDE 5: Histogram hesaplamada 1 thread ile 4 thread süre karşılaştırması
import time
import threading
import cv2
import numpy as np
import matplotlib.pyplot as plt

RESIM_YOLU = "resimler/gri.png"
TEKRAR_NUMPY = 50
TEKRAR_DONGU = 3

gri = cv2.imread(RESIM_YOLU, cv2.IMREAD_GRAYSCALE)
gri = cv2.resize(gri, (1024, 768))
yukseklik, genislik = gri.shape
yh, yw = yukseklik // 2, genislik // 2
PARCALAR = [gri[:yh, :yw], gri[:yh, yw:], gri[yh:, :yw], gri[yh:, yw:]]


def histogram_numpy(parca):
    # bincount: her değerin kaç kez geçtiğini sayar (0..255)
    return np.bincount(parca.ravel(), minlength=256)


def histogram_dongu(parca):
    hist = [0] * 256
    for deger in parca.ravel().tolist():
        hist[deger] += 1
    return np.array(hist)


def tek_thread(fonksiyon):
    toplam = np.zeros(256, dtype=np.int64)
    for parca in PARCALAR:
        toplam += fonksiyon(parca)
    return toplam


def dort_thread(fonksiyon):
    parca_histleri = [None] * 4

    def isci(i):
        parca_histleri[i] = fonksiyon(PARCALAR[i])

    threadler = [threading.Thread(target=isci, args=(i,)) for i in range(4)]
    for t in threadler:
        t.start()
    for t in threadler:
        t.join()
    # Birleştirme: 4 parçanın histogramı eleman eleman toplanır
    return np.sum(parca_histleri, axis=0), parca_histleri


def sure_olc(is_fonksiyonu, tekrar):
    sureler = []
    for _ in range(tekrar):
        bas = time.perf_counter()
        sonuc = is_fonksiyonu()
        sureler.append(time.perf_counter() - bas)
    return sonuc, np.median(sureler) * 1000


hist_1, sure_np_1 = sure_olc(lambda: tek_thread(histogram_numpy), TEKRAR_NUMPY)
(hist_4, parca_histleri), sure_np_4 = sure_olc(lambda: dort_thread(histogram_numpy), TEKRAR_NUMPY)
_, sure_dg_1 = sure_olc(lambda: tek_thread(histogram_dongu), TEKRAR_DONGU)
(hist_dg_4, _), sure_dg_4 = sure_olc(lambda: dort_thread(histogram_dongu), TEKRAR_DONGU)

# Doğrulama: OpenCV'nin calcHist sonucu ile aynı mı?
hist_opencv = cv2.calcHist([gri], [0], None, [256], [0, 256]).ravel().astype(np.int64)
assert np.array_equal(hist_4, hist_opencv) and np.array_equal(hist_dg_4, hist_opencv)
assert hist_4.sum() == gri.size

satirlar = [
    f"Görüntü: {genislik}x{yukseklik} = {gri.size} piksel",
    f"NumPy   1 thread: {sure_np_1:8.3f} ms   4 thread: {sure_np_4:8.3f} ms   hızlanma: {sure_np_1 / sure_np_4:.2f}x",
    f"Döngü   1 thread: {sure_dg_1:8.1f} ms   4 thread: {sure_dg_4:8.1f} ms   hızlanma: {sure_dg_1 / sure_dg_4:.2f}x",
    "Birleştirilmiş histogram cv2.calcHist ile birebir aynı.",
]
print("\n".join(satirlar))
with open("outputs/madde5_sureler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(2, 3, figsize=(16, 8))
adlar = ["Sol üst", "Sağ üst", "Sol alt", "Sağ alt"]
for i in range(4):
    e = eksen.ravel()[i]
    e.bar(range(256), parca_histleri[i], width=1, color="gray")
    e.set_title(f"{adlar[i]} parça (thread {i + 1})")
eksen[1, 1].bar(range(256), hist_4, width=1)
eksen[1, 1].plot(hist_opencv, "r", lw=0.8, label="cv2.calcHist")
eksen[1, 1].set_title("Birleştirilmiş ana histogram"); eksen[1, 1].legend()
x = np.arange(2)
eksen[1, 2].bar(x - 0.2, [sure_np_1, sure_dg_1], 0.4, label="1 thread")
eksen[1, 2].bar(x + 0.2, [sure_np_4, sure_dg_4], 0.4, label="4 thread")
eksen[1, 2].set_xticks(x, ["NumPy", "Saf Python döngüsü"]); eksen[1, 2].set_yscale("log")
eksen[1, 2].set_ylabel("süre (ms, log)"); eksen[1, 2].legend(); eksen[1, 2].set_title("Çalışma süresi")
plt.tight_layout()
plt.savefig("outputs/madde4_5_histogram.png", dpi=100)
