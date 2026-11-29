# HAFTAYA KADAR GÖREV (1/2): Madde 1-5'in çok thread'li (multi-threaded) gerçeklemesi
# Görüntü yatay şeritlere bölünür, her şerit bir thread'e verilir.
#  - Global işlemler (min/max, histogram): her thread kendi şeridinin kısmi sonucunu
#    hesaplar, sonra kısmi sonuçlar birleştirilir, sonra her thread kendi şeridini dönüştürür.
#  - Komşuluk işlemleri (ortalama, medyan): şeride üstten/alttan filtre yarıçapı kadar
#    fazladan satır (halo) eklenir, böylece şerit sınırlarında da sonuç tek thread ile aynı olur.
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import fonksiyonlar as F

THREAD_SAYISI = 4
TEKRAR = 20

havuz = ThreadPoolExecutor(max_workers=THREAD_SAYISI)


def seritler(yukseklik, n=THREAD_SAYISI):
    sinirlar = np.linspace(0, yukseklik, n + 1).astype(int)
    return list(zip(sinirlar[:-1], sinirlar[1:]))


# ------------------------------------------------ Madde 1: kontrast germe
def germe_mt(resim):
    parcalar = seritler(resim.shape[0])
    kismi = list(havuz.map(lambda s: F.min_max_bul(resim[s[0]:s[1]]), parcalar))
    en_kucuk = min(k[0] for k in kismi)
    en_buyuk = max(k[1] for k in kismi)
    cikti = np.empty_like(resim)

    def isle(s):
        cikti[s[0]:s[1]] = F.kontrast_germe(resim[s[0]:s[1]], en_kucuk, en_buyuk)

    list(havuz.map(isle, parcalar))
    return cikti


# ------------------------------------------------ Madde 2: histogram eşitleme
def esitleme_mt(resim):
    parcalar = seritler(resim.shape[0])
    kismi = list(havuz.map(lambda s: F.histogram_hesapla(resim[s[0]:s[1]]), parcalar))
    lut = F.esitleme_tablosu(np.sum(kismi, axis=0))       # kısmi histogramlar toplanır
    cikti = np.empty_like(resim)

    def isle(s):
        cikti[s[0]:s[1]] = lut[resim[s[0]:s[1]]]

    list(havuz.map(isle, parcalar))
    return cikti


# ------------------------------------------------ Madde 3: CLAHE
def clahe_mt(resim, kirpma_limiti=2.0, izgara=(8, 8)):
    ky, kx = izgara
    kh = resim.shape[0] // ky
    # 1) Karo satırları thread'lere dağıtılır, her thread kendi karolarının tablosunu çıkarır
    tablolar = np.zeros((ky, kx, 256), dtype=np.uint8)

    def tablo_isle(ty):
        tablolar[ty] = F.clahe_tablolari(resim[ty * kh:(ty + 1) * kh], kirpma_limiti, (1, kx))[0]

    list(havuz.map(tablo_isle, range(ky)))
    # 2) Bilineer interpolasyon satır şeritleri halinde paralel yapılır
    cikti = np.empty_like(resim)

    def interp_isle(s):
        cikti[s[0]:s[1]] = F.clahe_interpolasyon(resim, tablolar, s[0], s[1])

    list(havuz.map(interp_isle, seritler(resim.shape[0])))
    return cikti


# ------------------------------------------------ Madde 4-5: komşuluk filtreleri
def komsuluk_mt(resim, fonksiyon, yaricap):
    h = resim.shape[0]
    cikti = np.empty_like(resim)

    def isle(s):
        bas, son = s
        ust = max(bas - yaricap, 0)                 # halo satırları
        alt = min(son + yaricap, h)
        sonuc = fonksiyon(resim[ust:alt])
        cikti[bas:son] = sonuc[bas - ust: bas - ust + (son - bas)]

    list(havuz.map(isle, seritler(h)))
    return cikti


def ortalama_mt(resim):
    return komsuluk_mt(resim, lambda r: F.ortalama_filtre(r, 3), 1)


def medyan_mt(resim):
    return komsuluk_mt(resim, lambda r: F.medyan_filtre(r, 5), 2)


def sure_olc(fonksiyon, resim):
    fonksiyon(resim)                                # ısınma
    sureler = []
    for _ in range(TEKRAR):
        bas = time.perf_counter()
        sonuc = fonksiyon(resim)
        sureler.append(time.perf_counter() - bas)
    return sonuc, np.median(sureler) * 1000


if __name__ == "__main__":
    gorevler = [
        ("1 Kontrast germe", "resimler/dusuk_kontrast.png", F.kontrast_germe, germe_mt),
        ("2 Histogram eşitleme", "resimler/ay.png", F.histogram_esitle, esitleme_mt),
        ("3 CLAHE", "resimler/ay.png", F.clahe, clahe_mt),
        ("4 Ortalama 3x3", "resimler/gurultulu_gauss.png", F.ortalama_filtre, ortalama_mt),
        ("5 Medyan 5x5", "resimler/tuz_biber.png", F.medyan_filtre, medyan_mt),
    ]
    satirlar = [f"{'Madde':<22}{'1 thread (ms)':>15}{f'{THREAD_SAYISI} thread (ms)':>15}{'hızlanma':>11}  aynı mı"]
    for ad, yol, tek, cok in gorevler:
        resim = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
        s1, t1 = sure_olc(tek, resim)
        s4, t4 = sure_olc(cok, resim)
        satirlar.append(f"{ad:<22}{t1:15.2f}{t4:15.2f}{t1 / t4:10.2f}x  {np.array_equal(s1, s4)}")
    print("\n".join(satirlar))
    with open("outputs/madde6_multithread_sureler.txt", "w") as f:
        f.write("\n".join(satirlar) + "\n")
