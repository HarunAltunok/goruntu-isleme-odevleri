# Hafta 2 – Quantizasyon ve Histogram

Test görüntüsü: `resimler/gri.png` (tek kanallı, her betikte 1024x768'e boyutlandırılıyor).
Tüm çıktılar `outputs/` klasöründe.

| Madde | Dosya | Konu |
|---|---|---|
| 1 | [madde1_quantizasyon.py](madde1_quantizasyon.py) | 8 bit → 6 bit parlaklık nicemleme |
| 2, 3 | [madde2_3_parlaklik_thread.py](madde2_3_parlaklik_thread.py) | 4 parçaya 4 thread ile farklı parlaklık, 1 ve 4 thread süre karşılaştırması |
| 4, 5 | [madde4_5_histogram_thread.py](madde4_5_histogram_thread.py) | 4 parçanın histogramını 4 thread ile hesaplayıp birleştirme, süre karşılaştırması |
| 6 | [madde6_lineer_donusum.py](madde6_lineer_donusum.py) | `0.75·x + 20` ile `0.75·x` karşılaştırması |

```bash
python madde1_quantizasyon.py
```

---

## Madde 1 – 8 bit → 6 bit nicemleme

Alt 2 bit atılarak (`x >> 2`) her 4 komşu seviye tek seviyeye indirildi, gösterim için tekrar
0–255 ölçeğine taşındı (`<< 2`).

| | Değer |
|---|---|
| Farklı seviye sayısı | 255 → 64 |
| En büyük piksel hatası | 3 |
| MSE / PSNR | 3.45 / 42.75 dB |

![](outputs/madde1_karsilastirma.png)

Görüntü ilk bakışta değişmemiş gibi duruyor; 42.75 dB PSNR gözün ayırt edemeyeceği bir fark.
Histogramda ise sürekli dağılımın yerini her 4 seviyede bir çubuk alıyor. Yakın planda gökyüzü
gibi yumuşak geçişli bölgelerde kademelenme (banding) başlıyor; bit sayısı daha da düşürülürse
(4 bit, 3 bit) bu bölgelerde belirgin kontur çizgileri oluşur.

## Madde 2 – 4 thread ile parçalara farklı parlaklık

Görüntü 4 eşit parçaya bölündü, her parça ayrı bir thread'e verildi ve sırasıyla
`-60, -20, +20, +60` eklendi. Taşmayı önlemek için hesap `int16` ile yapılıp `0..255`'e kırpıldı.
Thread'ler aynı çıktı dizisinin farklı dilimlerine yazdığı için kilit (lock) gerekmedi.

![](outputs/madde2_3_karsilastirma.png)

## Madde 3 – 1 thread ve 4 thread süre karşılaştırması

Her ölçüm NumPy için 50, saf Python döngüsü için 3 tekrarın medyanı. Dört yöntemin çıktısı da birebir aynı.

| Yöntem | 1 thread | 4 thread | Hızlanma |
|---|---|---|---|
| NumPy | 0.108 ms | 0.225 ms | 0.48x |
| Saf Python döngüsü | 63.5 ms | 63.7 ms | 1.00x |

**Yorum:**
- **Saf Python döngüsünde hızlanma yok.** CPython'daki GIL (Global Interpreter Lock), aynı anda
  yalnızca bir thread'in Python bytecode çalıştırmasına izin veriyor. 4 thread sırayla çalışıyor.
- **NumPy'da 4 thread daha yavaş.** İş zaten 0.1 ms sürüyor. 4 thread oluşturup başlatmanın ve
  beklemenin maliyeti işin kendisinden büyük. Paralellik ancak iş yeterince büyük olduğunda kazandırır.
- Gerçek bir hızlanma için C++ thread'leri, `multiprocessing` ya da GPU gibi GIL'e takılmayan
  yöntemler gerekir.

## Madde 4 – Parça histogramlarını 4 thread ile hesaplayıp birleştirme

Her thread kendi parçasının 256 elemanlı histogramını çıkarıyor. Ana histogram, 4 parça
histogramının eleman eleman toplamı. Sonuç `cv2.calcHist` ile birebir aynı ve toplam piksel
sayısı 786 432'ye eşit.

![](outputs/madde4_5_histogram.png)

## Madde 5 – Histogramda süre karşılaştırması

| Yöntem | 1 thread | 4 thread | Hızlanma |
|---|---|---|---|
| NumPy (`np.bincount`) | 1.342 ms | 0.843 ms | 1.59x |
| Saf Python döngüsü | 11.5 ms | 12.0 ms | 0.96x |

**Yorum:** Histogram işi parlaklık işinden ağır (1.3 ms). Bu yüzden NumPy sürümünde thread
maliyeti telafi ediliyor ve 1.59 kat hızlanma elde ediliyor. Ama 4 kat değil: thread'lerin
başlatılması ve sonuçların toplanması ek iş, ayrıca 4 thread aynı bellek bant genişliğini paylaşıyor.
Saf Python döngüsü yine GIL nedeniyle hızlanmıyor.

> Süreler bu bilgisayarda (10 çekirdek) ölçüldü; başka makinede değerler değişir ama eğilim aynı kalır.

## Madde 6 – `0.75·x + 20` ile `0.75·x` karşılaştırması

| Görüntü | min | max | ortalama | std | seviye sayısı |
|---|---|---|---|---|---|
| Orijinal | 1 | 255 | 129.23 | 73.17 | 255 |
| 0.75·x | 1 | 191 | 96.92 | 54.88 | 191 |
| 0.75·x + 20 | 21 | 211 | 116.92 | 54.88 | 191 |

![](outputs/madde6_karsilastirma.png)

![](outputs/madde6_donusum_egrileri.png)

**Yorum:**
- **0.75 ile çarpmak** hem parlaklığı hem kontrastı düşürür. Ortalama 129'dan 97'ye, standart sapma
  73'ten 55'e iner. Histogram sola doğru sıkışır ve görüntü koyulaşıp sönükleşir. 255 seviye 191'e
  iner, bazı komşu seviyeler aynı değere düşer ve bu bilgi kaybı geri alınamaz.
- **+20 eklemek** histogramı şeklini bozmadan 20 birim sağa kaydırır. Standart sapma (kontrast) aynı
  kalır (54.88), sadece ortalama parlaklık 20 artar. Bu yüzden `0.75·x + 20` görüntüsü daha aydınlık
  görünür ama kontrastı `0.75·x` ile aynıdır.
- İki sonuç arasındaki fark her pikselde tam 20'dir. Çünkü en büyük değer 211 olduğundan 255'te
  kırpma hiç oluşmadı.
- Genel kural: çarpan (`a`) kontrastı, toplanan değer (`b`) parlaklığı belirler (`y = a·x + b`).
  `a < 1` kontrastı azaltır. `b > 0` bunun yarattığı koyulaşmayı kısmen telafi eder ama kaybolan
  kontrastı geri getirmez.
