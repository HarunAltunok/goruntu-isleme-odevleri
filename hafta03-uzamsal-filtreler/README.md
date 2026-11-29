# Hafta 3 – Uzamsal Filtreler

Kendi yazdığım tüm fonksiyonlar [fonksiyonlar.py](fonksiyonlar.py) içinde. Madde betikleri, çok
thread'li sürüm ve CUDA defteri bu dosyayı kullanıyor. OpenCV'nin hazır fonksiyonları yalnızca
sonuçları doğrulamak için çağrıldı.

| Madde | Dosya | Girdi |
|---|---|---|
| 1 – Min/max ile doğrusal kontrast germe | [madde1_kontrast_germe.py](madde1_kontrast_germe.py) | `dusuk_kontrast.png` |
| 2 – Histogram, CDF, histogram eşitleme | [madde2_histogram_esitleme.py](madde2_histogram_esitleme.py) | `ay.png` |
| 3 – OpenCV CLAHE ve kendi CLAHE gerçeklemem | [madde3_clahe.py](madde3_clahe.py) | `ay.png` |
| 4 – 3x3 ortalama filtre (konvolüsyon) | [madde4_ortalama_filtre.py](madde4_ortalama_filtre.py) | `gurultulu_gauss.png` |
| 5 – OpenCV ve kendi 5x5 medyan filtrem | [madde5_medyan_filtre.py](madde5_medyan_filtre.py) | `tuz_biber.png` |
| Haftaya kadar – çok thread'li gerçekleme | [madde6_multithread.py](madde6_multithread.py) | hepsi |
| Haftaya kadar – CUDA gerçeklemesi (Colab) | [madde6_cuda.ipynb](madde6_cuda.ipynb) | hepsi |

Test görüntüleri [goruntu_hazirla.py](goruntu_hazirla.py) ile scikit-image örneklerinden üretildi:
- `dusuk_kontrast.png`: değerleri [81, 152] aralığına sıkıştırılmış madeni para fotoğrafı.
- `ay.png`: değerlerinin %90'ı 96–123 arasında olan, doğal olarak düşük kontrastlı ay yüzeyi.
- `gurultulu_gauss.png` ve `tuz_biber.png`: temiz görüntüye σ=25 Gauss gürültüsü ve %10 tuz-biber gürültüsü eklenmiş halleri.

## Kendi fonksiyonlarım ile OpenCV karşılaştırması

| Madde | Kendi fonksiyonum | OpenCV karşılığı | En büyük piksel farkı |
|---|---|---|---|
| 1 | `kontrast_germe` | `cv2.normalize(NORM_MINMAX)` | 0 |
| 2 | `histogram_esitle` | `cv2.equalizeHist` | 0 |
| 3 | `clahe` | `cv2.createCLAHE(2.0, (8,8))` | 1 (786 432 pikselden 48'inde) |
| 4 | `ortalama_filtre` | `cv2.blur(3x3)` | 0 |
| 5 | `medyan_filtre` | `cv2.medianBlur(5)` | 0 |

---

## Madde 1 – Doğrusal kontrast germe

`yeni = (eski − min) · 255 / (max − min)`. Girdide min=81, max=152 (72 seviye) bulundu, ölçek 3.59.

![](outputs/madde1_karsilastirma.png)

Histogram şekli değişmeden 0–255 aralığına yayıldı. Doğrusal germe yeni bilgi üretmez: 72 farklı
seviye yine 72 seviye kalır, aralarındaki boşluklar büyür (histogramdaki "taraklı" görünüm).
Yöntem, görüntüde tek bir aşırı parlak ya da koyu piksel bile varsa işe yaramaz. Min/max değeri
0/255 olur ve hiçbir şey değişmez. Bu yüzden `ay.png`'de doğrusal germe etkisizdir; o görüntü
madde 2 ve 3'te kullanıldı.

## Madde 2 – Histogram eşitleme

1. `histogram_hesapla`: her piksel kendi seviyesinin sayacını 1 artırır.
2. `cdf_hesapla`: kümülatif toplam.
3. `esitleme_tablosu`: `lut[v] = round((cdf[v] − cdf_min) · 255 / (N − cdf_min))`.
4. Her piksel tablodan yeni değerini alır.

![](outputs/madde2_karsilastirma.png)

Eşitleme sonrası CDF neredeyse düz bir doğru oluyor, yani seviyeler eşit kullanılıyor. Standart sapma
13.2'den 74.0'a çıktı. Ama global eşitleme ay yüzeyinde aşırı kontrast yaratıyor: kraterlerin içi
tamamen siyaha, düz bölgeler beyaza gidiyor ve gürültü belirginleşiyor.

## Madde 3 – CLAHE

Kendi gerçeklemem OpenCV'nin algoritmasını izliyor:
1. Resim 8x8 karoya bölünür (her karo 128x96).
2. Her karonun histogramı çıkarılır ve `limit = 2.0 · karo_alanı / 256` üstü kırpılır.
3. Kırpılan fazlalık tüm seviyelere eşit dağıtılır, artan kısım aralıklı dağıtılır.
4. Her karo için CDF'den bir eşitleme tablosu çıkarılır.
5. Her piksel, en yakın 4 karo merkezinin tablolarından **bilineer interpolasyonla** değer alır.

![](outputs/madde3_karsilastirma.png)

- Kendi CLAHE'm ile OpenCV arasında 786 432 pikselden yalnızca 48'i 1 değer farklı. Bu, float
  yuvarlama sırasından kaynaklanıyor.
- Global eşitlemeye göre CLAHE yerel kontrastı artırırken parlaklık dengesini koruyor. Kırpma
  limiti, düz bölgelerdeki gürültünün aşırı büyütülmesini engelliyor.
- "İnterpolasyonsuz" panel, 5. adım olmadan ne olacağını gösteriyor: karolar arasında belirgin blok
  sınırları oluşuyor.
- Süre: OpenCV 1.7 ms, kendi CLAHE'm 14.9 ms.

## Madde 4 – 3x3 ortalama filtre

`konvolusyon` fonksiyonu çekirdeği 180° çevirir, resmi kenarlardan yansıtarak (reflect-101) doldurur
ve her çekirdek elemanı için kaydırılmış resmi ağırlıkla toplar.

![](outputs/madde4_karsilastirma.png)

| | PSNR |
|---|---|
| Gauss gürültülü (σ=25) | 20.58 dB |
| 3x3 ortalama sonrası | 29.35 dB |

Ortalama filtre gürültünün varyansını yaklaşık 9'a böler (9 bağımsız pikselin ortalaması). PSNR
9 dB artıyor. Bedeli kenarların bulanıklaşması: kamera ve yüz hatları yumuşuyor.

## Madde 5 – 5x5 medyan filtre

Her pikselin 5x5 komşuluğu (25 değer) sıralanıp 13. eleman alınıyor. Kenarlarda en yakın piksel
tekrarlanıyor (OpenCV ile aynı davranış).

![](outputs/madde5_karsilastirma.png)

| | PSNR | Süre |
|---|---|---|
| Tuz-biber (%10) | 14.79 dB | |
| 5x5 ortalama (kıyas için) | 25.75 dB | |
| OpenCV `medianBlur` 5x5 | 34.63 dB | 4.8 ms |
| Kendi medyan 5x5 | 34.63 dB | 138.6 ms |

Medyan filtre tuz-biber gürültüsünde ortalamadan çok daha iyi (34.6 dB'ye karşı 25.8 dB). Uç değerler
(0 ve 255) sıralamada başa ve sona gittiği için ortanca değeri etkilemiyor. Ortalama filtre ise bu uç
değerleri komşulara yayıp gri lekeler bırakıyor. Medyan filtre kenarları da daha iyi koruyor.

---

## Haftaya kadar görev – Çok thread'li gerçekleme

[madde6_multithread.py](madde6_multithread.py): görüntü 4 yatay şeride bölünüyor.

- **Global işlemler** (min/max, histogram): her thread kendi şeridinin kısmi sonucunu hesaplıyor,
  sonuçlar birleştiriliyor (min'lerin min'i, histogramların toplamı), sonra her thread kendi
  şeridini dönüştürüyor.
- **CLAHE:** karo tabloları 8 karo satırı halinde thread'lere dağıtılıyor, ardından interpolasyon
  satır şeritleri halinde paralel yapılıyor.
- **Komşuluk filtreleri:** her şeride üstten ve alttan filtre yarıçapı kadar ek satır (halo)
  veriliyor. Böylece şerit sınırlarındaki pikseller de tek thread'li sonuçla birebir aynı oluyor.

| Madde | 1 thread | 4 thread | Hızlanma | Sonuç aynı mı |
|---|---|---|---|---|
| 1 Kontrast germe | 1.22 ms | 0.55 ms | 2.22x | evet |
| 2 Histogram eşitleme | 1.68 ms | 1.38 ms | 1.22x | evet |
| 3 CLAHE | 15.69 ms | 7.23 ms | 2.17x | evet |
| 4 Ortalama 3x3 | 3.40 ms | 1.39 ms | 2.44x | evet |
| 5 Medyan 5x5 | 137.66 ms | 41.75 ms | 3.30x | evet |

Hafta 2'den farklı olarak burada gerçek bir hızlanma var. NumPy'ın sıralama ve aritmetik
işlemleri büyük dizilerde GIL'i bırakıyor, böylece thread'ler gerçekten aynı anda çalışabiliyor.
İş ne kadar ağırsa (medyan filtre) hızlanma o kadar 4'e yaklaşıyor. Histogram eşitlemede kazanç
düşük kalıyor. İş zaten çok kısa (1.7 ms) ve histogramı sayan `np.add.at` işlemi paralelleşmeye
uygun değil.

## Haftaya kadar görev – CUDA gerçeklemesi

[madde6_cuda.ipynb](madde6_cuda.ipynb): Numba CUDA ile yazılmış kernel'ler. Her piksel bir GPU
thread'i, blok boyutu 16x16.

| Madde | Kernel(ler) |
|---|---|
| 1 | `k_min_max` (atomik min/max), `k_germe` |
| 2 | `k_histogram` (blok içinde paylaşımlı bellekte sayım, sonra global toplam), `k_lut_uygula` |
| 3 | `k_karo_histogram`, `k_karo_tablo` (karo başına bir thread: kırpma + CDF), `k_clahe_interp` |
| 4 | `k_konvolusyon` (reflect-101 kenar), 3x3 ortalama çekirdeği |
| 5 | `k_medyan5` (25 değer yerel dizide, eklemeli sıralama) |

**Sonuçlar (Google Colab, NVIDIA Tesla T4, 1024x768):**

| Madde | Kendi CPU kodum | OpenCV (CPU) | Kendi CUDA kernel'im | CPU / GPU | Fark (kendi CPU) | Fark (OpenCV) |
|---|---|---|---|---|---|---|
| 1 Kontrast germe | 3.76 ms | 0.21 ms | 0.784 ms | 4.8x | 0 | 0 |
| 2 Histogram eşitleme | 5.17 ms | 0.81 ms | 0.986 ms | 5.2x | 0 | 0 |
| 3 CLAHE | 40.04 ms | 4.52 ms | 1.621 ms | 24.7x | 1 | 1 |
| 4 Ortalama 3x3 | 6.99 ms | 0.26 ms | 0.496 ms | 14.1x | 0 | 0 |
| 5 Medyan 5x5 | 309.53 ms | 1.58 ms | 4.032 ms | 76.8x | 0 | 0 |

- **GPU sonuçları doğru:** dört maddede kendi CPU kodumla ve OpenCV ile birebir aynı. CLAHE'de
  interpolasyondaki float yuvarlaması yüzünden en fazla 1 fark var.
- **Kendi CPU koduma göre büyük hızlanma:** Medyan 77 kat, CLAHE 25 kat. Medyan filtrede her piksel
  25 değeri sıralıyor; bu iş tamamen piksel bazında bağımsız olduğu için GPU'nun binlerce
  çekirdeğine çok uygun.
- **OpenCV'nin CPU sürümü küçük işlemlerde hâlâ GPU'dan hızlı** (kontrast germe 0.21 ms'ye karşı 0.78
  ms). 1024x768 görüntüde iş çok küçük; kernel başlatma, atomik işlemler ve min/max ile histogramın
  CPU'ya geri kopyalanması (iki kernel arasında senkronizasyon) toplam süreye baskın geliyor. GPU,
  ancak işlem yoğunluğu arttığında (CLAHE, medyan) ya da görüntü büyüdüğünde öne geçiyor:
  CLAHE'de GPU OpenCV'den 2.8 kat hızlı.
- Süreler görüntünün GPU'ya ilk kopyalanmasını içermiyor. İlk çağrıdaki JIT derlemesi ölçüme
  katılmadı.

Kernel'ler önce Numba'nın CUDA simülatöründe, sonra Colab'da T4 GPU üzerinde test edildi.
Defteri tekrar çalıştırmak için Colab'da *Çalışma zamanı → T4 GPU* seçilip tüm hücreler çalıştırılır.
