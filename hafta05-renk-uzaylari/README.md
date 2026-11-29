# Hafta 5 – Renk Uzayları

Kendi renk fonksiyonlarım [renk.py](renk.py) içinde. Test görüntüsü `resimler/renkli.png`
(scikit-image `coffee`, 1024x768).

| Madde | Dosya |
|---|---|
| 1 – Her kanal için kendi `calcHist` | [madde1_2_histogram_gri.py](madde1_2_histogram_gri.py) |
| 2 – RGB → gri, OpenCV ve kendi fonksiyonum, SAD hatası | [madde1_2_histogram_gri.py](madde1_2_histogram_gri.py) |
| 3 – Renk uzayı dönüşümleri (fonksiyonlar parametre olarak), OpenCV ile hata | [madde3_renk_uzaylari.py](madde3_renk_uzaylari.py) |
| 4 – X-ray görüntülerinin yeniden renklendirilmesi | [madde4_xray.py](madde4_xray.py) |
| Haftalık – tüm görevlerin CUDA ile gerçeklenmesi | [haftalik_cuda.ipynb](haftalik_cuda.ipynb) |

---

## Madde 1 – Kanal histogramları

`calc_hist(resim, kanal, bin_sayisi, aralik)` her kanal için ayrı çağrıldı. Her piksel
`(değer − alt) · bin_sayisi / (üst − alt)` kutusuna sayılıyor. Üç kanalda da sonuç `cv2.calcHist`
ile birebir aynı.

![](outputs/madde1_kanal_histogramlari.png)

## Madde 2 – RGB → gri

"Doğru" gri dönüşüm üç kanalın düz ortalaması değildir. İnsan gözü yeşile en duyarlı, maviye en az
duyarlıdır. ITU-R BT.601 parlaklık formülü `Y = 0.299 R + 0.587 G + 0.114 B` bunu yansıtır.

| Yöntem | SAD (OpenCV'ye göre) |
|---|---|
| Kendi `bgr2gray` (OpenCV'nin 15 bitlik sabit noktalı katsayıları: 9798, 19235, 3735) | **0** |
| Aynı formül, ondalıklı hesap (`bgr2gray_float`) | 1 028 (1 028 pikselde 1 fark) |
| Kanal ortalaması `(R+G+B)/3` (yanlış yöntem) | 4 101 188 (piksel başına 5.2) |

![](outputs/madde2_gri_karsilastirma.png)

Ondalıklı hesabın 1'lik farkları, OpenCV'nin katsayıları 2^15'e yuvarlamasından geliyor.
Örneğin 0.114 · 32768 = 3735.55 ama 3735 kullanılıyor. Sınıra yakın değerler farklı tarafa
yuvarlanıyor. Aynı tam sayı katsayılar kullanılınca hata sıfır oluyor.

## Madde 3 – Renk uzayı dönüşümleri

Dönüşüm fonksiyonları bir listede tutuluyor ve `donustur(resim, fonksiyon)` çağırıcısına parametre
olarak veriliyor. Bu, C++'taki fonksiyon pointer dizisinin Python karşılığı (Python'da fonksiyonlar
değişkene atanabilen birinci sınıf nesneler).

Hata hem test görüntüsünde hem de **2^24 = 16 777 216 olası rengin tamamında** ölçüldü:

| Dönüşüm | Görüntü SAD | En büyük fark | 16.7M renkten farklı olan |
|---|---|---|---|
| GRAY | **0** | 0 | **0** |
| YCrCb | **0** | 0 | **0** |
| HSV | 4 839 | 1 (yalnız S kanalı) | 122 820 (%0.73) |
| Lab (float32) | 176 424 | 0.42 | hepsinde < 0.47 |

![](outputs/madde3_kanallar.png)

**GRAY ve YCrCb:** Beklenen sıfır hata elde edildi. OpenCV'nin sabit noktalı katsayıları ve
yuvarlaması (`(x + 2^(n−1)) >> n`) birebir uygulandı.

**HSV:** H ve V kanalları tüm renklerde birebir aynı. S = 255·(V−min)/V kanalında renklerin %0.7'sinde
1 fark var. Bunun sebebini araştırdım ve **OpenCV'nin kendi sonucunun görüntü genişliğine bağlı
olduğunu** buldum. Aynı 16.7M renk 4096 piksel genişliğinde bir görüntüde dönüştürülünce 122 814
renkte S değeri, 1 piksel genişliğindeki görüntüdekinden farklı çıkıyor. Geniş satırlar SIMD
(vektör) koduyla float32 bölmeyle, satır sonları skaler kodla hesaplanıyor ve ikisi tam x.5
durumlarında farklı yuvarlıyor. Benim S formülüm tam rasyonel değeri yuvarladığı için iki OpenCV
yolundan da en fazla 1 uzakta. Bu yüzden sıfır hata HSV'de deterministik olarak mümkün değil
(OpenCV 5.1.0).

**Lab:** 8 bit Lab dönüşümü OpenCV'de gama ve küp kök için tablo/eğri yaklaşımlarıyla yapılıyor.
Bu yüzden float32 sürüm karşılaştırıldı. Formül aynı: sRGB gama açma → XYZ (D65) → `f(t)` → L, a, b.
OpenCV gama ve küp kökü kendi içinde spline ile yaklaşık hesapladığı için en fazla 0.42 birim fark
var. L 0–100 aralığında olduğundan bu fark %0.4'ün altında ve gözle görülemez.

## Madde 4 – X-ray renklendirme

Veri: [HUMS X-ray veri seti](https://www.kaggle.com/datasets/orvile/hums-x-ray-dataset). Ödev metninde
"ThreadsRGB" diye geçen klasörün veri setindeki adı `ThreatsRGB` (150 görüntü). Seçimde öznellik
olmasın diye sıralı listeden her 30 görüntüde bir alındı (`resimler/xray/`, 5 görüntü).
Her görüntü önce kendi `bgr2gray` fonksiyonumla griye çevrildi, sonra aşağıdaki paletle renklendirildi.

**Palet seçimi:** Havalimanı güvenlik tarayıcılarında operatörlerin alıştığı standart renk kodu
kullanıldı:

| Gri seviye (zayıflama) | Renk | Anlamı |
|---|---|---|
| 0–40 | siyah → koyu mavi | ışını geçirmeyen, çok yoğun/kalın |
| 40–110 | mavi | metal (yüksek atom numarası) |
| 110–150 | yeşil | karışık / hafif inorganik |
| 150–220 | turuncu | organik (plastik, gıda, patlayıcı, uyuşturucu) |
| 220–255 | açık turuncu → beyaz | ince malzeme / boş alan |

Bu sıranın seçilme sebepleri:
- Operatörler bu renk kodlamasıyla eğitiliyor. Alışık olmadıkları bir palet (gökkuşağı, jet gibi)
  tanıma süresini uzatır.
- Turuncu ile mavi gözün en kolay ayırdığı zıt renk çiftlerinden biri. Tehdit açısından en kritik iki
  sınıf olan organik (patlayıcı) ve metal (silah) bu yüzden birbirinden net ayrılıyor.
- Renkler parlaklığa göre sıralı olduğu için gri görüntüdeki yoğunluk bilgisi kaybolmuyor.

![](outputs/madde4_palet.png)

![](outputs/madde4_xray_karsilastirma.png)

| Görüntü | Boyut | Renk tonu uyumu (doygun piksellerde ±40°) |
|---|---|---|
| image_0_1000 (bıçaklar) | 789x478 | %38.7 |
| image_0_1928 (test valizi) | 581x478 | %73.6 |
| image_0_898 (tek bıçak) | 61x263 | %40.4 |
| pngImg_29 (küçük nesne) | 128x604 | %5.4 |
| pngImg_56 (test valizi) | 643x520 | %72.8 |

**Orijinal ile üretilen görüntü arasındaki farkın yorumu:**

Orijinal görüntüler **çift enerjili** tarayıcıdan geliyor. Nesne iki farklı enerjide ışınlanıyor ve
iki zayıflamanın oranından malzemenin **atom numarası** (organik mi, metal mi) tahmin ediliyor.
Renk bu malzeme bilgisini taşıyor. Gri görüntüye geçince bu bilgi kayboluyor. Geriye yalnızca
toplam zayıflama kalıyor, o da **kalınlık × yoğunluk** ile orantılı. Bu yüzden:

- **Kalın organik nesneler mavi görünüyor.** Test valizlerindeki kalın plastik/organik bloklar
  (orijinalde koyu turuncu) çok zayıflattığı için gri görüntüde koyu çıkıyor, palet de onları
  metal rengine boyuyor. Tersine, valiz kenarındaki gibi ince metaller açık gri çıkıp yeşile kayıyor.
- **İnce metal bıçaklar yeşil/turuncu.** image_0_1000 ve image_0_898'deki bıçaklar orijinalde
  mavi (metal). Ama ince oldukları için ışını az zayıflatıyorlar, gri seviyeleri organik bir nesneninkine
  yakın. Uyumun %40 civarında kalmasının sebebi bu.
- **Kalın ve homojen bölgelerde uyum yüksek.** Test valizlerinde nesnelerin çoğu için kalınlık ile
  malzeme aynı yönde değişiyor. Bu yüzden ton uyumu %73'e çıkıyor ve genel görünüm orijinale benziyor.
- **pngImg_29'da uyum %5.** Görüntüdeki doygun piksellerin çoğu orijinaldeki pembe/mor işaret
  çizgileri. Bu renk standart paletin dışında (tarayıcının "ayırt edilemedi" işareti) ve gri
  seviyeden geri üretilemez.
- Parlaklık (L) farkı ortalama yalnızca 0.7–2.7 birim. Yani yeniden renklendirme yoğunluk bilgisini
  koruyor, kaybolan yalnızca malzeme sınıfı.

**Sonuç:** Tek bir gri kanaldan malzeme sınıfını kesin olarak geri üretmek mümkün değil. Ödevdeki
renklendirme operatörün göz yorgunluğunu azaltıyor ve yoğun bölgeleri hızlı fark ettiriyor. Ama
"mavi = kesin metal" gibi bir yorum için çift enerjili orijinal renk bilgisi gerekli.

---

## Haftalık ödev – CUDA

[haftalik_cuda.ipynb](haftalik_cuda.ipynb): Numba CUDA kernel'leri.

| Görev | Kernel | Simülatörde doğrulama (kendi CPU / OpenCV en büyük fark) |
|---|---|---|
| 1 Kanal histogramları | `k_kanal_histogram` (blok başına 3x256 paylaşımlı bellek) | 0 / 0 |
| 2 GRAY | `k_gri` | 0 / 0 |
| 3 YCrCb | `k_ycrcb` | 0 / 0 |
| 3 HSV | `k_hsv` | 0 / 1 |
| 3 Lab (float32) | `k_lab` | 1.8e-5 / 0.25 |
| 4 X-ray renklendirme | `k_xray` (gri + LUT tek kernel'de) | 0 / 0 |

Kernel'ler Numba'nın CUDA simülatöründe doğrulandı. Gerçek GPU süreleri defter Colab'da (T4)
çalıştırılınca son hücrede tablo olarak çıkar.
