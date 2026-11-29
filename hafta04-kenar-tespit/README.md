# Hafta 4 – Kenar Tespit Filtreleri

| Madde | Dosya |
|---|---|
| 1, 2, 3 – Prewitt X, Prewitt Y, Sobel X/Y (önce Gauss) | [madde1_2_3_prewitt_sobel.py](madde1_2_3_prewitt_sobel.py) |
| 4 – Sobel / Prewitt karşılaştırma metni | **[sobel_prewitt_karsilastirma.md](sobel_prewitt_karsilastirma.md)** |
| 5 – Laplacian 3x3 + karşılaştırma dokümanı | [madde5_6_laplacian_log.py](madde5_6_laplacian_log.py), **[laplacian_karsilastirma.md](laplacian_karsilastirma.md)** |
| 6 – LoG 7x7, Gauss'lu ve Gauss'suz filtrelerle kıyas | [madde5_6_laplacian_log.py](madde5_6_laplacian_log.py), [madde7_karsilastirma.py](madde7_karsilastirma.py) |
| 7 – OpenCV Canny, süre ve doğruluk karşılaştırması | [madde7_karsilastirma.py](madde7_karsilastirma.py) |
| Ödev 1 – Canny'nin sıfırdan yazılması | [odev_canny.py](odev_canny.py) |
| Ödev 2 – Canny adımlarının neden gerekli olduğunun tartışması | **[canny_adimlari_tartisma.md](canny_adimlari_tartisma.md)**, deneyler: [canny_deneyler.py](canny_deneyler.py) |

Ortak çekirdekler ve doğruluk fonksiyonları [kenar.py](kenar.py), test görüntüleri
[goruntu_hazirla.py](goruntu_hazirla.py) ile üretildi:

- `resimler/gercek.png`: gerçek fotoğraf, görsel karşılaştırma için.
- `resimler/sentetik.png`: kenarları kesin bilinen şekiller ve σ=15 Gauss gürültüsü.
- `resimler/sentetik_kenar.png`: gerçek kenar haritası (ground truth).

**Doğruluk ölçütü:** Bulunan kenarlar gerçek kenar haritasıyla 2 piksel toleransla eşleştirilir.
- Kesinlik: bulunan kenarların ne kadarı gerçek.
- Duyarlılık: gerçek kenarların ne kadarı bulundu.
- F1: ikisinin harmonik ortalaması.

Eşik seçimi sonucu çok etkilediği için her yöntem kendi en iyi eşiğiyle değerlendirildi.

---

## Madde 1-3 – Prewitt ve Sobel

![](outputs/madde1_2_3_karsilastirma.png)

- `[-1 0 1]` biçimli çekirdekler (Prewitt X, Sobel X) **dikey** kenarlarda cevap verir.
- `[-1 -1 -1; 0 0 0; 1 1 1]` biçimli çekirdekler (Prewitt Y, Sobel Y) **yatay** kenarlarda cevap verir.
- İşaret, geçişin yönünü gösterir: beyaz koyudan açığa, siyah açıktan koyuya.
- Kendi Sobel çekirdeğim `cv2.Sobel` ile birebir aynı sonucu veriyor (en büyük fark 0).

Karşılaştırma: [sobel_prewitt_karsilastirma.md](sobel_prewitt_karsilastirma.md)

## Madde 5-6 – Laplacian ve LoG

![](outputs/madde5_6_karsilastirma.png)

![](outputs/madde5_6_yakin_plan.png)

7x7 LoG çekirdeği σ=1 ile formülden üretildi. Düz bölgede cevap sıfır olsun diye toplamı sıfıra çekildi.

## Madde 6-7 – Sayısal karşılaştırma

Ham çıktı: [outputs/madde6_7_olcumler.txt](outputs/madde6_7_olcumler.txt)

| Yöntem | F1 (Gauss yok) | F1 (Gauss 5x5) | Kesinlik / Duyarlılık (Gauss'lu) | Süre (1024x768) |
|---|---|---|---|---|
| Prewitt | 0.846 | 0.920 | 0.944 / 0.897 | 2.37 ms |
| Sobel | 0.829 | 0.922 | 0.945 / 0.901 | 2.37 ms |
| Laplacian 3x3 | 0.061 | 0.345 | 0.385 / 0.313 | 2.53 ms |
| LoG 7x7 | 0.311 | 0.705 | 0.849 / 0.603 | 3.63 ms |
| **Canny (OpenCV)** | **0.853** | **0.977** | **0.969 / 0.985** | **0.59 ms** |

![](outputs/madde7_dogruluk_sure.png)

![](outputs/madde6_7_kenar_haritalari.png)

### Madde 6 yorumu: LoG

- **LoG, Laplacian'ın gürültü sorununu büyük ölçüde çözüyor.** Gauss'suz Laplacian F1 0.06 iken
  LoG 0.31 veriyor. Ek bir Gauss ile 0.705'e çıkıyor. LoG, Gauss ile türevi tek çekirdekte
  birleştirdiği için gürültü türev alınmadan önce bastırılıyor.
- **Gauss'suz durumda bile LoG > Laplacian** ama LoG < Sobel/Prewitt. 7x7 LoG'un içindeki σ=1'lik
  Gauss, σ=15'lik gürültü için zayıf kalıyor. Ek Gauss uygulamak etkin σ'yı √2'ye çıkarıyor ve bu
  büyük fark yaratıyor (0.31 → 0.705). Pratikte LoG'un σ'sı gürültü seviyesine göre seçilmeli.
- **Gauss'lu LoG'un kesinliği yüksek (0.85), duyarlılığı düşük (0.60).** Bulduğu kenarlar doğru ama
  bazılarını kaçırıyor. Sebebi, sıfır geçişinin zayıf kontrastlı kenarlarda gürültü yüzünden kopuk
  kopuk oluşması. Haritada dikdörtgenin yanındaki düşük kontrastlı dikey bant (140 ile 60
  arasındaki kenar) kısmen kayboluyor.
- **Gauss ön işleminin etkisi tüm filtrelerde olumlu.** En büyük kazanç ikinci türev filtrelerinde:
  Laplacian ×5.7, LoG ×2.3. Birinci türev filtrelerinde artış ~0.08.
- LoG 7x7 olduğu için (49 çarpma) 3x3 filtrelerden yaklaşık 1.5 kat yavaş.

### Madde 7 yorumu: Canny

- **Doğruluk:** Canny açık ara en iyisi (F1 0.977). Sebebi, diğer yöntemlerin sadece bir filtre ve eşik
  olması, Canny'nin ise iki ek adım içermesi:
  1. *Non-maximum suppression* kalın gradyan bantlarını 1 piksele indirir. Bu, kesinliği artırır
     (0.945 → 0.969).
  2. *Histerezis* zayıf ama güçlü bir kenara bağlı pikselleri korur. Böylece kenarlar kopmadan
     devam eder ve duyarlılık artar (0.901 → 0.985).
- **Gauss'suz Canny** (0.853) Sobel ile aynı seviyeye düşüyor, çünkü OpenCV'nin `cv2.Canny`'si kendi
  içinde Gauss uygulamıyor. Ön yumuşatma kullanıcıya bırakılmış.
- **Çalışma zamanı:** Canny en hızlısı (0.59 ms), çünkü OpenCV'nin Canny'si tek, optimize edilmiş bir
  C++ fonksiyonu (SIMD ve çok çekirdek). Diğer yöntemler burada Python'dan ayrı ayrı çağrılan
  adımlardan oluşuyor: `filter2D` x2, `hypot`, eşik ve float32 dönüşümleri. Asıl maliyet her adımda
  yeni bir ara dizi oluşturmak. Hesap karmaşıklığı olarak Canny diğerlerinden daha pahalı
  (Sobel + NMS + histerezis). Aynı dilde ve aynı optimizasyonla yazılsalar Sobel daha hızlı olurdu.
  Bunu kendi Canny gerçeklememde görmek mümkün (aşağıda 124 ms).

---

## Haftaya kadar ödev 1 – Canny'nin sıfırdan yazılması

[odev_canny.py](odev_canny.py) içinde her adım ayrı bir fonksiyon:

| Adım | Fonksiyon | Açıklama |
|---|---|---|
| 1 | `gurultu_bastir` | 5x5 Gauss çekirdeği (σ=1.4) formülden üretilir, kendi konvolüsyonumla uygulanır |
| 2 | `sobel_gradyan` | Sobel X/Y ile `gx`, `gy`, büyüklük `√(gx²+gy²)` ve yön `atan2(gy, gx)` |
| 3 | `non_maximum_suppression` | Yön 0/45/90/135°'ye yuvarlanır, piksel gradyan yönündeki iki komşusundan küçükse silinir |
| 4 | `histerezis_esikleme` | `≥ yüksek`: güçlü kenar. `düşük..yüksek`: zayıf kenar, güçlü kenara 8-komşulukla bağlıysa (BFS) kenar olur |

![](outputs/odev_canny_adimlar.png)

![](outputs/odev_canny_yakin_plan.png)

**OpenCV ile karşılaştırma** (aynı yumuşatılmış girdi, düşük=40, yüksek=100, L2 gradyan):

| | Kendi Canny | OpenCV Canny |
|---|---|---|
| Kenar pikseli | 30 586 | 30 723 |
| Birebir aynı piksel | %99.58 | |
| 1 px toleransla F1 (OpenCV referans) | 0.985 | |
| Sentetik görüntüde gerçek kenara göre F1 | 0.944 | 0.942 |
| Süre (1024x768) | 123.9 ms | 9.9 ms |

Kalan küçük farkların nedeni NMS'deki yön yuvarlaması ve eşitlik durumları. OpenCV, açıları
4 yöne `tan(22.5°)` sınırlarıyla tam sayı aritmetiğinde ayırıyor ve eşit komşularda tek tarafı tercih
ediyor. Hız farkı Python'daki BFS döngüsünden ve ara dizilerden kaynaklanıyor.
