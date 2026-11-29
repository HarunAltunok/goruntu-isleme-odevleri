# Hafta 9 – Renkli Görüntüler

| Madde | Dosya |
|---|---|
| 1 – Renk uzaylarının araştırılması | **[madde1_renk_uzaylari_arastirma.md](madde1_renk_uzaylari_arastirma.md)** |
| 2 – 1000x1000 BMP, gri BMP, dosya boyutları | [madde2_3_bmp.py](madde2_3_bmp.py) |
| 3 – 8K BMP, pikselleri 2'ye bölme, süre ölçümü | [madde2_3_bmp.py](madde2_3_bmp.py) |
| 4 – HSV, HSI, YUV, Lab dönüşümleri, BMP kaydetme | [madde4_5_donusum_ten.py](madde4_5_donusum_ten.py) |
| 5 – Ten tespiti: RGB, YCrCb, HSV | [madde4_5_donusum_ten.py](madde4_5_donusum_ten.py) |
| Haftalık 1 – Web kamerası: hareketli bölge + ten | [haftalik1_webcam.py](haftalik1_webcam.py) |
| Haftalık 2 – Kırmızı çemberli trafik işaretleri | [haftalik2_trafik_isaretleri.py](haftalik2_trafik_isaretleri.py) |

Ortak fonksiyonlar (HSI dönüşümü, ten kuralları): [renk9.py](renk9.py).
Test görüntüsü: `resimler/renkli_1000.bmp` (scikit-image astronot fotoğrafı, 1000x1000, 24 bit BMP).
`python madde2_3_bmp.py --goster` ile görüntüler `cv2.imshow` penceresinde de açılır.

---

## Madde 2 – BMP dosya boyutları

| Dosya | Çözünürlük | Kanal | Piksel verisi | Disk boyutu | Fark |
|---|---|---|---|---|---|
| renkli_1000.bmp | 1000x1000 | 3 | 3 000 000 B | 3 000 054 B | 54 B |
| gri_1000.bmp | 1000x1000 | 1 | 1 000 000 B | 1 001 078 B | 1 078 B |

BMP sıkıştırmasız bir format olduğu için dosya boyutu = genişlik × yükseklik × kanal sayısı +
başlık. Renkli dosya grinin neredeyse tam 3 katı (2.997):

- **54 bayt** BMP dosya başlığı (14 B) ve bilgi başlığı (40 B).
- Gri (8 bit) BMP'de ayrıca **1024 baytlık renk paleti** var: 256 giriş × 4 bayt (B, G, R, 0).
  8 bitlik BMP'de piksel değeri doğrudan parlaklık değil, bu tablodaki bir renge işaret eden
  indekstir. Gri görüntüde palet `i → (i, i, i)` biçimindedir.
- Satır uzunluğu 4'ün katı olmak zorunda. 1000 × 3 = 3000 ve 1000 ikisi de 4'ün katı olduğu için
  burada dolgu yok. Örneğin 1001 piksel genişliğinde bir görüntüde her satıra dolgu baytı eklenirdi.

## Madde 3 – 8K BMP'de pikselleri 2'ye bölme

7680 × 4320 × 3 = **99 532 800 bayt** (dosya 99.5 MB). Dosya çalışma anında üretiliyor; GitHub'ın
100 MB sınırına takıldığı için repoya eklenmedi. Yalnızca düzenleme adımı ölçüldü, okuma ve
kaydetme hariç. Ölçüm `perf_counter_ns` ile 10 tekrarın medyanı.

| Yöntem | Medyan | En iyi | Bant genişliği | Sonuç |
|---|---|---|---|---|
| NumPy `x >> 1` | 7.77 ms | 7.44 ms | 12.8 GB/s | aşağı yuvarlama |
| NumPy `x // 2` | 6.68 ms | 6.40 ms | 14.9 GB/s | aşağı yuvarlama |
| **OpenCV `cv2.divide(x, 2)`** | **3.69 ms** | **3.48 ms** | **27.0 GB/s** | en yakına yuvarlama (en fazla 1 fark) |
| OpenCV `convertScaleAbs(x, 0.5)` | 12.94 ms | 12.63 ms | 7.7 GB/s | en yakına yuvarlama |

- 100 milyon bayt birkaç milisaniyede işleniyor. Bu iş bellek bant genişliğiyle sınırlı: her bayt
  okunup yazılıyor ve hesap neredeyse bedava.
- `cv2.divide` en hızlısı. OpenCV bu işi çok çekirdeğe dağıtıp SIMD komutlarıyla yapıyor, NumPy
  ise tek çekirdek kullanıyor.
- `convertScaleAbs` en yavaşı, çünkü önce float'a çevirip mutlak değer alıyor.
- `>> 1` ve `// 2` 127.5 gibi değerleri aşağı (127), `cv2.divide` en yakın çifte (128) yuvarlıyor.
  Bu yüzden sonuçlar arasında en fazla 1 fark var.

Önizleme: [outputs/madde3_8k_yarim_onizleme.png](outputs/madde3_8k_yarim_onizleme.png)

## Madde 4 – Renk uzayı dönüşümleri

Görüntü HSV, HSI, YUV ve Lab uzaylarına çevrilip `outputs/madde4_*.bmp` olarak kaydedildi. HSI
OpenCV'de olmadığı için formülden yazıldı ([renk9.py](renk9.py) içindeki `bgr2hsi`). 8 bit BMP'ye
sığması için bazı kanallar ölçeklendi:
- HSV: H 0–179.
- HSI: H 0–360 → 0–255.
- Lab: L 0–100 → 0–255, a ve b'ye +128 eklendi.

![](outputs/madde4_donusumler.png)

BMP formatı renk uzayı bilgisi taşımaz. Görüntüleyici her 3 kanallı dosyayı BGR olarak gösterir,
bu yüzden kaydedilen dosyalar "yanlış renkli" görünür. Anlamlı olan tek tek kanallardır. H kanalında
giysi ve yüz aynı tonda; parlaklık kanallarında (V, I, Y, L) ise yapı korunuyor.

## Madde 5 – Ten tespiti (ten dışı tam kırmızı)

| Uzay | Kural | Ten olarak işaretlenen |
|---|---|---|
| RGB | Peer ve ark. (2003): R>95, G>40, B>20, max−min>15, \|R−G\|>15, R>G, R>B | %26.4 |
| YCrCb | Chai ve Ngan (1999): 133 ≤ Cr ≤ 173, 77 ≤ Cb ≤ 127 | %29.3 |
| HSV | H ≤ 40° ya da ≥ 340°, 30 ≤ S ≤ 150, V ≥ 80 | %8.6 |

![](outputs/madde5_ten.png)

- **RGB:** Yüzü buluyor ama turuncu uzay giysisini de ten sayıyor. Giysi de "R > G > B ve R yeterince
  büyük" koşulunu sağlıyor. RGB'de renk tonu ile doygunluk ayrı olmadığı için doygun turuncu ile
  ten ayrılamıyor.
- **YCrCb:** Giysiyi doğru biçimde dışarıda bırakıyor (giysinin Cr değeri 183–198, ten 139–157), ama
  bej arka planın bir kısmını ten sanıyor (Cr ~133, alt sınırda).
- **HSV:** Kural HSV'nin ayrı kanallarından yararlanıyor. Ten orta doygunlukta (S 34–175), turuncu
  giysi çok doygun (S 157–236), arka plan neredeyse gri (S 12–27). Bu üç kesim yalnızca S kanalıyla
  ayrılabiliyor ve en temiz sonucu HSV veriyor: yalnız yüz.
  - Literatürdeki hazır HSV eşikleri (S ≥ 58) bu açık tenli yüzün yanaklarını kaçırdı. Bu yüzden eşikler
    yüz, giysi ve arka plandan alınan örneklerin ölçülmesiyle ayarlandı.
  - Ten kuralları genel değildir; aydınlatmaya, kameraya ve kişiye göre ayarlanması gerekir.

---

## Haftalık 1 – Web kamerası: hareketli bölge ve yalnız ROI içinde ten

[haftalik1_webcam.py](haftalik1_webcam.py):

1. Ardışık iki gri kare (21x21 Gauss ile yumuşatılmış) arasındaki mutlak fark alınır ve 25 ile
   eşiklenir. Böylece kamera gürültüsü elenir.
2. Hareketli piksel oranı karenin %0.5'inden azsa "hareket yok" sayılır.
3. Hareketli konturları kapsayan dikdörtgen (20 piksel payla) **ROI** olur. Dışarısı **arka plan**
   kabul edilir ve koyu gri gösterilir.
4. Yalnızca ROI içinde ten tespiti yapılır. Karar YCrCb ve HSV kurallarının ikisinin de onayıyla
   veriliyor. Ten pikselleri yeşile boyanır.

```bash
python haftalik1_webcam.py                    # web kamerası, q ile çıkış
python haftalik1_webcam.py --video test.mp4   # bir video dosyasıyla
```

**Test:** Web kamerası olmadan doğrulamak için sabit bir arka plan üzerinde yüzün soldan sağa kaydığı
60 karelik sentetik bir video üretildi. Kare 5 ve 55 hareketsiz (ROI yok), kare 20 ve 35 hareketli.
Hareket olan 41 karede ROI bulundu.

![](outputs/haftalik1_sentetik_test.png)

ROI hem yüzün yeni hem eski konumunu kapsıyor, çünkü ardışık kare farkı ikisinde de değişim görüyor.
Kahve fincanının turuncu kenarındaki küçük yanlış tespitler, ten kurallarının turuncu-kahverengi
tonlara olan hassasiyetinden geliyor.

## Haftalık 2 – Kırmızı çemberli trafik işaretleri

Veri: [Traffic Signs Dataset (Germany/UK/USA)](https://www.kaggle.com/datasets/tabishalam0/traffic-signs-dataset-germany-uk-usa),
2614 görüntü, 17 sınıf × 3 ülke. Veri seti repoya eklenmedi.
`python haftalik2_trafik_isaretleri.py --veri <dataset klasörü>` ile çalışır.

**Yöntem** ([haftalik2_trafik_isaretleri.py](haftalik2_trafik_isaretleri.py)):
1. Kırmızı maske dört renk uzayında ayrı ayrı çıkarıldı:
   - RGB: R > 100 ve R, G ile B'nin 1.6 katından büyük.
   - HSV: H ≤ 10 ya da ≥ 165, S ≥ 90, V ≥ 60.
   - Lab: a\* ≥ 27.
   - YCrCb: Cr ≥ 160.
2. Maske kapanış işlemiyle temizlenip yumuşatıldı. **Hough çember dönüşümü** aday çemberleri buldu.
3. **Doğrulama:** adayın çevresi 90 noktadan örneklendi; en az %55'i kırmızıysa kabul edildi.

**Etiketler:** Sınıf ve ülkeye göre "kırmızı çember içerir" kabul edildi:
- Almanya ve İngiltere: hız limitleri, girilmez, park yasağı, U dönüşü yasağı.
- ABD: girilmez, park yasağı, U dönüşü yasağı. ABD hız limitleri beyaz dikdörtgen olduğu için çembersiz sayıldı.

Veri seti internetten toplanmış ve gürültülü: sınıf klasörlerinde başka işaretler, birden fazla
işaret içeren kolajlar ve logolar var. Sonuçlar bu gürültüyü de içeriyor.

| Renk uzayı | Kesinlik | Duyarlılık | F1 | Doğruluk | ms/görüntü |
|---|---|---|---|---|---|
| RGB | 0.533 | 0.632 | 0.578 | 0.708 | 0.58 |
| **HSV** | **0.554** | 0.637 | **0.592** | **0.723** | **0.49** |
| Lab | 0.523 | 0.640 | 0.576 | 0.702 | 0.53 |
| YCrCb | 0.445 | 0.638 | 0.525 | 0.635 | 0.53 |

Sınıf/ülke bazında tüm oranlar: [outputs/haftalik2_trafik_sonuclar.txt](outputs/haftalik2_trafik_sonuclar.txt)

![](outputs/haftalik2_ornekler.png)

(HSV, her örnekte solda bulunan çemberler, sağda kırmızı maske. Yeşil çerçeve: beklenen sonuçla
uyumlu, kırmızı çerçeve: uyumsuz.)

**Yorum:**
- **HSV en iyi sonucu veriyor.** Kırmızı tek bir ton aralığıyla tarif edilebiliyor ve gölgedeki koyu
  kırmızı (düşük V) ile güneşteki açık kırmızı aynı tonda kalıyor. YCrCb en kötüsü: Cr ekseni
  turuncu ve pembe tonları da kırmızıyla karıştırıyor.
- **Kırmızı çemberli sınıflarda tespit oranı %44–86.** En yüksek oran ABD "girilmez" işaretinde (%86).
  Kaçırmaların başlıca nedenleri:
  - İşaretin çok küçük olması (Hough'un en küçük yarıçapı 12 piksel).
  - Eğik çekim yüzünden çemberin elips görünmesi.
  - Soluk veya yansımalı boyalar.
  - Klasördeki görüntülerin bir kısmının aslında farklı işaret olması.
- **En büyük yanlış alarm kaynağı "dur" işareti (%68–76).** Kırmızı, dolgun bir sekizgen ve Hough onu
  çember sanıyor. İkinci kaynak yol çalışması üçgenleri (%38–57); kırmızı çerçeveli üçgenin içine de
  bir çember sığabiliyor.
  - Bunu düzeltmek için merkezden 32 ışın gönderip kırmızı bölgenin dış sınırının ne kadar dairesel
    olduğunu ölçen bir şekil kontrolü denendi. Dur işareti yanlış alarmları %73'ten %25'e indi.
  - Ama kırmızı halkalı işaretlerin içindeki beyaz alan ve çevredeki diğer kırmızı nesneler ölçümü
    bozduğu için duyarlılık %64'ten %14'e düştü. Bu yüzden son sürüme eklenmedi.
  - Sekizgeni çemberden güvenilir biçimde ayırmak için kontur tabanlı köşe sayımı ya da öğrenilmiş
    bir sınıflandırıcı gerekir.
- Renk ve Hough birleşimi, işaret aday bölgelerini hızlı bulan iyi bir **ilk aşama** (görüntü
  başına 0.5 ms). Gerçek bir sistemde bu adayların bir sınıflandırıcıyla doğrulanması gerekir.
