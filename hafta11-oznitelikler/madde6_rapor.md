# Madde 6 – FAST, BRIEF, ORB, HOG, SIFT, LBP ve Renk Histogramı: Avantaj ve Dezavantajlar

Bu rapordaki sayılar [madde6_karsilastirma.py](madde6_karsilastirma.py) ile aynı görüntü
(1024x768) üzerinde, beş dönüşüm altında ölçüldü. Ham çıktı:
[outputs/madde6_olcumler.txt](outputs/madde6_olcumler.txt).

- **Yerel yöntemler** (FAST, BRIEF, ORB, SIFT): Dönüşüm bilindiği için her eşleşmenin doğru olup
  olmadığı ölçüldü (3 piksel tolerans, Lowe oran testi 0.75). FAST yalnızca bir dedektör olduğu için
  onun için tekrarlanabilirlik ölçüldü: orijinaldeki köşelerin dönüşümden sonra da bulunma oranı.
- **Global yöntemler** (HOG, LBP histogramı, renk histogramı): Orijinal ile dönüştürülmüş görüntünün
  vektörleri arasındaki korelasyon ölçüldü (1 = aynı). Ayırt edicilik için tamamen farklı bir
  sahneyle (kahve fincanı) korelasyon da verildi.

## Ölçümler

**Yerel yöntemler** (doğru eşleşme sayısı / doğru eşleşme oranı):

| Dönüşüm | FAST tekrarlanabilirlik | SIFT | ORB | BRIEF (FAST+BRIEF) |
|---|---|---|---|---|
| Döndürme 30° | %82 | 633 / %97 | 580 / %94 | **2 / %11** |
| Ölçek 0.6 | %91 | 521 / %97 | 361 / %98 | 24 / %73 |
| Parlaklık ×0.6+60 | %43 | 953 / %100 | 936 / %100 | 373 / %88 |
| Gauss gürültü σ=20 | %64 | 541 / %96 | 716 / %98 | 493 / %94 |
| Bulanıklık 7x7 | %15 | 418 / %96 | 483 / %95 | 110 / %63 |

**Global yöntemler** (orijinalle korelasyon):

| Dönüşüm | HOG | LBP (uniform hist.) | Renk hist. (HSV 8×8×8) |
|---|---|---|---|
| Döndürme 30° | **0.014** | 0.879 | 0.873 |
| Ölçek 0.6 | 0.093 | 0.459 | 0.598 |
| Parlaklık ×0.6+60 | 0.993 | 0.948 | **0.391** |
| Gauss gürültü σ=20 | 0.922 | **−0.271** | 0.459 |
| Bulanıklık 7x7 | 0.967 | 0.982 | 0.998 |
| *Farklı sahne* | −0.052 | **0.957** | 0.201 |

**Süre ve boyut:**

| Yöntem | Süre (1024x768) | Çıktı |
|---|---|---|
| FAST | 0.4 ms | yalnız nokta, tanımlayıcı yok |
| ORB | 5.3 ms | 1000 nokta × 256 bit |
| BRIEF (FAST ile) | 9.4 ms* | 912 nokta × 256 bit |
| SIFT | 27.1 ms | 1000 nokta × 128 float (512 bayt) |
| HOG | 2.3 ms | 5940 boyut (256x192'ye küçültülmüş görüntü) |
| LBP histogramı | 17.7 ms* | 10 boyut |
| Renk histogramı | 0.8 ms | 512 boyut |

\* BRIEF ve LBP, OpenCV yerine scikit-image (Python) ile hesaplandı; C++ gerçeklemelerinde çok daha hızlıdırlar.

---

## FAST (Features from Accelerated Segment Test)

Bir pikselin çevresindeki 16 piksellik çemberde, ardışık en az 9 pikselin merkezden belirgin biçimde
açık ya da koyu olup olmadığına bakan bir **köşe dedektörü**.

- **Avantajları:** Çok hızlı (0.4 ms; ölçülen en hızlı yöntem). Gerçek zamanlı sistemler (SLAM,
  görsel odometri) için uygun. Basit karşılaştırmalarla çalışıyor. Döndürmeye ve ölçeğe karşı
  tekrarlanabilirliği iyi (%82 ve %91).
- **Dezavantajları:** Sadece nokta buluyor, **tanımlayıcı üretmiyor**; eşleştirme için BRIEF gibi bir
  tanımlayıcıyla birlikte kullanılması gerekiyor. Ölçek uzayı yok. Köşe yanıtı keskin geçişlere
  dayandığı için **bulanıklığa çok duyarlı**: bulanıklıkta köşelerin yalnız %15'i tekrar bulundu.
  Parlaklık değişiminde sabit eşik yüzünden zayıf köşeler kayboluyor (%43).

## BRIEF (Binary Robust Independent Elementary Features)

Nokta etrafındaki yumuşatılmış bir pencerede rastgele seçilmiş 256 piksel çiftinin parlaklıklarını
karşılaştırıp 256 bitlik bir **ikili tanımlayıcı** üretiyor.

- **Avantajları:** Tanımlayıcı küçük (32 bayt) ve Hamming uzaklığıyla (XOR ve bit sayımı) çok hızlı
  eşleşiyor. Parlaklık değişimine dayanıklı (%88), çünkü yalnızca "hangisi daha parlak" sorusuna
  bakıyor. Gürültüye karşı da iyi (%94), çünkü pencere önce yumuşatılıyor.
- **Dezavantajları:** **Döndürmeye dayanıksız.** 30°'de doğru oran %11'e çöktü; piksel çiftlerinin
  konumu görüntüye göre sabit, nesne dönünce aynı çiftler farklı yerlere düşüyor. Ölçek
  değişmezliği de yok (%73). Kendi başına dedektör değil.

## ORB (Oriented FAST and Rotated BRIEF)

FAST + BRIEF'in eksiklerini kapatan birleşim: noktalar görüntü piramidinde (ölçek uzayı) FAST ile
bulunuyor, Harris skoruyla sıralanıyor, her noktanın **yönü** yoğunluk merkezinden (intensity
centroid) hesaplanıyor ve BRIEF çiftleri bu yöne göre **döndürülüyor**.

- **Avantajları:** BRIEF ile aynı dönüşümde doğru oran %11'den **%94'e** çıktı; yön ve ölçek düzeltmesi
  açıkça işe yarıyor. Hızlı (5.3 ms, SIFT'ten 5 kat hızlı). İkili tanımlayıcı olduğu için bellek ve
  eşleştirme maliyeti düşük. Patent sorunu yok, ücretsiz.
- **Dezavantajları:** Ölçek ve döndürmede doğru eşleşme sayısı SIFT'ten az (ölçek 0.6'da 361'e karşı
  521). Ölçek uzayı kaba (piramit katmanları arası 1.2 kat). Dokusu az bölgelerde ve büyük perspektif
  değişimlerinde SIFT kadar güvenilir değil.

## SIFT (Scale-Invariant Feature Transform)

Noktalar Gauss farkı (DoG) ölçek uzayının uç değerlerinde bulunuyor, baskın gradyan yönüne göre
hizalanıyor. Tanımlayıcı, 4x4 alt bölgede 8 yönlü gradyan histogramlarından oluşan 128 boyutlu bir vektör.

- **Avantajları:** Bütün testlerde en tutarlı yöntem: doğru eşleşme oranı her dönüşümde %96–100.
  Ölçek ve döndürmeden bağımsız. Gradyan tabanlı ve normalize edildiği için parlaklık değişimine
  dayanıklı (%100). Bulanıklıkta da en çok doğru eşleşmeyi bulan yöntemlerden.
- **Dezavantajları:** En yavaş yerel yöntem (27 ms). Tanımlayıcı büyük (512 bayt, ORB'nin 16 katı) ve
  float olduğu için eşleştirmesi pahalı (L2 uzaklığı). Büyük veri tabanlarında bellek sorunu yaratıyor.
  Gerçek zamanlı gömülü sistemler için ağır.

## HOG (Histogram of Oriented Gradients)

Görüntü küçük hücrelere bölünüyor, her hücrede gradyan yönlerinin büyüklükle ağırlıklı histogramı
çıkarılıyor. Hücreler bloklar halinde normalize ediliyor. Sonuç, bütün görüntüyü ya da bir pencereyi
tarif eden tek bir uzun vektör.

- **Avantajları:** Şekil ve siluet bilgisini çok iyi taşıyor. Klasik insan tespitinin (HOG + SVM)
  temeli. Blok normalizasyonu sayesinde parlaklık değişimine (0.993), gürültüye (0.922) ve
  bulanıklığa (0.967) dayanıklı. Hesaplaması hızlı (2.3 ms). Farklı sahneleri iyi ayırıyor
  (korelasyon −0.05).
- **Dezavantajları:** **Döndürme ve ölçek değişmezliği yok.** Hücre ızgarası görüntüye sabit olduğu için
  30° dönünce benzerlik 0.014'e, ölçek değişince 0.093'e düştü. Bu yüzden nesne tespitinde çok
  ölçekli kayan pencere gerekiyor; bu da pahalı. Vektör boyu büyük (burada 5940).

## LBP (Local Binary Patterns)

Her piksel 8 komşusuyla karşılaştırılıp 8 bitlik bir desen kodu alıyor. Kodların histogramı dokuyu
tarif ediyor. Uniform LBP, en fazla iki 0/1 geçişi olan desenleri ayrı tutup gerisini tek kutuda
topluyor (10 kutu) ve döndürmeye dayanıklı.

- **Avantajları:** Dokuyu çok kompakt tarif ediyor (10 boyut). Yalnızca "komşu merkezden büyük mü"
  sorusuna baktığı için tekdüze parlaklık değişimine dayanıklı (0.948). Uniform sürüm dönmeye karşı
  dayanıklı (0.879). Bulanıklıkta da kararlı (0.982). Hesaplaması basit; yüz tanıma ve doku
  sınıflandırmada yaygın.
- **Dezavantajları:** **Gürültüye çok duyarlı.** Gürültüde korelasyon −0.27'ye düştü, çünkü komşu ile
  merkez arasındaki küçük farkların işareti gürültüyle rastgele değişiyor ve desen kodları
  bozuluyor. Global histogram uzamsal bilgiyi tamamen atıyor; ölçümde tamamen farklı bir sahneyle
  bile 0.957 benzerlik verdi, yani **ayırt ediciliği düşük**. Bu yüzden pratikte görüntü hücrelere
  bölünüp hücre hücre LBP histogramı çıkarılıyor. Ölçek değişimine dayanıksız (0.459).

## Renk Histogramı

Piksellerin renk dağılımı (burada HSV, 8×8×8 = 512 kutu). Konum bilgisi yok.

- **Avantajları:** En hızlı ve en basit global öznitelik (0.8 ms). Konum bilgisi olmadığı için
  **döndürmeye** (0.873) ve **bulanıklığa** (0.998) dayanıklı; nesnenin görüntüdeki yerinden bağımsız.
  Rengin belirleyici olduğu problemlerde (meyve sınıflama, görüntü arama, renk tabanlı takip) etkili.
- **Dezavantajları:** **Işığa çok duyarlı.** Parlaklık değişiminde benzerlik 0.391'e düştü, çünkü
  V (ve kısmen S) değerleri başka kutulara kayıyor. Gürültü de pikselleri komşu kutulara saçıyor
  (0.459). Şekil ve doku bilgisi yok: aynı renk dağılımına sahip farklı nesneler ayırt edilemiyor.
  Kutu sayısı seçimi kritik; çok kutu gürültüye, az kutu ayırt ediciliğe zarar veriyor.

---

## Özet

| Yöntem | Tür | Döndürme | Ölçek | Işık | Gürültü | Hız | En uygun kullanım |
|---|---|---|---|---|---|---|---|
| FAST | Dedektör | iyi | iyi | orta | orta | ★★★ | Gerçek zamanlı köşe bulma |
| BRIEF | İkili tanımlayıcı | **kötü** | kötü | iyi | iyi | ★★★ | Dönme olmayan hızlı eşleştirme |
| ORB | Dedektör + ikili tanımlayıcı | iyi | iyi | iyi | iyi | ★★★ | Mobil/gerçek zamanlı eşleştirme, SLAM |
| SIFT | Dedektör + float tanımlayıcı | **çok iyi** | **çok iyi** | çok iyi | çok iyi | ★ | Yüksek doğruluk: panorama, 3B geri çatma |
| HOG | Global, şekil | **kötü** | kötü | çok iyi | iyi | ★★★ | Sabit yönlü nesne tespiti (yaya) |
| LBP | Global, doku | iyi (uniform) | kötü | iyi | **kötü** | ★★ | Doku sınıflama, yüz tanıma (hücre bazlı) |
| Renk hist. | Global, renk | çok iyi | orta | **kötü** | orta | ★★★ | Renge dayalı arama / sınıflama |

Ölçümler genel kuralı doğruluyor: değişmezlik (invariance) ile hız arasında bir ödünleşim var. SIFT
her dönüşüme dayanıklı ama en yavaşı. ORB bu dayanıklılığın büyük kısmını 5 kat hızla sunuyor.
Global histogramlar ise neye dayanıklı olduklarını, neyi attıklarıyla belirliyor: renk histogramı
konumu attığı için dönmeye, LBP mutlak parlaklığı attığı için ışığa dayanıklı. Ama bilgi attıkça
ayırt edicilik azalıyor. LBP histogramının farklı bir sahneyi neredeyse aynı bulması bunun örneği.
