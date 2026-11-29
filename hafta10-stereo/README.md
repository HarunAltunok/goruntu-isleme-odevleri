# Hafta 10 – Stereo Eşleştirme

Veri: [Middlebury Tsukuba](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/tsukuba.zip),
**1. görüntü = sol, 3. görüntü = sağ** (`resimler/sol_1.png`, `resimler/sag_3.png`, 384x288).

| Madde | Dosya |
|---|---|
| 1 – OpenCV StereoBM ve StereoSGBM | [madde1_opencv.py](madde1_opencv.py) |
| 2 – Kendi blok eşleştirmem | [stereo.py](stereo.py) (`blok_eslestirme`), [madde2_3_blok_eslestirme.py](madde2_3_blok_eslestirme.py) |
| 3 – SAD, SSD, ZNCC karşılaştırması | [madde2_3_blok_eslestirme.py](madde2_3_blok_eslestirme.py) |
| 4 – Kendi SGBM gerçeklemem | [stereo.py](stereo.py) (`sgbm`), [madde4_sgbm.py](madde4_sgbm.py) |
| Ev ödevi – Seyrek (kenar tabanlı) stereo | [odev_seyrek_stereo.py](odev_seyrek_stereo.py) |

**Doğruluk ölçümü:** Veri setindeki gerçek fark haritası (`truedisp.row3.col3`) 3. görüntüye
hizalı ve 3.–4. kamera arasındaki fark ×16 olarak kaydedilmiş. 1. ile 3. kamera arasındaki
mesafe bunun 2 katı olduğu için gerçek fark = `truedisp / 8` (10–28 piksel). Görselleştirmeler
ödevdeki gibi sol görüntüye göre yapıldı. Gerçek değerle sayısal kıyas için ise görüntüler yatay
çevrilip yer değiştirilerek (`sag_referansli`) fark haritası 3. görüntüye hizalı hesaplandı.
**Hatalı piksel:** |tahmin − gerçek| > 1 piksel. Değer üretilemeyen pikseller de hatalı sayıldı.

---

## Madde 1 – OpenCV StereoBM ve StereoSGBM

![](outputs/madde1_karsilastirma.png)

| Yöntem | Süre | Hatalı % | Kapsama % | Bulunan piksellerde hatalı % |
|---|---|---|---|---|
| StereoBM (9x9) | 2.8 ms | 29.8 | 80.3 | 12.5 |
| StereoSGBM (5x5, P1=200, P2=800) | 7.5 ms | 15.0 | 92.5 | 8.1 |

**Renklerin anlamı:** Renk, pikselin sol ve sağ görüntü arasındaki yatay kaymasını (fark, disparity)
gösteriyor. Kırmızı ve sarı büyük fark, yani kameraya **yakın** nesneler (lamba ~28 piksel, heykel
başı ~20 piksel). Mavi küçük fark, yani **uzak** nesneler (arka plan ~10 piksel). Siyah bölgeler
değer üretilemeyen pikseller:
- Görüntünün sol şeridi: sol görüntüdeki bu pikseller sağ görüntüde kadraj dışında kalıyor.
- Dokusuz alanlar: blokların birbirine benzediği yerler.
- Örtülme (occlusion) bölgeleri: nesne kenarlarının arkasında kalan, yalnızca bir kameranın gördüğü alanlar.

**Gerçek bir derinlik ölçümü mü?** Hayır, doğrudan değil. Derinlik farka ters orantılı:
`Z = f · B / d` (f: odak uzaklığı, B: iki kamera arası mesafe). Fark haritası bu yüzden yalnızca
**göreceli** derinlik sırası veriyor: hangi nesne daha yakın, hangisi daha uzak. Metre cinsinden
derinlik için kalibrasyon (f ve B) gerekli; Tsukuba verisiyle bu değerler gelmiyor. Ayrıca fark tam
sayı adımlarla ölçüldüğü için derinlik çözünürlüğü uzakta hızla bozuluyor. `Z ∝ 1/d` olduğundan,
10 piksellik farkta 1 piksel hata derinliği %10 değiştirirken 28 pikselde yalnızca %3.6 değiştiriyor.

## Madde 2-3 – Kendi blok eşleştirmem ve SAD / SSD / ZNCC

Kendi `blok_eslestirme(sol, sag, maliyet_fonksiyonu, blok)` fonksiyonum:
1. Her aday fark `d` (0..31) için sağ görüntü `d` piksel kaydırılır.
2. Her piksel için blok maliyeti, **integral görüntü** ile hesaplanır. Böylece her blok toplamı
   blok boyutundan bağımsız 4 okumayla bulunur.
3. Maliyet hacminde her piksel için en küçük maliyetli `d` seçilir (winner-takes-all).

Maliyet fonksiyonları aynı imzaya sahip: `(sol, kaydırılmış_sağ, blok) → maliyet`. Fonksiyonun
kendisi parametre olarak veriliyor; bu, C++'taki fonksiyon pointer'ının Python karşılığı.

![](outputs/madde2_3_karsilastirma.png)

| Maliyet | Formül | Süre | Hatalı % | Ort. hata | Hatalı %, sağ görüntü ×1.2 + 25 |
|---|---|---|---|---|---|
| SAD | Σ \|L − R\| | 34 ms | **21.3** | 1.57 | 83.9 |
| SSD | Σ (L − R)² | 32 ms | 22.9 | 1.72 | 76.5 |
| ZNCC | Σ (L−μL)(R−μR) / (σL σR) | 143 ms | 22.2 | 1.82 | **24.7** |

Son sütunda sağ kameranın pozlaması farklıymış gibi parlaklık değiştirildi (kazanç 1.2, ofset +25).

| | Avantaj | Dezavantaj |
|---|---|---|
| **SAD** | En basit ve en hızlı (yalnız çıkarma ve mutlak değer). Aykırı piksellere SSD'den daha az duyarlı. Donanımda (FPGA, SIMD) kolay. | Parlaklık ve kontrast farkına dayanıksız: hatalı oran %21'den %84'e çıktı. |
| **SSD** | Matematiksel olarak türevlenebilir; Gauss gürültüsü altında en olası eşleşmeyi verir. Hız SAD ile aynı. | Kare alma büyük farkları, yani aykırı değerleri ve örtülme kenarlarını aşırı cezalandırır; burada SAD'dan biraz kötü. Parlaklık farkına yine dayanıksız. |
| **ZNCC** | Ortalama çıkarılıp standart sapmaya bölündüğü için **doğrusal parlaklık ve kontrast değişimine karşı değişmez** (%24.7'de kaldı). Sonuç [−1, 1] aralığında olduğundan eşiklenmesi kolay. | Yaklaşık 4 kat yavaş (5 ayrı pencere toplamı, karekök, bölme). Dokusuz bölgelerde σ ≈ 0 olduğundan kararsız. |

**Blok boyutunun etkisi (SAD):** 3x3 %38.5 → 5x5 %28.5 → 9x9 %21.3 → 15x15 %18.6 → 21x21 %18.7.
Küçük blok gürültüye ve dokusuz alanlara dayanıksız. Büyük blok bunları düzeltiyor ama nesne
kenarlarını şişiriyor (ön plan, arka plana taşıyor). 15x15'ten sonra kazanç kalmıyor.

## Madde 4 – Kendi SGBM gerçeklemem

[stereo.py](stereo.py) içindeki `sgbm` fonksiyonu Hirschmüller'in (2008) yöntemini uygular:

1. **Piksel maliyeti** `C(p, d)`: 5x5 bloğun ortalama mutlak farkı.
2. **8 yönde yol maliyeti** (yatay, dikey, iki çapraz; her biri iki yönde):

   `L_r(p,d) = C(p,d) + min( L_r(p−r,d), L_r(p−r,d±1) + P1, min_k L_r(p−r,k) + P2 ) − min_k L_r(p−r,k)`

3. **Toplam** `S(p,d) = Σ_r L_r(p,d)` ve her piksel için `argmin_d S`.

![](outputs/madde4_sgbm.png)

| P1 | P2 | Hatalı % | Ort. hata |
|---|---|---|---|
| 0 | 0 | 28.5 (= 5x5 blok eşleştirme) | 1.99 |
| 2 | 8 | 14.4 | 1.18 |
| **8** | **32** | **11.1** | 0.99 |
| 8 | 96 | 11.9 | 0.92 |
| 8 | 256 | 13.4 | 0.95 |
| 32 | 512 | 17.3 | 1.13 |

Yön sayısı (P1=8, P2=32): 1 yön %18.4, 4 yön %11.6, 8 yön %11.1. Süre 0.16 s.
Karşılaştırma için OpenCV StereoSGBM %15.0 hatalı. Ama OpenCV emin olmadığı pikselleri boş bıraktığı
için kapsaması %92.5; kendi SGBM'im her piksele değer veriyor.

**Yumuşak geçiş (smoothness) parametreleri ne işe yarar?**

Blok eşleştirme her pikselin farkını komşularından bağımsız seçer. Dokusuz alanlarda ve tekrarlı
desenlerde birçok fark neredeyse aynı maliyeti verir ve sonuç gürültülü olur (P1=P2=0 haritası).
SGBM'deki ceza terimleri, "komşu pikseller genellikle aynı derinliktedir" varsayımını maliyete ekler:

- **P1:** Komşu pikselin farkından **1 piksel** sapmanın cezası. Eğimli yüzeylerin (masa, zemin)
  farkı yavaş yavaş değişir. Küçük P1 bu değişime izin verir.
- **P2:** **Birden fazla** piksel sıçramanın cezası. Gerçek sıçramalar yalnızca nesne sınırlarında
  olur. P2 büyüdükçe gürültülü sıçramalar bastırılır, harita düzleşir.
- P2 çok büyük olursa gerçek sınırlar da cezalandırılır. Lambanın ince kolu ve kamera ayağı gibi
  dar yapılar arka plana karışır (P2=512'de %17.3). İyi değer, gürültüyü bastıracak kadar büyük,
  ince yapıları koruyacak kadar küçük olmalı; burada P1=8, P2=32 (gri seviye birimiyle).
- Tek yön (soldan sağa) yatay çizgiler halinde "sürüklenme" hataları yapar. Birden fazla yön
  toplanınca her piksel farklı yönlerden gelen kanıtları birleştirir. Bu, global optimizasyonun
  hızlı bir yaklaşımıdır ("semi-global" adı buradan gelir).

---

## Ev ödevi – Seyrek (kenar tabanlı) stereo

Sağ görüntüde Canny ile kenarlar bulundu (11 882 piksel, görüntünün %10.7'si). Fark yalnızca bu
pikseller için hesaplandı: her kenar pikseli için 32 aday blok doğrudan karşılaştırıldı.
Görüntüler zaten rektifiye olduğu için arama yalnızca aynı satırda yapılıyor.

![](outputs/odev_seyrek_stereo.png)

| Yöntem | Süre | Kenar piksellerinde hatalı % | Kapsama |
|---|---|---|---|
| **Seyrek** (yalnız kenarlar, doğrudan blok karşılaştırma) | **52 ms** | 22.4 | %11.3 |
| Yoğun, aynı doğrudan kod tüm piksellerde | 486 ms | 22.4 | %100 |
| Yoğun BM (integral görüntü ile) | 36 ms | 22.4 | %100 |
| Yoğun SGBM (kendi) | 150 ms | **13.3** | %100 |

**Hız:**
- Aynı algoritma için seyrek yöntem **9.3 kat hızlı**. Bu oran kabaca kenar piksellerinin oranıyla
  (%10.7) uyumlu: iş, hesaplanan piksel sayısıyla orantılı.
- Ama integral görüntülü yoğun BM, seyrek yöntemden daha hızlı. İntegral görüntü her blok toplamını
  4 işlemle bulurken seyrek yöntem her blok için 81 piksel topluyor. Yani seyreklikten gelen 10
  katlık kazanç, blok başına 20 katlık ek maliyetle yeniden kaybediliyor.
- Seyrek yöntemin gerçek avantajı:
  1. Pahalı benzerlik ölçülerinde (ZNCC, census) ortaya çıkar; bunlar integral görüntüye uygun değildir.
  2. Bellek açısından avantajlıdır: tüm maliyet hacmi tutulmaz.
  3. Gömülü sistemlerde ve gerçek zamanlı uygulamalarda işe yarar; yalnızca birkaç bin noktanın
     derinliği yeterliyse (görsel odometri, SLAM) tercih edilir.

**Doğruluk:**
- Kenar piksellerinde seyrek ve yoğun BM birebir aynı sonucu veriyor, çünkü aynı hesap yapılıyor.
- Kenarlar dokulu bölgeler olduğu için eşleşme orada genellikle güvenilir sanılır. Ama Tsukuba'daki
  kenarların önemli kısmı **nesne sınırları**. Orada blok yarı ön plan, yarı arka plan içeriyor ve
  bir kısmı diğer kamerada örtülü. Bu yüzden kenarlardaki hata (%22.4), tüm görüntüdeki hatayla
  (%21.3) aynı seviyede.
- Yoğun SGBM kenarlarda bile çok daha iyi (%13.3), çünkü komşuluk bilgisini kullanıyor.
- Seyrek yöntem yüzeylerin içini hiç doldurmuyor (kapsama %11).

**Sonuç:** Seyrek stereo, az sayıda güvenilir noktanın yettiği ve hesap gücünün kısıtlı olduğu
durumlar için uygun. Tam bir derinlik haritası gerektiğinde yoğun yöntemler, özellikle SGBM, gerekli.
