# Hafta 11 – Öznitelik Çıkarma

Test görüntüleri: `resimler/gri.png` ve `resimler/renkli.png` (scikit-image astronot fotoğrafı, 1024x768).

| Madde | Dosya |
|---|---|
| 1 – n×n komşulukta 8 selelik histogramın modu, ×32 | [madde1_histogram_modu.py](madde1_histogram_modu.py) |
| 2 – LBP | [madde2_3_lbp_hog.py](madde2_3_lbp_hog.py) |
| 3 – HOG | [madde2_3_lbp_hog.py](madde2_3_lbp_hog.py) |
| 4 – SIFT | [madde4_5_sift_orb.py](madde4_5_sift_orb.py) |
| 5 – ORB | [madde4_5_sift_orb.py](madde4_5_sift_orb.py) |
| 6 – FAST, BRIEF, ORB, HOG, SIFT, LBP, renk histogramı raporu | **[madde6_rapor.md](madde6_rapor.md)**, ölçümler: [madde6_karsilastirma.py](madde6_karsilastirma.py) |

---

## Madde 1 – Komşuluk histogramının modu

Her pikselin n×n komşuluğundaki parlaklıklar 8 seleye (her biri 32 seviye) ayrılıyor. Piksel, en
çok değeri olan selenin numarasıyla (0–7) değiştiriliyor. Çıktı 32 ile çarpılıp kaydediliyor (0–224).

Hızlı gerçekleme:
1. Her sele için "bu pikselin selesi b mi" maskesi oluşturuluyor.
2. Maskenin n×n pencere toplamı (kutu filtresi, normalize edilmeden) o selenin komşuluktaki
   sayısını veriyor.
3. 8 sayım haritasında en büyüğü seçiliyor.

Sonuç, tanımı piksel piksel uygulayan döngüyle birebir aynı (n = 3 ve 7'de doğrulandı). Süre her
n için yaklaşık 20 ms.

![](outputs/madde1_karsilastirma.png)

**Gözlem:**
- Sadece 8 seleye nicemleme yumuşak geçişlerde kontur çizgileri (banding) bırakıyor.
- Histogram modu bu çizgileri temizliyor: her piksel komşuluğunun baskın parlaklık sınıfını alıyor.
  Bu, doğrusal olmayan bir yumuşatma ve **mod filtresi** gibi davranıyor.
- n büyüdükçe görüntü, düz renkli bölgelerden oluşan "posterleşmiş" bir haritaya dönüşüyor.
  - Küçük ayrıntılar (göz, ağız, rozet yazısı) kayboluyor.
  - Bölge sınırları ise keskin kalıyor; ortalama filtresi gibi bulanıklaşmıyor.
  - 31×31'de yüz ve giysi birkaç büyük bölgeye indirgeniyor.
- Bu yöntem bölge tabanlı segmentasyonun ve doku sınıflamanın basit bir ön adımı olarak kullanılabilir.

Çıktılar: `outputs/madde1_mod_n3.png`, `_n7`, `_n15`, `_n31`.

## Madde 2 – LBP

Kendi 3×3 LBP gerçeklemem:
- Her pikselin 8 komşusu merkezle karşılaştırılıyor. Komşu ≥ merkez ise o bit 1 oluyor.
- Bitler sol üstten saat yönünde dizilip 0–255 arasında bir kod oluşturuyor.
- Vektörel kod, piksel piksel döngüyle birebir aynı sonucu veriyor.

Karşılaştırma için scikit-image ile **uniform LBP** de çıkarıldı (P=8, R=1, 10 desen).

![](outputs/madde2_lbp_karsilastirma.png)

- **LBP görüntüsü** parlaklığı değil yerel **dokuyu** gösteriyor:
  - Düz bölgelerde (arka plan, kask) kodlar gürültü gibi dağınık.
  - Saç ve giysi kumaşı gibi dokulu bölgelerde belirgin desenler var.
  - Kenarlar boyunca tutarlı kodlar oluşuyor.
- **Öznitelik vektörü** kod histogramı: 256 sele, uniform sürümde 10 sele.
- Uniform LBP'de en sık kodlar düz bölgeler (tüm bitler 1) ve kenarlardır.
- scikit-image'in `default` LBP'si komşuları çember üzerinden örnekler ve çapraz komşuları
  interpolasyonla hesaplar; bu yüzden 3×3 kare LBP'den biraz farklıdır.

## Madde 3 – HOG

scikit-image `hog`: 16×16 piksellik hücreler, 9 yön, 2×2 hücreli bloklar, L2-Hys normalizasyonu.
1024×768 görüntüde 64×48 hücre, 63×47 = 2961 blok × 4 hücre × 9 yön = **106 596 boyutlu** vektör.

![](outputs/madde3_hog_karsilastirma.png)

Görselleştirmede her hücrede, baskın gradyan yönüne **dik** çizgiler (yani kenar doğrultusu) çiziliyor.
Çizgi parlaklığı o yöndeki gradyan büyüklüğü. Kask, omuz hattı ve bayrak çizgileri belirgin; düz arka
plan hücreleri boş. HOG nesnenin **şeklini ve siluetini** tarif ediyor, rengini ve dokusunu değil.

(OpenCV 5'te `HOGDescriptor` kaldırıldığı için HOG scikit-image ile hesaplandı.)

## Madde 4 – SIFT

![](outputs/madde4_sift.png)

1000 anahtar nokta, her biri **128 boyutlu float** tanımlayıcı, 26 ms. Zengin çizimde dairenin
büyüklüğü noktanın **ölçeğini**, içindeki çizgi baskın **yönünü** gösteriyor. Noktalar dokulu ve köşeli
bölgelerde (yüz, rozet, bayrak yıldızları, kask kenarı) toplanmış. Düz bölgelerde nokta yok.

**Değişmezlik testi:** Görüntü 30° döndürülüp 0.7 ölçeğe küçültüldü, parlaklığı değiştirildi.
630 eşleşmeden 615'i doğru (**%97.6**).

![](outputs/madde4_sift_eslestirme.png)

## Madde 5 – ORB

![](outputs/madde5_orb.png)

1000 anahtar nokta, her biri **256 bitlik ikili** tanımlayıcı (32 bayt), **5.4 ms** (SIFT'ten 5 kat
hızlı). ORB noktaları köşelerde yoğunlaşıyor (FAST tabanlı) ve görüntünün dokulu bölgelerinde
kümeleniyor. Daireler piramit katmanlarına göre farklı ölçeklerde.

**Değişmezlik testi** (aynı dönüşüm): 437 eşleşmeden 415'i doğru (**%95.0**). SIFT'e çok yakın oran,
ama daha az eşleşme.

![](outputs/madde5_orb_eslestirme.png)

## Madde 6 – Karşılaştırma raporu

[madde6_rapor.md](madde6_rapor.md): yedi yöntem beş dönüşüm altında (döndürme, ölçek, parlaklık,
gürültü, bulanıklık) ölçüldü. Avantaj ve dezavantajlar bu ölçümlere dayanılarak yazıldı. Öne çıkan
sonuçlar:

- **BRIEF:** 30° döndürmede eşleşmelerin yalnız %11'i doğru. **ORB** aynı testte %94; aradaki fark
  ORB'nin yön düzeltmesinden geliyor.
- **HOG:** Döndürme ve ölçek değişmezliği yok (korelasyon 0.01 ve 0.09). Işığa ve gürültüye ise dayanıklı.
- **LBP histogramı:** Gürültüde bozuluyor (−0.27) ve tamamen farklı bir sahneyi bile neredeyse aynı
  buluyor (0.957).
- **Renk histogramı:** Döndürmeye dayanıklı (0.87), ışığa dayanıksız (0.39).
