# Hafta 13 – Öznitelik Vektörü Oluşturma

| Madde | Dosya |
|---|---|
| 1 – ROI'nin renk histogramından öznitelik vektörü | [madde1_renk_vektoru.py](madde1_renk_vektoru.py) |
| 2 – LBP, HOG ve diğer öznitelik vektörleri | [madde2_diger_vektorler.py](madde2_diger_vektorler.py) |
| 3 – İki vektörün yakınlık ölçütü | [madde3_yakinlik.py](madde3_yakinlik.py) |
| Ortak fonksiyonlar | [oznitelik.py](oznitelik.py), bölgeler: [roiler.py](roiler.py) |

Görüntüler: `resimler/renkli.png` (scikit-image astronot fotoğrafı) ve `resimler/caltech/`
(Caltech-101'in 5 sınıfından üçer resim). Betikler bu klasörün içinden çalıştırılır.

Her ROI önce **128×128**'e getiriliyor. Böylece ROI'nin boyutu ne olursa olsun vektörün uzunluğu
aynı kalıyor ve iki vektör eleman eleman karşılaştırılabiliyor.

## Madde 1 – Renk histogramı vektörü

![](outputs/madde1_renk_vektoru.png)

- ROI HSV'ye çevriliyor ve 2×2 bölgeye ayrılıyor.
- Her bölgede H için 16, S için 8, V için 8 selelik histogram çıkarılıyor.
- Her histogram toplamına bölünüyor (L1) ve hepsi uç uca ekleniyor: 4 × 32 = **128 boyut**.

Histogram fonksiyonu kendi yazdığım kod. Tanımı piksel piksel uygulayan döngüyle ve `cv2.calcHist`
ile birebir aynı sonucu veriyor (fark 0).

**Neden 2×2 bölge?** Tek histogram renklerin nerede olduğunu bilmez. Bölgelere ayırınca "saç üstte,
koyu yaka altta" gibi kaba bir konum bilgisi de vektöre giriyor.

## Madde 2 – LBP, HOG ve diğerleri

![](outputs/madde2_vektorler.png)

| Öznitelik | Nasıl vektör oluyor | Boyut |
|---|---|---|
| LBP | 4×4 bölgenin her birinde 59 selelik uniform LBP histogramı | 944 |
| HOG | 16×16 hücre, 9 yön, 2×2 hücrelik bloklar, L2-Hys | 1764 |
| Renk momentleri | B, G, R için ortalama, standart sapma, çarpıklık | 9 |
| Hu momentleri | 7 moment, log ölçeğinde | 7 |
| **Birleşik** | renk + LBP + HOG | **2836** |

- HOG'u kendim yazdım; aynı parametreli scikit-image HOG'u ile en büyük fark 2.5·10⁻⁷.
- Renk ve Hu momentleri kısa birer özet olarak hesaplandı, birleşik vektöre katılmadı.

**Birleştirmeden önce normalizasyon şart.** Vektörler olduğu gibi uç uca eklenseydi yüz ROI'sinde kare
toplamının %90.4'ü HOG'dan, %7.8'i renkten, %1.8'i LBP'den gelirdi. Yani uzaklığı neredeyse tek başına
HOG belirlerdi. Her grup ayrı ayrı L2 ile birim uzunluğa getirilince üçünün payı eşitleniyor.

## Madde 3 – Yakınlık ölçütü

Ana ölçüt, Öklid uzaklığının 0–1 arası bir benzerliğe çevrilmiş hali:

`yakınlık(a, b) = 1 / (1 + √Σ(aᵢ − bᵢ)²)`  → 1 = aynı vektör

Karşılaştırma için kosinüs, ki-kare ve histogram kesişimi de yazıldı. Öklid, ki-kare ve kesişim
OpenCV'nin fonksiyonlarıyla, kosinüs NumPy hesabıyla aynı sonucu veriyor.

### Aynı bölge mi, farklı bölge mi?

![](outputs/madde3_roi_yakinlik.png)

| Yüz ROI'si ile | Renk | LBP | HOG | Birleşik |
|---|---|---|---|---|
| 10 piksel kaymış | 0.883 | 0.715 | 0.634 | 0.583 |
| %20 geniş ROI | 0.831 | 0.705 | 0.655 | 0.587 |
| 15° dönmüş | 0.887 | 0.673 | 0.602 | 0.546 |
| Parlaklık ×0.7 | 0.705 | 0.878 | 0.940 | 0.692 |
| Gürültü σ=15 | 0.788 | 0.558 | 0.805 | 0.535 |
| **Farklı: bayrak** | 0.482 | 0.508 | 0.498 | 0.362 |
| **Farklı: giysi** | 0.508 | 0.515 | 0.483 | 0.367 |

- Bütün özniteliklerde yüzün değişmiş halleri, farklı bölgelerden daha yakın çıkıyor.
- Öznitelikler birbirini tamamlıyor: **renk** kayma ve dönmeye dayanıklı ama parlaklık değişiminden
  etkileniyor. **HOG** ve **LBP** parlaklığa dayanıklı ama kayma ve dönmeden etkileniyor.
- **LBP gürültüye en hassas olan** (0.558, farklı bölgelere çok yakın): komşu ile merkez arasındaki küçük
  farkların işareti gürültüyle kolayca değişiyor.
- Birleşik vektörde değerler genel olarak daha düşük, çünkü üç grubun uzaklığı toplanıyor. Bu yüzden
  yakınlık değerleri yalnızca aynı tür vektörler arasında karşılaştırılmalı.

### Aynı sınıfın resimlerini bulabiliyor mu?

15 resimde, en yakın komşusu kendi sınıfından olan resim sayısı:

| | Öklid | Kosinüs | Ki-kare | Kesişim |
|---|---|---|---|---|
| Renk | 7 | 7 | 7 | 8 |
| LBP | 9 | 9 | 8 | 7 |
| HOG | 10 | 10 | 8 | 6 |
| Birleşik | **10** | **10** | 9 | 8 |

![](outputs/madde3_yakinlik_matrisi.png)

- Birleşik vektörde ortalama yakınlık aynı sınıfta 0.457, farklı sınıflarda 0.399. Ayrım var ama küçük:
  aynı sınıftaki iki resim, aynı bölgenin iki hali kadar benzemiyor.
- Birim uzunluktaki vektörlerde Öklid ve kosinüs aynı sıralamayı verir (d² = 2 − 2·cos), bu yüzden iki
  sütun aynı.
- 15 resim ölçütleri sıralamak için az; bu tablo yalnızca bir ön deneme. Asıl karşılaştırma
  [Hafta 14](../hafta14-nesne-siniflandirma)'te 491 resimle yapıldı.
