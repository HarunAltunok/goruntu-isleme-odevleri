# Hafta 12 – Şablon Eşleştirme (Template Matching)

| Madde | Dosya |
|---|---|
| 1 – Fikstürde tek parça: 6 yöntem + `minMaxLoc` | [madde1_alti_yontem.py](madde1_alti_yontem.py) |
| 2 – Fikstür doluluk kontrolü: eşik + `NMSBoxes`, cep sınıflama | [madde2_doluluk.py](madde2_doluluk.py) |
| 3 – Kendi `my_ssd` ve `my_ncc` fonksiyonlarım | [sablon.py](sablon.py), [madde3_kendi_eslestirme.py](madde3_kendi_eslestirme.py) |
| 4 – Videoda parça sayımı (x = 480 çizgisi) | [madde4_5_konveyor.py](madde4_5_konveyor.py) |
| 5 – Eşik taraması ve şablon seçimi | [madde4_5_konveyor.py](madde4_5_konveyor.py) |

Veri: dersin paylaştığı `template_matching_veri_seti` ([resimler/](resimler/)).

---

## Madde 1 – Altı yöntemle tek parça arama

![](outputs/madde1_alti_yontem.png)

| Yöntem | En iyi konum | Sonuç |
|---|---|---|
| TM_SQDIFF (min) | (66, 396) | doğru – cep (3,0) |
| TM_SQDIFF_NORMED (min) | (66, 396) | doğru – cep (3,0) |
| TM_CCORR (max) | (396, 176) | doğru – cep (1,3), **ama güvenilir değil** |
| TM_CCORR_NORMED (max) | (66, 286) | doğru – cep (2,0) |
| TM_CCOEFF (max) | (176, 176) | doğru – cep (1,1) |
| TM_CCOEFF_NORMED (max) | (66, 396) | doğru – cep (3,0) |

Fikstürde 20 aynı doğru parça olduğu için yöntemlerin farklı cepleri seçmesi hata değil.

**Bu görüntüde hiçbir yöntem yanılmadı, ama TM_CCORR kıl payı doğru.** Normalize edilmemiş
korelasyon `Σ I·T` benzerlikle birlikte **parlaklığı** da ölçüyor. En yüksek skora oranla:

| Konum | TM_CCORR skoru / en yüksek skor |
|---|---|
| Doğru parçalar | 0.997 – 1.000 |
| Ceplerin dışı (boş metal plaka) | **0.978'e kadar** |
| 90° dönük parça, cep (1,2) | 0.941 |
| Boş cepler | 0.63 |

Yani parçasız düz metal, dönük takılmış gerçek parçadan daha yüksek skor alıyor. Skor haritasının
neredeyse tamamen kırmızı olması da bundan. Aydınlatma biraz değişse ya da sahnede parlak bir bölge
olsa TM_CCORR yanılır.

**Diğerleri neden güvenilir?**
- SQDIFF farkın karesini ölçüyor; parçalar şablonla neredeyse aynı olduğu için fark sıfıra yakın.
- CCOEFF ortalamayı çıkararak parlaklık etkisini kaldırıyor.
- `_NORMED` sürümleri yerel enerjiye bölerek parlaklığı normalize ediyor.

Dikkat: SQDIFF yöntemlerinde en iyi eşleşme **en küçük**, diğerlerinde **en büyük** değer.

## Madde 2 – Fikstür doluluk kontrolü

1. TM_CCOEFF_NORMED skor haritasına eşik uygulanıp `cv2.dnn.NMSBoxes` ile tekrar eden kutular eleniyor.
2. Her tespit, merkezinin düştüğü cebe atanıyor.
3. Her cepte şablon 2° adımla bütün açılarda deneniyor; en iyi skor ve açısı alınıyor.

Sınıflama ([sablon.py](sablon.py), `cep_sinifla`):

| Koşul | Karar | Ölçülen değerler |
|---|---|---|
| en iyi NCC < 0.30 | boş | boş cepler en fazla 0.08 |
| en iyi NCC < 0.85 | kusurlu | merkez deliği olmayan parça 0.68 |
| bulunan açı ≥ 4° | ters/eğik | gerçek 6°, 35°, 90° → bulunan 6°, 34°, 90° |
| diğer | doğru | en iyi NCC ≥ 0.93, bulunan açı en fazla 2° |

Doğru cevap dosyasında eğik parçalar `dolu` + `aci_derece` olarak yazılı; bunlar ters/eğik sayıldı.
Eşikler bu iki fikstürün ölçümlerine bakılarak seçildi; başka görüntülerde yeniden kontrol edilmeli.

![](outputs/madde2_doluluk.png)

| | Eşik 0.6 | Eşik 0.8 |
|---|---|---|
| fikstur_A tespit sayısı | 20 | 20 |
| fikstur_B tespit sayısı | 19 | 18 |
| Sınıflama (A ve B) | **24/24, 24/24** | **24/24, 24/24** |
| B'de "tespit = doğru parça" kabul edilirse | 22/24 | 23/24 |

Cep bazlı raporlar: `outputs/madde2_fikstur_{A,B}_esik{0.6,0.8}_rapor.json`.

**0.6 ve 0.8 eşiklerinin fikstur_B'deki farkı:**
- **0.6:** Merkez deliği olmayan **kusurlu** parça (3,4) 0.68 skorla eşiği geçiyor ve sağlam sanılıyor.
- **0.8:** Kusurlu parça eleniyor. 17 doğru parçanın hepsi 0.93'ün üstünde olduğu için hiçbiri kaçmıyor.
- **6° eğik** parça (0,3) 0.88 skorla **iki eşikte de** doğru parça sanılıyor.
- 35° eğik parça (0.49) iki eşikte de tespit edilmiyor.

**Sonuç:** 0.8 bu fikstür için daha iyi, ama eşik tek başına küçük açı hatasını yakalayamıyor. Bunun
için parçanın açısını da ölçmek gerekiyor.

## Madde 3 – Kendi `my_ssd` ve `my_ncc` fonksiyonlarım

[sablon.py](sablon.py):
- `my_ssd = Σ I² − 2 Σ I·T + Σ T²`
- `my_ncc = Σ (I−μI)(T−μT) / √(Σ(I−μI)² · Σ(T−μT)²)`

`Σ I·T` çapraz korelasyonu NumPy FFT ile, pencere toplamları integral görüntü ile hesaplanıyor.

| | En büyük fark | Kendi | OpenCV | Oran |
|---|---|---|---|---|
| my_ssd / TM_SQDIFF | 1.0 (bağıl 4·10⁻⁸) | 16.8 ms | 3.3 ms | 5.1x |
| my_ncc / TM_CCOEFF_NORMED | 5·10⁻⁵ | 20.7 ms | 3.1 ms | 6.6x |

- Süreler 5 çalıştırmanın ortalaması. İki fonksiyonun en iyi konumu da OpenCV ile aynı; farklar float
  yuvarlamasından geliyor.
- `my_ssd`, kayan pencereyle doğrudan tanımla da doğrulandı (fark 2.4·10⁻⁷).
- Doğrudan hesap tüm görüntüde tahminen **1.9 saniye** sürüyor; FFT ile yaklaşık 110 kat hızlanıyor.

**Eğimli ışıkta (fikstur_B) hangisi dayanıklı?**

![](outputs/madde3_egimli_isik.png)

| Doğru parçaların ortalama skoru (sol = karanlık → sağ = parlak) | | | | | | | Tek eşikle ayrılabilir mi? |
|---|---|---|---|---|---|---|---|
| SSD | 1.8·10⁷ | 1.0·10⁷ | 5.2·10⁶ | 2.8·10⁶ | 1.8·10⁶ | 3.0·10⁶ | **hayır** |
| NCC | 0.935 | 0.946 | 0.952 | 0.957 | 0.957 | 0.955 | **evet** (doğru ≥ 0.931 > diğer ≤ 0.879) |

- **SSD dayanıksız.** Piksel farklarını doğrudan topladığı için karanlık sol sütundaki sağlam parçalar
  yaklaşık 10 kat daha kötü skor alıyor. En kötü doğru parça (2.1·10⁷), doğru olmayan en iyi cepten
  (4.9·10⁶) daha kötü; tek eşikle ayırmak imkânsız.
- **NCC dayanıklı.** Ortalamayı çıkarıp standart sapmaya böldüğü için `I' = a·I + b` biçimindeki
  parlaklık/kontrast değişiminden etkilenmiyor. Eğimli ışık pencere içinde neredeyse sabit bir çarpan
  olduğundan skor her sütunda 0.93–0.96 arasında kalıyor. Soldaki küçük düşüş, karanlıkta gürültünün
  sinyale göre daha büyük olmasıyla uyumlu.

## Madde 4 – Videoda parça sayımı

1. Her karede TM_CCOEFF_NORMED, eşik 0.8 ve NMS ile parçalar bulunuyor. Eşik, Madde 5'teki taramadan seçildi.
2. Basit bir izleyici her tespiti bir önceki karedeki en yakın iza bağlıyor.
3. Bir iz x = 480 çizgisini **soldan sağa** geçtiği karede **bir kez** sayılıyor.

| Video | Sayılan | Doğru cevap | Yanlış sayılan tuzak |
|---|---|---|---|
| [Kolay](outputs/konveyor_kolay_sayim.mp4) | **19** | 19 | – |
| [Zor](outputs/konveyor_zor_sayim.mp4) | **14** | 14 | 0 (4 kare pul ve 3 somun geçiyor) |

Yalnız toplamlar değil, her sayım doğru cevaptaki geçişle de eşleştirildi (kare ±3, y ±20 piksel);
hepsi gerçek bir hedef parçaya denk geliyor. y konumu `*_kare_kutulari.json` dosyasından alındı.

## Madde 5 – Eşik taraması ve şablon seçimi

| Eşik | Sayılan | Hedef (/14) | Kare pul (/4) | Somun (/3) |
|---|---|---|---|---|
| 0.50 – 0.55 | 21 | 14 | 4 | 3 |
| 0.60 – 0.70 | 18 | 14 | 4 | 0 |
| **0.75 – 0.85** | **14** | **14** | **0** | **0** |
| 0.90 | 10 | 10 | 0 | 0 |

![](outputs/madde5_esik_analizi.png)

Bunun nedeni, zor videodaki nesnelerin NCC skorlarının ayrı aralıklarda olması:

| Nesne | En düşük | Ortalama | En yüksek |
|---|---|---|---|
| Hedef parça | 0.874 | 0.935 | 0.980 |
| Kare pul | 0.701 | 0.706 | 0.714 |
| Somun | 0.579 | 0.587 | 0.596 |

- **Parçalar 0.90'da kaçmaya başlıyor** (14'ten 10'a). Parçalar ±10° dönebildiği için skorları 0.87'ye iniyor.
- **Kare pullar 0.70 ve altında, somunlar 0.55 ve altında** yanlışlıkla sayılıyor. Kare pul somundan daha
  yüksek skor alıyor; ikisi de parlak gövdeli ve ortası koyu delikli olduğu için şablona kısmen benziyor.
- **Güvenli aralık 0.75 – 0.85.**

**Fikstür şablonunu videoda denemek:** `sablon_parca.png` kolay videoda kullanıldığında:

| Eşik | 0.5 – 0.75 | 0.8 |
|---|---|---|
| Sayılan (/19) | 19 | **0** |

Parça aynı olduğu için düşük eşikte sayım doğru çıkıyor, ama skor en fazla **0.79**; sahneden kırpılan
şablonla 1.00'e yakın. Madde 4'te kullanılan 0.8 eşiğinde hiçbir parça bulunamıyor. Zor videoda da hedef
parçaların skoru 0.61 – 0.74'e düşüyor.

**Şablon neden aranacağı sahneden kırpılmalı?** Eşleştirme, dikdörtgen şablonun bütün piksellerini
kullanır; parçanın çevresi de buna dahildir. Fikstür şablonunun kenarlarında koyu cep halkası ve açık
gri metal var, konveyörde aynı yerde koyu bant bulunuyor. Parça aynı olsa da bu çevre pikselleri uyuşmuyor
ve skoru düşürüyor. Sonuçta gürültü, dönme ve ışık değişimi için kalan pay azalıyor. Ölçek, kamera açısı
ve aydınlatma farkları da aynı etkiyi yapar.
