# Hafta 12 – Şablon Eşleştirme (Template Matching)

| Madde | Dosya |
|---|---|
| 1 – Fikstürde tek parça: 6 yöntem + `minMaxLoc` | [madde1_alti_yontem.py](madde1_alti_yontem.py) |
| 2 – Fikstür doluluk kontrolü: eşik + `NMSBoxes`, cep sınıflama | [madde2_doluluk.py](madde2_doluluk.py) |
| 3 – Kendi `my_ssd` ve `my_ncc` fonksiyonlarım | [sablon.py](sablon.py), [madde3_kendi_eslestirme.py](madde3_kendi_eslestirme.py) |
| 4 – Videoda parça sayımı (x = 480 çizgisi) | [madde4_5_konveyor.py](madde4_5_konveyor.py) |
| 5 – Eşik taraması ve şablon seçimi | [madde4_5_konveyor.py](madde4_5_konveyor.py) |

> **Veri hakkında:** Dersin paylaştığı `fikstur_A.png`, `fikstur_B.png`, `sablon_parca.png`,
> `konveyor_kolay.mp4`, `konveyor_zor.mp4`, `sablon_konveyor.png` ve `*_dogru_cevap.json`
> dosyaları elimde olmadığı için ödev metnindeki senaryoyu birebir kuran aynı isimli dosyalar
> [veri_uret.py](veri_uret.py) ile üretildi:
> - **Fikstürler:** 4×6 cepli fikstür; boş, ters/eğik ve kusurlu (deliği eksik, köşesi kırık) cepler var.
>   B'de soldan sağa eğimli ışık, ikisinde de parlak bir etiket var.
> - **Konveyör videoları:** Rondelalar soldan sağa akıyor. Zor videoda ayrıca kare pul ve somun
>   tuzakları, ışık titremesi, gürültü, hareket bulanıklığı ve boyut değişimi var.
>
> Analiz betikleri yalnızca dosya adlarını kullanıyor. Orijinal dosyalar `resimler/` klasörüne
> konup betikler tekrar çalıştırılırsa sonuçlar onlarla üretilir.

---

## Madde 1 – Altı yöntemle tek parça arama

![](outputs/madde1_alti_yontem.png)

| Yöntem | En iyi konum | Sonuç |
|---|---|---|
| TM_SQDIFF (min) | (42, 72) | doğru – cep (0,0) |
| TM_SQDIFF_NORMED (min) | (42, 72) | doğru |
| **TM_CCORR (max)** | (346, 348) | **yanlış – cep (2,2), deliği eksik kusurlu parça** |
| TM_CCORR_NORMED (max) | (42, 72) | doğru |
| TM_CCOEFF (max) | (42, 72) | doğru |
| TM_CCOEFF_NORMED (max) | (42, 72) | doğru |

**Neden TM_CCORR yanıldı?** Normalize edilmemiş korelasyon `Σ I·T` yalnızca benzerliği değil
**parlaklığı** da ölçüyor; parlak bölgeler şablona benzemese de büyük skor alıyor. Deliği eksik
kusurlu parçada büyük delik yerine parlak metal var, yani bu parça şablondan daha "parlak". Bu yüzden
TM_CCORR en yüksek skoru ona verdi. Parlak etiket de aynı etkiyi gösteriyor: şablona hiç
benzemediği halde etikete değen konumların skoru en yüksek skorun %96.6'sı, gerçek doğru parçanın
skoru ise %98.5'i. Yani TM_CCORR'da etiket ile doğru parça neredeyse ayırt edilemiyor.

**Diğerleri neden doğru?**
- SQDIFF farkın karesini ölçüyor; şablon bu fikstürden kırpıldığı için tam eşleşmede fark sıfır.
- CCOEFF ortalamayı çıkararak parlaklık etkisini kaldırıyor.
- `_NORMED` sürümleri yerel enerjiye bölerek parlaklığı normalize ediyor.

Dikkat: SQDIFF yöntemlerinde en iyi eşleşme **en küçük**, diğerlerinde **en büyük** değer.

## Madde 2 – Fikstür doluluk kontrolü

Yöntem:
1. TM_CCOEFF_NORMED skor haritası hesaplanıyor.
2. Eşik uygulanıp `cv2.dnn.NMSBoxes` ile tekrar eden kutular eleniyor.
3. Her tespit, merkezinin düştüğü cebe atanıyor.

Her cep üç ölçüyle sınıflandırılıyor ([sablon.py](sablon.py) içinde `cep_sinifla`):
- **Kontrast** (cep içi parlak piksel farkı) < 20 → **boş**. Boş ceplerde 6–8, dolu ceplerde en az 42 ölçüldü.
- **180°, ±15° ve ±20° döndürülmüş şablonlarla NCC**, düz şablondan yüksek ve ≥ 0.85 → **ters/eğik**.
  Ters parçalar 0.97, eğikler 0.95 civarında.
- **Düz NCC** ≥ 0.93 → **doğru**. Doğru parçalar ≥ 0.949, kusurlular 0.82–0.91 arasında.
- Kalan durum → **kusurlu**.

![](outputs/madde2_doluluk.png)

| | Eşik 0.6 | Eşik 0.8 |
|---|---|---|
| fikstur_A tespit sayısı | 23 | 21 |
| fikstur_B tespit sayısı | 20 | 18 |
| Sınıflama (A ve B) | **24/24, 24/24** | **24/24, 24/24** |
| B'de "tespit = doğru parça" kabul edilirse | 20/24 | 22/24 |

Cep bazlı raporlar: `outputs/madde2_fikstur_{A,B}_esik{0.6,0.8}_rapor.json`.

**0.6 ve 0.8 eşiklerinin fikstur_B'deki farkı:**
- **0.6:** İki **ters** parça (NCC 0.75) ve iki **kusurlu** parça (0.82 ve 0.91) eşiği geçiyor. Yalnız
  eşiğe güvenilseydi bu 4 sorunlu cep "doğru parça var" diye geçerdi.
- **0.8:** Ters parçalar eleniyor, ama kusurlu parçalar (0.82, 0.91) hâlâ geçiyor. Bu parçalar
  şablona çok benziyor; tek farkları eksik bir delik ya da kırık bir köşe.
- **Eğik parçalar** (0.59) iki eşikte de tespit edilmiyor, ama 0.6'nın hemen altında. Eşik biraz
  düşse onlar da "parça var" sayılırdı.
- Doğru parçaların hepsi 0.95'in üstünde olduğu için iki eşikte de hiçbiri kaçmıyor. Normalize
  korelasyon sayesinde eğimli ışık bunu bozmuyor (Madde 3).

**Sonuç:** Eşik "parça var mı" sorusuna cevap verir, "parça doğru mu" sorusuna değil. Düşük eşik
sorunlu parçaları kabul eder; yüksek eşik eğik ve ters parçaları reddeder ama kusurluları ayıramaz.
Doğru bir kalite kontrol için eşikle birlikte döndürülmüş şablonlar ve daha sıkı bir "doğru parça"
eşiği (burada 0.93) gerekiyor.

## Madde 3 – Kendi `my_ssd` ve `my_ncc` fonksiyonlarım

[sablon.py](sablon.py):
- `my_ssd = Σ I² − 2 Σ I·T + Σ T²`
- `my_ncc = Σ (I−μI)(T−μT) / √(Σ(I−μI)² · Σ(T−μT)²)`

`Σ I·T` çapraz korelasyonu NumPy FFT ile, pencere toplamları integral görüntü ile hesaplanıyor.

| | En büyük fark | Kendi | OpenCV | Oran |
|---|---|---|---|---|
| my_ssd / TM_SQDIFF | 4.0 (bağıl 5·10⁻⁸) | 14.3 ms | 4.0 ms | 3.6x |
| my_ncc / TM_CCOEFF_NORMED | 8·10⁻⁵ | 20.3 ms | 3.4 ms | 6.0x |

- İki fonksiyonun en iyi konumu da OpenCV ile aynı. Farklar float yuvarlamasından geliyor.
- `my_ssd`, kayan pencereyle doğrudan tanımla da doğrulandı (fark 1.5·10⁻⁷).
- Doğrudan hesap tüm görüntüde tahminen **4.1 saniye** sürüyor. FFT ile 290 kat hızlanıyor.
  OpenCV de büyük şablonlarda FFT (DFT) kullanıyor.

**Eğimli ışıkta (fikstur_B) hangisi dayanıklı?**

![](outputs/madde3_egimli_isik.png)

| Doğru parçaların skoru, sütun sütun (sol = karanlık → sağ = parlak) | | | | | | | Tek eşikle ayrılabilir mi? |
|---|---|---|---|---|---|---|---|
| SSD | 2.9·10⁷ | 1.4·10⁷ | 5.4·10⁶ | 2.1·10⁶ | 4.4·10⁶ | 1.1·10⁷ | **hayır** |
| NCC | 0.976 | 0.972 | 0.968 | 0.967 | 0.971 | 0.994 | **evet** (doğru ≥ 0.949 > diğer ≤ 0.91) |

- **SSD dayanıksız.** Şablon normal ışıkta kırpıldı. Karanlık sol taraftaki parçaların pikselleri
  şablondan 0.55 kat, parlak sağ taraftakiler 1.3 kat farklı. SSD piksel farklarını doğrudan
  topladığı için skor 14 kat değişiyor. En kötü doğru parça (2.98·10⁷) en iyi doğru olmayan
  cepten (1.13·10⁷) daha kötü skor alıyor; tek eşikle ayırmak imkânsız.
- **NCC dayanıklı.** Ortalamayı çıkarıp standart sapmaya böldüğü için yerel olarak
  `I' = a·I + b` biçimindeki her parlaklık/kontrast değişimine karşı değişmez. Eğimli ışık
  pencere içinde neredeyse sabit bir çarpan olduğu için NCC her sütunda 0.97 civarında kalıyor.

## Madde 4 – Videoda parça sayımı

[madde4_5_konveyor.py](madde4_5_konveyor.py):
1. Her karede TM_CCOEFF_NORMED, eşik 0.7 ve NMS ile rondelalar bulunuyor.
2. Basit bir izleyici her tespiti bir önceki karedeki en yakın iza bağlıyor (beklenen yatay kayma
   dahil).
3. Bir iz x = 480 çizgisini **soldan sağa** geçtiği karede **bir kez** sayılıyor. Çizginin sağında
   doğan izler sayılmıyor.

Çıktı videoları (sayaç ekranda, kırmızı çizgi x = 480):
[outputs/konveyor_kolay_sayim.mp4](outputs/konveyor_kolay_sayim.mp4),
[outputs/konveyor_zor_sayim.mp4](outputs/konveyor_zor_sayim.mp4)

Sayılan her geçiş, doğru cevap dosyasındaki geçişlerle (kare ±3, y ±20 piksel) eşleştirildi.
Böylece neyin sayıldığı da biliniyor:

| Video | Sayılan | Doğru cevap | Sayılanların dağılımı |
|---|---|---|---|
| Kolay | **14** | 14 rondela | 14 rondela – birebir doğru |
| Zor (eşik 0.7) | 22 | 15 rondela (+2 kare pul, 5 somun) | 15 rondela + **2 kare pul + 5 somun** |

Kolay videoda sayım tam doğru. Zor videoda bütün rondelalar sayılıyor ama tuzakların hepsi de
sayılıyor.

## Madde 5 – Eşik taraması ve şablon seçimi

| Eşik | Sayılan | Rondela (/15) | Kare pul (/2) | Somun (/5) |
|---|---|---|---|---|
| 0.50 – 0.70 | 22 | 15 | 2 | 5 |
| 0.75 | 21 | 15 | 2 | 4 |
| 0.80 | 20 | 15 | 2 | 3 |
| **0.85** | 8 | **7** | 0 | 1 |
| 0.90 | 5 | 5 | 0 | 0 |

![](outputs/madde5_esik_analizi.png)

- **Kare pul ve somunlar 0.80'e kadar sayılıyor.** Kare pul 0.85'te tamamen elenirken somun 0.85'te
  bile bir kez sayılıyor. Somun ancak 0.90'da sıfıra iniyor.
- **Rondelalar 0.85'te kaçmaya başlıyor:** 15'ten 7'ye düşüyor. Zor videoda gürültü, ışık titremesi,
  hareket bulanıklığı ve rondela boyutundaki ±%7'lik farklar, gerçek rondelaların skorunu da
  0.85'in altına itiyor.
- **Tek bir eşikle doğru sayım bulunamıyor.** Tuzakların elendiği eşikte gerçek parçaların yarısı
  kayboluyor. Sebebi tuzakların şablona çok benzemesi: üçü de parlak gövdeli, ortası koyu delikli
  parçalar. 72×72 pencerede en belirgin özellik ortadaki koyu delik ve çevresindeki parlak halka;
  dış kenarın daire mi kare mi altıgen mi olduğu skora az katkı veriyor.
- **Çözüm önerileri:**
  - Şekli ayıran ikinci bir kontrol: dış konturun dairesellik oranı ya da köşe sayısı.
  - Tuzakların kendi şablonlarıyla da eşleştirme yapıp "en çok hangisine benziyor" diye karar vermek.
  - Çok ölçekli şablon kullanmak.

**Fikstür şablonunu videoda denemek:** `sablon_parca.png` kolay videoda kullanıldığında karelerdeki en
yüksek NCC ortalama **0.454**. Sahneden kırpılmış rondela şablonuyla bu değer **0.965**. 0.5, 0.6 ve
0.7 eşiklerinde **hiç parça sayılmıyor**.

Şablon eşleştirme, şablonun piksellerini aranan bölgeyle **birebir** karşılaştırır; şu farklara
toleransı yoktur:
- **Farklı nesne ve şekil:** fikstür parçası braket, konveyördeki parça rondela.
- **Ölçek:** 106×76 ile 72×72.
- **Arka plan:** koyu fikstür cebi ile çıtalı bant.
- **Aydınlatma, kamera açısı ve sensör gürültüsü.**

Bu yüzden şablon, aranacağı sahneden ve aynı çekim koşullarından kırpılmalıdır. Aksi halde doğru
parça bile düşük skor alır.
