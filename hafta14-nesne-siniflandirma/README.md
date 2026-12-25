# Hafta 14 – Nesne Sınıflandırma

Caltech-101'in 5 sınıfı (airplanes, Motorbikes, watch, bonsai, butterfly) renk histogramı, LBP ve HOG
öznitelikleriyle sınıflandırıldı.

| Madde | Dosya |
|---|---|
| 1 – Veri kümesi ve %70/%30 bölme | [madde1_veri_bolme.py](madde1_veri_bolme.py) |
| 2 – Öznitelik matrisi (CV_32F) ve etiketler (CV_32S) | [madde2_oznitelikler.py](madde2_oznitelikler.py) |
| 3 – Kendi en yakın komşum ve `cv2.ml.KNearest` | [madde3_knn.py](madde3_knn.py) |
| 4 – SVM ve RTrees eğitimi, modellerin kaydedilmesi | [madde4_egitim.py](madde4_egitim.py) |
| 5 – Test, karışıklık matrisi, öznitelik karşılaştırması, hatalar | [madde5_test.py](madde5_test.py) |

Öznitelik fonksiyonları ve yakınlık ölçütü [Hafta 13](../hafta13-oznitelik-vektoru/oznitelik.py)'ten geliyor.

## Çalıştırma

`cv2.ml` modülü OpenCV 5'in Python paketinde yok, bu yüzden bu hafta **OpenCV 4** gerekiyor:

```bash
pip install -r requirements.txt
```

[caltech-101.zip](https://data.caltech.edu/records/mzrjq-6wc02) indirilip içindeki
`101_ObjectCategories.tar.gz` dosyası `veri/` klasörüne açılır (`veri/101_ObjectCategories/airplanes/...`).
Veri kümesi repoya eklenmedi. Betikler madde sırasıyla çalıştırılır.

## Madde 1 – Bölme

| Sınıf | Toplam | Alınan | Eğitim | Test |
|---|---|---|---|---|
| airplanes | 800 | 100 | 70 | 30 |
| Motorbikes | 798 | 100 | 70 | 30 |
| watch | 239 | 100 | 70 | 30 |
| bonsai | 128 | 100 | 70 | 30 |
| butterfly | 91 | 91 | 64 | 27 |
| **Toplam** | | **491** | **344** | **147** |

- Tohum 42'ye sabit; seçilen dosyalar `outputs/bolme.json` içinde.
- Test resimleri eğitimin hiçbir aşamasında kullanılmadı. Model parametreleri ve "en iyi model" seçimi
  yalnızca eğitim kümesindeki çapraz doğrulamayla yapıldı.

## Madde 2 – Öznitelik matrisi

Her resmin tamamı ROI kabul edilip 128×128'e getirildi. Renk (128), LBP (944) ve HOG (1764) vektörleri ayrı
ayrı L2 ile normalize edilip uç uca eklendi.

- Eğitim matrisi 344 × 2836, test matrisi 147 × 2836, ikisi de `float32` (CV_32F).
- Etiketler `int32` (CV_32S).
- Normalizasyon her resmin yalnızca kendi vektörünü kullanıyor, test kümesinden eğitime bilgi sızmıyor.

## Madde 3 – En yakın komşu

| k | Kendi (Öklid) | `cv2.ml.KNearest` | Aynı tahmin | Kendi (ki-kare) |
|---|---|---|---|---|
| 1 | %80.27 | %80.27 | 147/147 | %89.80 |
| 3 | %82.31 | %81.63 | 142/147 | %89.80 |
| 5 | %80.95 | %79.59 | 142/147 | %89.80 |

- **Uzaklıklar aynı** (en büyük fark 7.5·10⁻⁷) ve k = 1'de bütün tahminler aynı.
- **k = 3 ve 5'teki beşer farkın hepsi oy eşitliği.** Örneğin komşular bonsai, watch, butterfly ise her sınıf
  bir oy alıyor. Benim kodum en yakın komşunun sınıfını seçiyor, OpenCV eşitliği başka türlü bozuyor.
- **Ki-kare Öklid'den yaklaşık 8–10 puan daha iyi.** Vektörler histogramlardan oluşuyor; ki-kare farkı selenin
  büyüklüğüne böldüğü için birkaç büyük sele sonucu tek başına belirlemiyor.
- Süre: kendi kodum 121 ms, OpenCV 2.4 ms. Benimki her çift için ayrı bir Python çağrısı yapıyor.

## Madde 4 – SVM ve RTrees

| Model | Seçilen parametreler | Çapraz doğrulama (5 kat) | Eğitim süresi |
|---|---|---|---|
| KNearest | k = 1 | %75.29 | – |
| **SVM doğrusal** | C = 2.5 | **%94.19** | 0.17 sn |
| SVM RBF | C = 2.5, γ = 0.506 | %93.03 | 0.90 sn |
| RTrees | 300 ağaç, derinlik ≤ 15 | %93.60 | 0.70 sn |

- SVM parametreleri `trainAuto` ile (5 kat) seçildi. OpenCV'de RTrees için `trainAuto` gerçeklenmemiş,
  parametreleri elle verildi.
- SVM'lerin çapraz doğrulama değeri, parametreler aynı eğitim kümesinde seçildiği için biraz iyimser olabilir.
- Modeller `modeller/` klasörüne `.yml.gz` olarak kaydedildi. Test betiği modelleri bu dosyalardan yüklüyor.

## Madde 5 – Test sonuçları

| Model | Doğruluk | Doğru / 147 |
|---|---|---|
| KNearest (k = 1) | %80.27 | 118 |
| SVM doğrusal | %95.24 | 140 |
| SVM RBF | %95.92 | 141 |
| RTrees | %94.56 | 139 |

![](outputs/madde5_karisiklik.png)

- İki SVM ve RTrees arasındaki fark en fazla **2 resim**. 147 resimlik testte bu fark, birinin diğerinden iyi
  olduğunu söylemek için yeterli değil. kNN ise belirgin şekilde geride.
- airplanes ve Motorbikes neredeyse hatasız: hep yandan ve benzer duruşta çekilmişler.
- En çok karışan çift **watch → butterfly** (iki SVM'de de 4 resim).
- kNN en çok butterfly sınıfında zorlanıyor (15/27): kelebeklerin rengi, duruşu ve arka planı çok değişken,
  bu yüzden en yakın komşu sıkça başka sınıftan çıkıyor.

### Hangi öznitelik ne kadar katkı veriyor?

En iyi model, test sonucuna bakılmadan çapraz doğrulamaya göre seçildi: **doğrusal SVM**. Her satırda model
`trainAuto` ile baştan eğitildi.

| Öznitelik | Boyut | Doğruluk | airplanes | Motorbikes | watch | bonsai | butterfly |
|---|---|---|---|---|---|---|---|
| Yalnız renk | 128 | %56.46 | 17/30 | 26/30 | 15/30 | 14/30 | 11/27 |
| Yalnız LBP | 944 | %89.12 | 30/30 | 28/30 | 28/30 | 22/30 | 23/27 |
| Yalnız HOG | 1764 | %95.24 | 30/30 | 29/30 | 26/30 | 30/30 | 25/27 |
| Hepsi | 2836 | %95.24 | 30/30 | 30/30 | 26/30 | 28/30 | 26/27 |

- **Belirleyici olan şekil (HOG).** Bu sınıfları ayıran şey siluetleri.
- **Renk tek başına zayıf:** saat, motosiklet ve kelebek her renkte olabiliyor. Yine de 5 sınıfta rastgele
  tahminin (%20) çok üstünde.
- **Birleştirmek toplam doğruluğu artırmadı.** Motorbikes ve butterfly'da birer resim kazandırdı, bonsai'de iki
  resim kaybettirdi. HOG'un zaten taşıdığı bilgiye bu veri kümesinde çok az şey ekleniyor.

### Yanlış sınıflandırılan resimler

![](outputs/madde5_yanlislar.png)

İlk 7 resim en iyi modelin (doğrusal SVM) bütün hataları, son 3'ü RTrees'in hataları. Nedenler resimlere bakarak
yapılan yorumlardır:

| Resim | Tahmin | Olası neden |
|---|---|---|
| watch/0041 | butterfly | Kutu içinde çekilmiş; sarı kumaş ve kutu kenarları resmin çoğunu kaplıyor |
| watch/0236 | butterfly | Kare kadranlı ve yatay; eğitimdeki yuvarlak kadranlı saatlerin siluetine uymuyor, kayışı desenli |
| watch/0103 | butterfly | Kırmızı-sarı, çizgili ve kalabalık arka plan; kordon iki yana kanat gibi açılıyor |
| watch/0215 | butterfly | Saat yana yatık ve kordonu açık; kadran küçük ve merkezde değil |
| bonsai/0083 | butterfly | Yapraklar iki yana yayılıyor, arka planda pencere ve tuğla var |
| bonsai/0079 | airplanes | Koyu arka planda ince, yana sarkan ağaç; çerçevenin düz kenarları güçlü gradyan üretiyor |
| butterfly/0086 | watch | Kanatlardaki siyah-sarı düzenli çizgiler saat kordonu ve kadran işaretlerine benzer gradyan veriyor |
| Motorbikes/0267 | airplanes | Garajda çekilmiş; sınıfın çoğu resmi düz beyaz arka planlı |
| watch/0238 | Motorbikes | Beyaz arka planda eğik duran yuvarlak kadran, tekerleğe benziyor |
| bonsai/0071 | butterfly | Tek ağaç yerine yan yana birkaç ağaç var |

Ortak neden: ROI olarak resmin **tamamı** kullanıldığı için arka plan da vektöre giriyor. HOG ve LBP sabit bir
ızgarayla hesaplandığından nesnenin dönmesi ya da merkezden kayması vektörü değiştiriyor. Nesneyi önce kırpmak
(Caltech-101'in kutu işaretleriyle) ve eğitim resimlerini döndürüp kaydırarak çoğaltmak bu hataları azaltabilir.
