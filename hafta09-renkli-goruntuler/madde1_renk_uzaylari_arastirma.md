# Madde 1 – Görüntü İşlemede Yaygın Renk Uzayları

## RGB

Kırmızı, yeşil ve mavi ışığın toplamsal karışımı. Kameraların ve ekranların doğal çalışma biçimi.

- **Avantajları:** Donanımla birebir uyumlu, dönüşüm gerektirmez, hesap en ucuz. Her kanal sensördeki
  bir renk filtresine karşılık gelir.
- **Dezavantajları:** Üç kanal da hem renk hem parlaklık bilgisi taşır ve kanallar birbiriyle güçlü
  ilişkilidir. Bir nesnenin gölgede kalması üç kanalı birden değiştirir; bu yüzden renge dayalı
  eşikleme ışık değişimine çok duyarlıdır. Ayrıca algısal olarak düzgün değildir: RGB'deki eşit
  uzaklıklar göze eşit renk farkı gibi görünmez.
- **Tercih edildiği yerler:** Görüntü alma ve gösterme, derin öğrenme modellerinin girdisi, ışığın
  kontrollü olduğu basit eşiklemeler.

## HSV / HSI / HSL

Renk tonu (Hue), doygunluk (Saturation) ve parlaklık (Value / Intensity / Lightness). RGB küpünün
insanın rengi tarif etme biçimine (hangi renk, ne kadar canlı, ne kadar açık) göre yeniden
düzenlenmiş hali.

- **Avantajları:** Ton kanalı parlaklıktan büyük ölçüde bağımsızdır. "Kırmızı nesneleri bul" gibi
  bir soru tek bir H aralığıyla sorulabilir; gölge ve aydınlatma farkları çoğunlukla V/I kanalına
  gider. Eşikleri sezgisel olarak seçmek kolaydır.
- **Dezavantajları:** H açısaldır, kırmızı 0° ve 360°'de ikiye bölünür, bu yüzden iki aralık birleştirilmelidir.
  Doygunluk düşükken (gri, beyaz, siyah pikseller) ton tanımsız ve çok gürültülüdür. Dönüşüm doğrusal
  değildir (bölme, max/min, arccos) ve algısal olarak da düzgün değildir.
  HSV'de V = max(R,G,B), HSI'da I = (R+G+B)/3 olduğu için parlaklık tanımları farklıdır. HSI daha
  "fiziksel" bir yoğunluk verir ama H hesabı arccos içerdiği için daha pahalıdır.
- **Tercih edildiği yerler:** Renge göre nesne ve bölge ayırma (trafik işareti, top, meyve), ten tespiti,
  renk düzeltme arayüzleri, renk histogramıyla takip (CamShift).

## YUV / YCbCr / YIQ

Bir parlaklık (luma, Y) ve iki renk farkı kanalı (U/Cb ≈ B − Y, V/Cr ≈ R − Y). Analog televizyon
yayınından gelir; YCbCr, JPEG ve MPEG'in kullandığı sayısal sürümdür.

- **Avantajları:** RGB'den doğrusal bir dönüşümdür, ucuz ve tersinirdir. Parlaklık ile renk ayrılmıştır.
  İnsan gözü renge parlaklıktan daha az duyarlı olduğu için renk kanalları alt örneklenebilir
  (4:2:0); sıkıştırmanın temeli budur. Cb-Cr düzleminde ten renkleri, farklı ırklarda bile, dar
  bir bölgede toplanır.
- **Dezavantajları:** Ayrım tam değildir; çok karanlık ve çok parlak bölgelerde renk kanalları
  sıkışır. Algısal olarak düzgün değildir.
- **Tercih edildiği yerler:** Video ve görüntü sıkıştırma, ten ve yüz tespiti (Cr/Cb eşikleri),
  yalnızca Y kanalında çalışan işlemler (kenar bulma, keskinleştirme) için rengi bozmadan parlaklık
  ayırma.

## CIE L\*a\*b\*

İnsan görmesine dayanarak tasarlanmış, aygıttan bağımsız uzay. L\* açıklık, a\* yeşil–kırmızı,
b\* mavi–sarı ekseni.

- **Avantajları:** **Algısal olarak (yaklaşık) düzgündür.** İki renk arasındaki Öklid uzaklığı (ΔE),
  gözün algıladığı farka yakındır. Bu sayede renk farkı ölçmek, renk kümelemek (k-means ile
  segmentasyon) ve renk eşlemek anlamlı hale gelir. Parlaklık (L\*) renkten ayrıdır ve a\*, b\*
  eksenleri karşıt renk teorisine uyar.
- **Dezavantajları:** Dönüşüm pahalıdır: gama açma, XYZ'ye geçiş, beyaz noktaya bölme ve küp kök
  gerekir. Doğru sonuç için kameranın renk profili ve beyaz noktasının bilinmesi gerekir. 8 bitte
  ölçeklemeyle hassasiyet kaybedilir.
- **Tercih edildiği yerler:** Renk farkı ve renk doğruluğu ölçümü (baskı, kalite kontrol), renk tabanlı
  segmentasyon ve kümeleme, renk aktarımı, görüntü iyileştirmede yalnızca L\* kanalı üzerinde
  çalışmak (örneğin CLAHE).

## Gri ton (Grayscale)

Tek kanal; genellikle ITU-R BT.601'e göre Y = 0.299R + 0.587G + 0.114B.

- **Avantajları:** Veri ve hesap üç kat azalır. Kenar, köşe ve doku gibi yapısal bilgilerin büyük
  kısmı parlaklıktadır; klasik algoritmaların çoğu (Canny, Hough, SIFT, stereo, optik akış) gri
  görüntüde tanımlıdır.
- **Dezavantajları:** Renk bilgisi kaybolur. Farklı renkte ama aynı parlaklıktaki iki nesne ayırt
  edilemez (örneğin kırmızı bir işaret ile aynı parlaklıktaki yeşil bir arka plan).
- **Tercih edildiği yerler:** Rengin anlam taşımadığı ya da hızın kritik olduğu bütün yapısal analizler.

## Özet: hangi problemde hangisi?

| Problem | Uygun uzay | Neden |
|---|---|---|
| Görüntü alma, gösterme, CNN girdisi | RGB | Doğal format, dönüşüm maliyeti yok |
| Belirli bir renkteki nesneyi ayırma | HSV / HSI | Ton tek kanalda, ışıktan görece bağımsız |
| Ten / yüz tespiti | YCbCr (ya da HSV) | Ten Cb-Cr'de dar bir kümede toplanır |
| Sıkıştırma, video işleme | YCbCr | Renk alt örneklemesi, codec'lerin doğal formatı |
| Renk farkı ölçümü, renk kümeleme | CIE Lab | Algısal olarak düzgün, ΔE anlamlı |
| Kontrast iyileştirme (renkli) | Lab'ın L\* kanalı ya da YCbCr'nin Y'si | Rengi bozmadan parlaklık işlenir |
| Kenar, köşe, stereo, Hough | Gri ton | Yapısal bilgi parlaklıkta, hesap ucuz |

Bu haftanın 5. maddesi ve haftalık görevleri bu tabloyu deneysel olarak doğruluyor. Turuncu
uzay giysisini RGB kuralı ten sanırken YCbCr ve HSV ayırabiliyor. Trafik işaretlerinde ise kırmızı
renk HSV'de en iyi ayrılıyor.
