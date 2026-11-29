# Sobel ve Prewitt Operatörlerinin Karşılaştırması (Madde 4)

## Çekirdekler

| | X yönü (dikey kenarlar) | Y yönü (yatay kenarlar) |
|---|---|---|
| **Prewitt** | `[-1 0 1; -1 0 1; -1 0 1]` | `[-1 -1 -1; 0 0 0; 1 1 1]` |
| **Sobel** | `[-1 0 1; -2 0 2; -1 0 1]` | `[-1 -2 -1; 0 0 0; 1 2 1]` |

İki operatör de birinci türevi merkezi farkla (`f(x+1) - f(x-1)`) yaklaşık hesaplar ve aynı anda
türev yönüne dik doğrultuda bir yumuşatma yapar. Fark yalnızca bu yumuşatmanın ağırlıklarındadır:

- Prewitt = `[1 1 1]ᵀ · [-1 0 1]`: dik yönde **eşit ağırlıklı ortalama** (kutu filtresi).
- Sobel = `[1 2 1]ᵀ · [-1 0 1]`: dik yönde **merkeze ağırlık veren** ortalama (`[1 2 1]`, Gauss'un
  en küçük tam sayılı yaklaşımı).

## Sonuçlar (bu repodaki ölçümler)

| Ölçüt | Prewitt | Sobel |
|---|---|---|
| Ortalama gradyan büyüklüğü (Gauss sonrası fotoğraf) | 24.65 | 32.99 (1.34 kat) |
| F1, Gauss yok (gürültülü sentetik görüntü) | **0.846** | 0.829 |
| F1, Gauss 5x5 var | 0.920 | **0.922** |
| Çalışma süresi (1024x768, Gauss dahil) | 2.37 ms | 2.37 ms |

Görseller: [madde1_2_3_karsilastirma.png](outputs/madde1_2_3_karsilastirma.png),
[madde6_7_kenar_haritalari.png](outputs/madde6_7_kenar_haritalari.png)

## Yorum

**Görsel olarak** iki operatörün kenar haritaları neredeyse aynıdır. Sobel'in büyüklük haritası daha
parlak görünür, çünkü çekirdek ağırlıklarının mutlak toplamı daha büyüktür (8'e karşı 6). Bu fark bir
ölçek farkıdır; eşik değeri buna göre ayarlanırsa (Sobel için ~1.33 kat büyük) aynı kenarlar seçilir.
Nitekim en iyi eşikler Prewitt için 132, Sobel için 184 çıktı.

**Gürültüye karşı davranış:** Teoride Sobel'in merkez ağırlıklı yumuşatması frekans cevabı açısından
daha düzgündür. Kutu filtrenin frekans cevabında yan loblar vardır, `[1 2 1]`'in yoktur. Bu yüzden
Sobel yüksek frekanslı gürültüyü daha tutarlı bastırır. Prewitt ise 3 pikselin eşit ortalamasını
aldığı için beyaz gürültünün varyansını biraz daha fazla düşürür (`1/3`'e karşı `6/16`). Ölçümde ön
yumuşatma yokken Prewitt'in az farkla önde (0.846 / 0.829) çıkmasının sebebi budur. Gauss ile ön
yumuşatma yapıldığında gürültüyü zaten Gauss bastırır ve iki operatör eşitlenir (0.920 / 0.922).

**Yön doğruluğu:** Sobel'in gradyan yönü tahmini, özellikle 45° civarındaki çapraz kenarlarda
Prewitt'e göre daha doğrudur. Merkez satırı ağırlıklandırmak, çekirdeğin izotropiye (her yönde aynı
davranmaya) daha yakın olmasını sağlar. Bu fark tek başına kenar haritasında zor görülür ama gradyan
yönünü kullanan algoritmalarda (Canny'deki non-maximum suppression, Hough dönüşümündeki yön
bilgisi) önem kazanır. Canny'nin Sobel kullanmasının nedeni de budur.

**Hız:** İki çekirdek de 3x3'tür ve ayrılabilir (iki 1B filtreye bölünebilir). Hesap maliyeti aynıdır,
ölçülen süre farkı ölçüm gürültüsü seviyesindedir.

## Sonuç

Sobel ve Prewitt aynı fikrin iki varyasyonudur: türev ve ona dik bir yumuşatma. Pratikte Sobel
tercih edilir. Hesap maliyeti aynıdır, gradyan yönünü daha doğru verir ve frekans cevabı daha
düzgündür. Önceden Gauss ile yumuşatıldığında iki operatörün kenar tespit başarısı arasında anlamlı
bir fark kalmaz (F1 farkı 0.002). Kenar tespitinde asıl farkı operatör seçiminden çok ön
yumuşatmanın yapılıp yapılmaması belirler (F1: ~0.84 → ~0.92).
