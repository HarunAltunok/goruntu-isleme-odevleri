# Laplacian, Sobel ve Prewitt Karşılaştırması (Madde 5)

Laplacian çekirdeği: `[0 1 0; 1 -4 1; 0 1 0]` (önce 5x5 Gauss, σ=1 ile yumuşatıldı).

## Temel fark: birinci türev ve ikinci türev

| | Sobel / Prewitt | Laplacian |
|---|---|---|
| Ölçtüğü | Birinci türev (gradyan) | İkinci türev (`∂²f/∂x² + ∂²f/∂y²`) |
| Kenarda cevap | **Tepe** (büyüklük en yüksek) | **Sıfır geçişi** (işaret değiştirir) |
| Çekirdek sayısı | 2 (X ve Y) | 1 (yönden bağımsız, izotropik) |
| Yön bilgisi | Var (`atan2(gy, gx)`) | Yok |
| Kenar kalınlığı | Kalın (eşik sonrası birkaç piksel) | İnce (sıfır geçişi tek piksel) |
| Gürültü hassasiyeti | Orta | **Çok yüksek** |

## Ölçümler

Gürültülü sentetik görüntüde (σ_gürültü=15), gerçek kenar haritasına göre 2 piksel toleranslı F1.
Her yöntem kendi en iyi eşiğiyle:

| Yöntem | Gauss yok | Gauss 5x5 var |
|---|---|---|
| Prewitt | 0.846 | 0.920 |
| Sobel | 0.829 | 0.922 |
| **Laplacian 3x3** | **0.061** | **0.345** |

Çalışma süresi (1024x768, Gauss dahil): Prewitt 2.37 ms, Sobel 2.37 ms, Laplacian 2.53 ms.

Görseller: [madde5_6_karsilastirma.png](outputs/madde5_6_karsilastirma.png),
[madde5_6_yakin_plan.png](outputs/madde5_6_yakin_plan.png),
[madde6_7_kenar_haritalari.png](outputs/madde6_7_kenar_haritalari.png)

## Yorum

**Gürültü:** Laplacian bu karşılaştırmanın açık ara en kötüsü. İkinci türev, yüksek frekansları
birinci türevden çok daha fazla yükseltir (frekans cevabı ω² ile, gradyanınki ω ile artar). Gürültü
de yüksek frekanstadır. Gauss'suz durumda neredeyse her piksel bir sıfır geçişidir. Kenar haritası
tuz gibi noktalarla dolar (F1 = 0.06, kesinlik 0.03). 5x5 Gauss bunu iyileştirir (F1 0.345) ama
yetmez. σ=1'lik bir Gauss, σ=15'lik gürültüden sonra ikinci türevi kararlı hale getirmeye yetmiyor.

**Sıfır geçişleri kapalı eğriler oluşturur:** Laplacian'ın işareti, parlaklığın her hafif
dalgalanmasında değişir. Bu yüzden sıfır geçişleri gerçek kenarın yanında düz bölgelerde de
"spagetti" gibi kapalı eğriler çizer. Bu sahte kenarları ayıklamak için sıfır geçişindeki eğimin
(komşu farkının) eşiklenmesi gerekir. Bu eşik, gradyan eşiğine göre çok daha hassastır.

**Olumlu yanları:** Tek bir çekirdek her yöndeki kenarı eşit bulur. Kenar konumu sıfır geçişinin
tam yeri olduğu için ince ve alt piksel hassasiyetinde konumlandırılabilir. Gürültüsüz ya da güçlü
yumuşatılmış görüntülerde kenarı Sobel'den daha keskin verir. Fotoğrafın yakın planında yüz hatları
Laplacian'da ince çizgilerle görünüyor, Sobel'de kalın bantlar halinde.

**Sobel / Prewitt'in avantajı:** Gradyan büyüklüğü doğrudan "kenar ne kadar güçlü" sorusunun cevabı.
Tek bir eşikle anlamlı bir sonuç verir ve gürültüye karşı çok daha dayanıklı. Ayrıca kenarın yönünü
de verir; bu, Canny gibi sonraki adımlar için gereklidir.

## Sonuç

Laplacian'ı gürültülü görüntüde tek başına kullanmak pratik değil. Kenar tespiti için Gauss ile güçlü
bir ön yumuşatma şart. Bu birleşimin optimize edilmiş hali LoG'dur (madde 6, F1 0.705). Kenarın varlığı
ve gücü için Sobel/Prewitt, kenarın tam konumu için Laplacian'ın sıfır geçişleri daha bilgilendiricidir.
Bu yüzden ikisi çoğu zaman birlikte kullanılır.
