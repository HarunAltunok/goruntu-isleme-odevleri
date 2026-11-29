# Canny Kenar Tespit Algoritması: Adım Adım Analiz ve Deneysel Gözlemler

## Giriş
Canny kenar tespit algoritması, bir görüntüdeki gürültüyü bastırırken gerçek nesne sınırlarını en ince ve kesintisiz formda çıkarmayı amaçlayan çok aşamalı bir yöntemdir. Tek bir filtre veya eşik değeri kullanmak gürültü hassasiyeti ya da kenar kopmalarına yol açtığı için algoritma birbirini tamamlayan 4 temel adımdan oluşur: gürültü bastırma, gradyan hesaplama, maksimum olmayanların bastırılması (NMS) ve histerezis eşikleme. Her adım bir sonrakinin doğru çalışması için gerekli ön koşulu hazırlar.

---

## 1. Gürültü Bastırma (5x5 Gauss Yumuşatma)

* **Bu adım ne yapıyor?**
  Görüntüdeki her pikselin değerini, çevresindeki komşu piksellerin Gauss dağılımına göre hesaplanan ağırlıklı ortalamasıyla günceller. Merkezdeki piksele en yüksek ağırlık verilirken, merkezden uzaklaştıkça komşuların etkisi azalır; böylece görüntünün ana yapısı korunurken ani piksel sıçramaları yumuşatılır.

* **Bu adım olmasaydı ne olurdu?**
  Bir sonraki adımda parlaklık değişimini bulmak için türev (gradyan) alınır. Türev işlemi yüksek frekanslı değişimleri büyütür; gürültü de tıpkı gerçek kenarlar gibi ani bir parlaklık değişimi olduğundan, yumuşatma yapılmadığında görüntüdeki her gürültü noktası kenar olarak algılanır. 
  Kendi verilerimizde, her yöntem için en iyi eşiğin seçildiği OpenCV Canny karşılaştırmasında (Madde 7) Gauss olmadan F1 skoru **0.853** iken Gauss uygulandığında **0.977**'ye çıkmıştır. Sabit 40/100 eşikleriyle çalışan kendi Canny gerçeklememizde (Deney 3) fark çok daha büyüktür: Gauss olmadan F1 **0.055**, Gauss ile **0.924**. Bu deneyde algoritma neredeyse tüm gerçek kenarları yakalasa da (duyarlılık 1.000), gürültü yüzünden yanlış pozitif (sahte kenar) sayısı patlama yapmakta ve kesinlik (precision) **0.029**'a düşmektedir.

* **Senin deneyinde ne gördün?**
  * **Adım Atlama (Gauss YOK):** Deney 3 görselinde (`Gauss YOK (sentetik)`), arka plandaki rastgele gürültülerin tamamı kenar olarak işaretlenmiş ve geometrik şekiller gürültü bulutu içinde kaybolmuştur. Fotoğrafta ise toplam kenar pikseli 30.586'dan **43.631**'e fırlamıştır.
  * **$\sigma$ Parametresi Değişimi (Deney 1):** $\sigma = 0.5$ seçildiğinde yumuşatma yetersiz kalmış, saç ve yüz kıvrımlarında yoğun gürültü oluşmuş (40.868 piksel) ve sentetik F1 skoru **0.063**'te kalmıştır. $\sigma = 1.0$ ve $\sigma = 1.4$ değerlerinde gürültü temizlenip ana hatlar netleşirken (F1: **0.979** ve **0.924**), $\sigma = 3.0$ yapıldığında görüntü aşırı bulanıklaşmış, göz ve dudak çevresindeki ince detaylar kaybolmuş ve kenar pikseli **28.108**'e gerilemiştir. Ayrıca çekirdek 5x5 olduğu için merkezden en fazla 2 piksel uzağa bakılabilmektedir; $\sigma = 3.0$ için bu, Gauss eğrisinin yalnızca ±0.67σ'lık kısmıdır ve filtre Gauss'tan çok düz bir ortalama filtresine yaklaşır. Büyük $\sigma$ kullanılacaksa çekirdek boyutunun da yaklaşık $6\sigma$ olacak şekilde büyütülmesi gerekir.

---

## 2. Sobel ile Gradyan Hesaplama

* **Bu adım ne yapıyor?**
  Yumuşatılmış görüntü üzerinde yatay ($G_x$) ve dikey ($G_y$) yönlerdeki parlaklık değişimlerini (türevleri) hesaplar. Bu iki bileşenden her piksel için kenarın şiddetini gösteren **gradyan büyüklüğü** ($G = \sqrt{G_x^2 + G_y^2}$) ve kenarın dik doğrultusunu gösteren **gradyan yönü** ($\theta = \text{atan2}(G_y, G_x)$) elde edilir. Sobel çekirdeğinin merkez satır/sütunundaki `2` ağırlığı, türev alırken merkeze ağırlık veren bir yerel yumuşatma da yapar; bu sayede gradyan yönü, özellikle çapraz kenarlarda, Prewitt operatörüne göre daha doğru hesaplanır ve bu da NMS adımı için önemlidir.

* **Bu adım olmasaydı ne olurdu?**
  Kenar, görüntünün parlaklığının en hızlı değiştiği bölgedir; gradyan hesaplanmazsa kenar adaylarının nerede bulunduğu ve ne kadar güçlü olduğu belirlenemez. Daha da önemlisi, bu adımda üretilen **gradyan yönü ($\theta$)** bilgisi bir sonraki aşama olan NMS için zorunludur. Sadece büyüklük bilgisi olsaydı piksellerin hangi doğrultuda karşılaştırılacağı bilinemez ve NMS adımı uygulanamazdı.

* **Senin deneyinde ne gördün?**
  Sobel çıktısı doğrudan incelendiğinde (NMS öncesi aşama), parlaklık geçişlerinin tek bir piksel çizgisi yerine birkaç piksel genişliğinde kalın şeritler halinde oluştuğu görüldü. Özellikle astronotun kask çerçevesi ve kıyafet kıvrımlarında gradyan büyüklüğü yüksek değerler üretirken, düz arka plan bölgelerinde sıfıra yakın kaldı.

---

## 3. Non-Maximum Suppression (NMS - Maksimum Olmayanların Bastırılması)

* **Bu adım ne yapıyor?**
  Gradyan haritasındaki her pikseli, hesaplanan gradyan yönündeki ($\theta$) iki komşusuyla karşılaştırır. Eğer merkez piksel bu iki komşusundan daha büyük değilse değeri sıfırlanır; yalnızca yerel maksimum olan pikseller korunur. Pikseller ayrık bir 2B ızgara (grid) üzerinde yer aldığı ve her pikselin yalnızca 8 komşusu bulunduğu için, sürekli açı değerleri ızgara doğrultularına karşılık gelen **0°, 45°, 90° ve 135°** olmak üzere 4 ana yöne yuvarlanır.

* **Bu adım olmasaydı ne olurdu?**
  Sobel operatörü kenarları birkaç piksel kalınlığında bir "sırt" veya "tepe" şeklinde çıkarır. NMS olmasaydı kenarlar 1 piksel inceliğine indirgenemez, nesne sınırları kalın ve bulanık şeritler halinde kalırdı. Ayrıca gradyan yönü yanlış hesaplanırsa (kenara dik değil de paralel bakılırsa), yerel maksimum karşılaştırması hatalı komşularla yapılacağından gerçek kenar pikselleri sıfırlanarak kenarın kendisi silinirdi.

* **Senin deneyinde ne gördün?**
  * `odev_canny_yakin_plan.png` karşılaştırmasında NMS öncesi kalın ve yayvan olan beyaz hatların, NMS sonrasında keskin ve **1 piksel genişliğinde** tekil çizgilere dönüştüğü net biçimde gözlemlendi.
  * **Adım Atlama (NMS YOK):** Deney 3'te NMS adımı atlanıp gradyan büyüklüğü doğrudan histereze verildiğinde, fotoğraftaki kenar pikseli sayısı 30.586'dan **173.074**'e (yaklaşık 5.6 katına) çıktı. Görselde astronotun yüz hatları ve geometrik şekillerin kenarları kalın, parlayan şeritlere dönüştü ve kenar lokalizasyonu bozulduğu için sentetik kesinlik değeri 1.000'den **0.778**'e düştü.

---

## 4. Histerezis Eşikleme

* **Bu adım ne yapıyor?**
  Kenar adaylarını sınıflandırmak için biri düşük ($T_{\text{low}}$), biri yüksek ($T_{\text{high}}$) olmak üzere iki eşik değeri kullanır:
  1. $G > T_{\text{high}}$ olan pikseller **kesin (güçlü) kenar** kabul edilir.
  2. $G < T_{\text{low}}$ olan pikseller tamamen elenir.
  3. İki eşik arasında kalan **zayıf kenar** pikselleri ise yalnızca 8 komşuluk üzerinden güçlü bir kenar pikseline bağlıysa korunur, tek başına duruyorsa gürültü sayılarak atılır.

* **Bu adım olmasaydı ne olurdu?**
  Tek bir eşik değeri kullanıldığında kaçınılmaz bir ikilem ortaya çıkar: Eşik yüksek seçilirse gerçek kenarların kontrastı düşen kısımları kopar ve çizgiler kesik kesik olur; eşik düşük seçilirse bu kez arka plandaki gürültüler de kenar olarak kabul edilir. Histerezis, gerçek kenarların sürekliliği ile gürültünün izole yapısını ayırt ederek bu ikilemi çözer.

* **Senin deneyinde ne gördün?**
  * `odev_canny_adimlar.png` görselinde, tek başına kalan gri piksellerin elendiği, buna karşın güçlü kenarların ucuna tutunan sarı piksellerin kurtarılarak kopuk çizgilerin birleştirildiği gözlemlendi.
  * **Eşik Değişimi (Deney 2):** `(10, 30)` ve `(20, 50)` gibi düşük eşiklerde yüz ve kıyafet üzerindeki en ufak doku farkları bile kenar sayıldı (59.579 ve 47.551 piksel; F1: **0.049** ve **0.779**). `(80, 200)` gibi yüksek eşiklerde ise gürültü tamamen sıfırlansa da astronotun yüz hatları ve sentetik daire kenarları ciddi oranda koptu (duyarlılık **0.484**'e, F1 **0.653**'e düştü). En dengeli sonuç `(40, 100)` çiftinde (F1: **0.924**) elde edildi.
  * **Adım Atlama (Histerezis YOK):** Tek yüksek eşik (`100`) kullanıldığında zayıf kenarlar kurtarılamadığı için sentetik dairede kesik çizgiler oluştu (kenar pikseli **20.964**, duyarlılık **0.765**). Tek düşük eşik (`40`) kullanıldığında ise zayıf gürültü pikselleri elenemediği için hem fotoğrafta hem sentetik zeminde noktasal gürültüler ortaya çıktı (kenar pikseli **42.476**, kesinlik **0.600**).

---

## Sonuç: Adımlar Birbirine Nasıl Bağlı?
Canny algoritmasındaki dört adım bağımsız filtreler değil, birbirinin çıktısına bağımlı bir boru hattı (pipeline) oluşturur: **Gauss yumuşatma**, bir sonraki adımdaki **Sobel türev operatörünün** gürültüyü kenar sanmasını engeller. **Sobel**, yalnızca kenar şiddetini değil, **NMS** adımının hangi doğrultuda inceleme yapacağını belirleyen yön bilgisini üretir. **NMS**, kalın gradyan sırtlarını tek piksele indirgeyerek **histerezis eşiklemenin** yalnızca gerçek kenar zincirleri üzerinde bağlantı takibi yapmasını sağlar. Deney 3'te görüldüğü üzere bu halkalardan herhangi biri çıkarıldığında ya gürültü patlaması (Gauss/düşük eşik yokluğu), ya kenar kalınlaşması (NMS yokluğu) ya da çizgi kopmaları (histerezis yokluğu) meydana gelerek algoritmanın bütünlüğü bozulmaktadır.
