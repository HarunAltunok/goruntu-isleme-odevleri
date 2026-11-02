# Sinüs Sinyali, Gürültü, DFT ve Frekans Uzayında Filtreleme

Ödevin 10 maddesinin tamamı tek bir Jupyter defterinde: **[odev_sinus_gurultu.ipynb](odev_sinus_gurultu.ipynb)**.
Her madde için kod, grafik ve yorum defterin içinde. Grafikler ayrıca `outputs/` klasöründe PNG olarak duruyor.

| Madde | Konu | Çıktılar |
|---|---|---|
| 1 | Vektörü sinüs ile doldurma (faz, genlik, frekans/periyot; boyut 2'nin kuvveti) | `madde1_*` |
| 2 | Genliğe ve orana göre gürültü ekleme | `madde2_*` |
| 3 | Gauss ve medyan filtrelerle temizleme, yorum | `madde3_*` |
| 4 | DFT ile harmonik vektörü (gürültüsüz / gürültülü) | `madde4_*` |
| 5 | 50 Hz (A=12) ve 30 Hz (A=5) gürültülü sinyaller, toplamları ve DFT'leri | `madde5_*` |
| 6 | Eşik değerli frekans filtresi ile sinyali yeniden üretme | `madde6_*` |
| 7 | 2 boyutlu DFT ve harmonik matrisi | `madde7_*` |
| 8 | Resme Gauss ve tuz-biber gürültüsü, harmonik matrislerinin karşılaştırılması | `madde8_*` |
| 9 | Ters DFT ile geri dönüş, ZNCC ve diğer benzerlik metrikleri | `madde9_*` |
| 10 | Low-pass, high-pass, band-pass ve band-reject filtreleri | `madde10_*` |

DFT, ters DFT, 2B DFT, ZNCC ve frekans maskeleri elle yazıldı; `np.fft` yalnızca doğrulama için kullanıldı.

## Çalıştırma

```bash
pip install -r requirements.txt
jupyter notebook odev_sinus_gurultu.ipynb
```
