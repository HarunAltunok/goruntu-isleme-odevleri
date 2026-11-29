# Hough Dönüşümü ile Doğru ve Çember Bulma

Rapor: **[rapor.pdf](rapor.pdf)**. Çıktı görüntüleri `outputs/` klasöründe.

| Madde | Dosya | Konu |
|---|---|---|
| 1 | [madde1.py](madde1.py) | OpenCV ile doğru bulma (`cv2.HoughLines`, `cv2.HoughLinesP`) |
| 2 | [madde2.py](madde2.py) | Hough doğru algoritmasının elle yazılması (oylama matrisi dahil) |
| 3 | [madde3.py](madde3.py) | OpenCV ile çember bulma (`cv2.HoughCircles`) |
| 4 | [madde4.py](madde4.py) | Hough çember algoritmasının elle yazılması |
| 5 | [madde5.py](madde5.py) | Yalnızca iç içe (aynı merkezli) çemberlerin bulunması |
| 6 | [madde6_colab.ipynb](madde6_colab.ipynb) | Hough oylamasının GPU'da çalıştırılması ve CPU ile süre karşılaştırması |

Test görüntüleri `resimler/` klasöründe.

## Çalıştırma

```bash
pip install opencv-python numpy matplotlib
python madde1.py
```

Madde 6 Google Colab'da GPU ile çalıştırılmak üzere hazırlandı.
