# Hafta 1 – Görüntü İşlemeye Giriş

| Görev | Dosya |
|---|---|
| Google Colab üzerinde CUDA destekli OpenCV kurulumu | [colab_cuda_opencv.ipynb](colab_cuda_opencv.ipynb) |
| C++ ile bir dizindeki görüntüleri okuyup 1024x768'e boyutlandırma | [boyutlandir.cpp](boyutlandir.cpp), [CMakeLists.txt](CMakeLists.txt) |

## 1. Colab'da CUDA destekli OpenCV

Colab'ın hazır `opencv-python` paketi CUDA desteği olmadan geliyor
(`cv2.cuda.getCudaEnabledDeviceCount() == 0`). Defter OpenCV'yi `opencv_contrib` ile birlikte
kaynak koddan derliyor:

1. GPU ve CUDA sürümü kontrolü (`nvidia-smi`, `nvcc`).
2. Derleme araçları, OpenCV 4.10.0 ve opencv_contrib kaynak kodu.
3. CMake ayarları: `WITH_CUDA=ON`, `CUDA_ARCH_BIN=7.5` (yalnız T4 mimarisi, derleme süresini
   kısaltır), `BUILD_LIST` ile sadece gereken modüller (`core`, `imgproc`, `imgcodecs`,
   `cudaarithm`, `cudaimgproc`, `cudawarping`, `cudafilters`, `python3`), `OPENCV_GENERATE_PKGCONFIG=ON`.
4. Ninja ile derleme ve kurulum. Hazır gelen CUDA'sız `opencv-python` kaldırılır.
5. Doğrulama: `cv2.cuda.getCudaEnabledDeviceCount() > 0` ve cihaz bilgisi.
6. GPU testi: `resimler/` klasöründeki görüntüler `cv2.cuda.resize` ile 1024x768'e getirilir,
   CPU sonucu ve süresiyle karşılaştırılır.
7. Bu klasördeki C++ programı yeni kurulan OpenCV ile derlenip çalıştırılır.
8. İsteğe bağlı: kurulan dosyalar Drive'a arşivlenir, sonraki oturumda derlemeden geri yüklenir.

## 2. C++ ile boyutlandırma

[boyutlandir.cpp](boyutlandir.cpp):

```bash
g++ -std=c++17 -O2 boyutlandir.cpp -o boyutlandir $(pkg-config --cflags --libs opencv4)
./boyutlandir resimler cikti            # varsayılan 1024x768
./boyutlandir resimler cikti 640 480    # istenirse farklı boyut
```

ya da CMake ile:

```bash
cmake -B build && cmake --build build
./build/boyutlandir resimler cikti
```

Program şunları yapar:
- Giriş klasöründeki dosyaları `std::filesystem` ile dolaşır. Uzantısı görüntü olmayanları
  (örneğin `not_resim.txt`) atlar, okunamayan dosyaları raporlayıp devam eder.
- Her görüntüyü `cv::imread(..., IMREAD_UNCHANGED)` ile okur; gri, renkli ve alfa kanallı görüntüler
  korunur.
- **Küçültürken `INTER_AREA`, büyütürken `INTER_CUBIC`** kullanır. `INTER_AREA` piksel alanlarının
  ortalamasını aldığı için küçültmede örtüşmeyi (aliasing, moiré) önler. Büyütmede ise kübik
  interpolasyon doğrusal olandan daha yumuşak sonuç verir.
- Sonucu aynı adla çıkış klasörüne yazar. Her dosya için eski ve yeni boyutu, yöntemi ve süreyi
  yazdırır.

Test klasörü [resimler/](resimler) farklı boyut ve formatlarda görüntüler içeriyor:

| Dosya | Boyut | Not |
|---|---|---|
| astronot.png | 512x512 | renkli, büyütülecek |
| hubble.png | 1000x872 | renkli; genişlik küçülür, yükseklik büyür |
| kahve.jpg | 600x400 | renkli, büyütülecek |
| kamera.bmp | 512x512 | tek kanallı (gri) |
| retina.jpg | 1411x1411 | renkli, küçültülecek |
| not_resim.txt | – | görüntü değil, atlanmalı |

Hedef 1024x768 (4:3) olduğu için kare ya da farklı oranlı görüntüler oranı korunmadan
gerilir. Ödevin istediği sabit çözünürlük bu. Oran korunmak istenirse kenarlara dolgu
(letterbox) eklenebilir.
