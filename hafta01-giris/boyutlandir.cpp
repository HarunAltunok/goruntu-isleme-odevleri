// Hafta 1 – Bir dizindeki tüm görüntü dosyalarını okuyup 1024x768'e boyutlandırma (C++ / OpenCV)
//
// Derleme:  g++ -std=c++17 -O2 boyutlandir.cpp -o boyutlandir $(pkg-config --cflags --libs opencv4)
//      ya da: cmake -B build && cmake --build build
// Kullanım: ./boyutlandir <giriş_klasörü> <çıkış_klasörü> [genişlik=1024] [yükseklik=768]

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Uzantısı bilinen bir görüntü formatı mı? (büyük/küçük harf duyarsız)
static bool goruntuMu(const fs::path& yol) {
    static const std::set<std::string> uzantilar = {".jpg", ".jpeg", ".png", ".bmp",
                                                     ".tif", ".tiff", ".webp", ".ppm", ".pgm"};
    std::string uzanti = yol.extension().string();
    std::transform(uzanti.begin(), uzanti.end(), uzanti.begin(), ::tolower);
    return uzantilar.count(uzanti) > 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Kullanım: " << argv[0] << " <giriş_klasörü> <çıkış_klasörü> [genişlik] [yükseklik]\n";
        return 1;
    }
    const fs::path giris = argv[1];
    const fs::path cikis = argv[2];
    const int genislik = argc > 3 ? std::stoi(argv[3]) : 1024;
    const int yukseklik = argc > 4 ? std::stoi(argv[4]) : 768;

    if (!fs::is_directory(giris)) {
        std::cerr << "Giriş klasörü bulunamadı: " << giris << "\n";
        return 1;
    }
    fs::create_directories(cikis);

    // 1) Klasördeki görüntü dosyalarını topla (alfabetik sırayla)
    std::vector<fs::path> dosyalar;
    for (const auto& oge : fs::directory_iterator(giris)) {
        if (oge.is_regular_file() && goruntuMu(oge.path())) dosyalar.push_back(oge.path());
    }
    std::sort(dosyalar.begin(), dosyalar.end());
    std::cout << dosyalar.size() << " görüntü bulundu, hedef boyut " << genislik << "x" << yukseklik << "\n";

    int basarili = 0;
    const auto toplamBaslangic = std::chrono::steady_clock::now();
    for (const auto& yol : dosyalar) {
        // 2) Oku (renkli; alfa kanalı ve 16 bit derinlik korunur)
        cv::Mat resim = cv::imread(yol.string(), cv::IMREAD_UNCHANGED);
        if (resim.empty()) {
            std::cerr << "  [atlandı] okunamadı: " << yol.filename() << "\n";
            continue;
        }

        // 3) Boyutlandır. Küçültürken INTER_AREA (örtüşmeyi/aliasing'i önler),
        //    büyütürken INTER_CUBIC (daha yumuşak) kullanılır.
        const bool kucultme = resim.cols > genislik || resim.rows > yukseklik;
        const int yontem = kucultme ? cv::INTER_AREA : cv::INTER_CUBIC;
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat yeni;
        cv::resize(resim, yeni, cv::Size(genislik, yukseklik), 0, 0, yontem);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // 4) Aynı adla çıkış klasörüne kaydet
        const fs::path hedef = cikis / yol.filename();
        if (!cv::imwrite(hedef.string(), yeni)) {
            std::cerr << "  [hata] yazılamadı: " << hedef << "\n";
            continue;
        }
        ++basarili;
        std::cout << "  " << yol.filename().string() << ": " << resim.cols << "x" << resim.rows << " -> "
                  << yeni.cols << "x" << yeni.rows << " (" << (kucultme ? "INTER_AREA" : "INTER_CUBIC")
                  << ", " << ms << " ms)\n";
    }
    const double toplamMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - toplamBaslangic).count();
    std::cout << basarili << "/" << dosyalar.size() << " görüntü kaydedildi: " << cikis
              << " (toplam " << toplamMs << " ms, okuma ve yazma dahil)\n";
    return basarili == static_cast<int>(dosyalar.size()) ? 0 : 2;
}
