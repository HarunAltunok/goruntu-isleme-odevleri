# Hafta 9 ortak fonksiyonlar: HSI dönüşümü ve ten rengi kuralları (OpenCV düzeni: B, G, R)
import cv2
import numpy as np


def bgr2hsi(resim):
    """HSI (Hue, Saturation, Intensity) - OpenCV'de hazır yok, formülden:
        I = (R + G + B) / 3
        S = 1 - 3 * min(R, G, B) / (R + G + B)
        H = arccos( ((R-G) + (R-B)) / (2 * sqrt((R-G)^2 + (R-B)(G-B))) ),  B > G ise 360 - H
    Kaydedilebilmesi için H [0,360) -> [0,255], S [0,1] -> [0,255] ölçeklenir."""
    b, g, r = [resim[:, :, i].astype(np.float64) / 255 for i in range(3)]
    toplam = r + g + b
    i = toplam / 3
    s = np.where(toplam > 0, 1 - 3 * np.minimum(np.minimum(r, g), b) / np.maximum(toplam, 1e-12), 0)
    pay = 0.5 * ((r - g) + (r - b))
    payda = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-12
    h = np.degrees(np.arccos(np.clip(pay / payda, -1, 1)))
    h = np.where(b > g, 360 - h, h)
    h = np.where(s == 0, 0, h)                        # gri pikselde ton tanımsız
    return np.dstack([h / 360 * 255, s * 255, i * 255]).round().astype(np.uint8)


# ---------------------------------------------------------------- ten rengi kuralları
def ten_rgb(resim):
    """Peer ve ark. (2003) gün ışığı kuralı, doğrudan RGB'de:
    R > 95, G > 40, B > 20, max - min > 15, |R - G| > 15, R > G, R > B"""
    b, g, r = [resim[:, :, i].astype(np.int32) for i in range(3)]
    en_buyuk = np.maximum(np.maximum(r, g), b)
    en_kucuk = np.minimum(np.minimum(r, g), b)
    return ((r > 95) & (g > 40) & (b > 20) & (en_buyuk - en_kucuk > 15)
            & (np.abs(r - g) > 15) & (r > g) & (r > b))


def ten_ycrcb(resim):
    """Chai ve Ngan (1999): 133 <= Cr <= 173, 77 <= Cb <= 127 (Y kullanılmaz -> ışıktan bağımsız)"""
    ycrcb = cv2.cvtColor(resim, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


def ten_hsv(resim):
    """Ten tonu kırmızı-turuncu: H 0-40° (OpenCV'de 0-20) ya da 340-360° (170-179).
    Doygunluk orta düzeyde: S 30-150 (0.12-0.59). Gri/bej arka plan (S < 30) ve çok doygun
    turuncu kumaş (S > 150) bu aralığın dışında kalır. Karanlık pikseller hariç (V >= 80).
    Eşikler test görüntüsünde yüz, giysi ve arka plandan alınan örneklerle ayarlandı."""
    hsv = cv2.cvtColor(resim, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (((h <= 20) | (h >= 170)) & (s >= 30) & (s <= 150) & (v >= 80))


def temizle(maske, boyut=5):
    """Küçük gürültüleri sil, delikleri kapat (morfolojik açma + kapama)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))
    m = cv2.morphologyEx(maske.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) > 0


def ten_disini_kirmizi_yap(resim, maske):
    cikti = resim.copy()
    cikti[~maske] = (0, 0, 255)                      # BGR: tam kırmızı
    return cikti
