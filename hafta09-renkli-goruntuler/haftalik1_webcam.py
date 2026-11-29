# HAFTALIK GÖREV 1: Web kamerasında hareketli bölgeyi bulma, kalanı arka plan sayma ve
# yalnızca hareketli bölge (ROI) içinde insan tenini tespit edip renklendirme.
#
#   python haftalik1_webcam.py                          # web kamerası (q ile çıkış)
#   python haftalik1_webcam.py --video test.mp4 --kaydet cikti.mp4 --gosterme
import argparse
import cv2
import numpy as np
from renk9 import ten_ycrcb, ten_hsv, temizle

FARK_ESIGI = 25          # iki kare arasında bu kadar değişen piksel "hareketli"
MIN_HAREKET = 0.005      # karenin en az %0.5'i hareket etmeli (kamera gürültüsünü yok say)
KENAR_PAYI = 20          # ROI'yi biraz genişlet (yüzün kenarları kaçmasın)


def hareket_maskesi(onceki_gri, gri):
    """Ardışık iki karenin farkı -> eşik -> küçük boşlukları doldurmak için genişletme."""
    fark = cv2.absdiff(onceki_gri, gri)
    _, maske = cv2.threshold(fark, FARK_ESIGI, 255, cv2.THRESH_BINARY)
    return cv2.dilate(maske, np.ones((9, 9), np.uint8), iterations=2)


def roi_bul(maske):
    """Yeterince piksel hareket ettiyse hareketli konturları kapsayan dikdörtgeni döndürür."""
    if np.count_nonzero(maske) < MIN_HAREKET * maske.size:
        return None
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    buyukler = [k for k in konturlar if cv2.contourArea(k) > 0.001 * maske.size]
    if not buyukler:
        return None
    x, y, w, h = cv2.boundingRect(np.vstack(buyukler))
    H, W = maske.shape
    return (max(x - KENAR_PAYI, 0), max(y - KENAR_PAYI, 0),
            min(x + w + KENAR_PAYI, W), min(y + h + KENAR_PAYI, H))


def kareyi_isle(kare, onceki_gri):
    gri = cv2.GaussianBlur(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (21, 21), 0)
    cikti = cv2.cvtColor(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) // 2   # arka plan: koyu gri
    roi, ten_sayisi = None, 0
    if onceki_gri is not None:
        roi = roi_bul(hareket_maskesi(onceki_gri, gri))
    if roi is not None:
        x0, y0, x1, y1 = roi
        parca = kare[y0:y1, x0:x1]
        ten = temizle(ten_ycrcb(parca) & ten_hsv(parca))     # iki renk uzayının ortak kararı
        renkli = parca.copy()
        renkli[ten] = (0.4 * parca[ten] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)  # ten: yeşil
        cikti[y0:y1, x0:x1] = renkli                          # ROI renkli, dışı arka plan
        cv2.rectangle(cikti, (x0, y0), (x1, y1), (0, 255, 255), 2)
        ten_sayisi = int(ten.sum())
    yazi = f"ROI: {'yok (hareket yok)' if roi is None else f'{roi[2] - roi[0]}x{roi[3] - roi[1]}'}  ten: {ten_sayisi} px"
    cv2.putText(cikti, yazi, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cikti, gri, roi, ten_sayisi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="kamera yerine video dosyası")
    ap.add_argument("--kaydet", help="sonucu video olarak kaydet")
    ap.add_argument("--gosterme", action="store_true", help="pencere açma (test için)")
    a = ap.parse_args()

    kaynak = cv2.VideoCapture(a.video if a.video else 0)
    if not kaynak.isOpened():
        raise SystemExit("Kamera/video açılamadı.")
    yazici, onceki, sayac, roi_sayisi = None, None, 0, 0
    while True:
        tamam, kare = kaynak.read()
        if not tamam:
            break
        cikti, onceki, roi, ten = kareyi_isle(kare, onceki)
        sayac += 1
        roi_sayisi += roi is not None
        if a.kaydet:
            if yazici is None:
                yazici = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"), 25, cikti.shape[1::-1])
            yazici.write(cikti)
        if not a.gosterme:
            cv2.imshow("Hareket + ten (q: cikis)", cikti)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    kaynak.release()
    if yazici:
        yazici.release()
    cv2.destroyAllWindows()
    print(f"{sayac} kare işlendi, {roi_sayisi} karede hareketli bölge bulundu")


if __name__ == "__main__":
    main()
