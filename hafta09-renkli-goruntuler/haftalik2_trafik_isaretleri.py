# HAFTALIK GÖREV 2: Kırmızı çember içeren trafik işaretlerinin farklı renk uzayları ve
# Hough çember dönüşümü ile tespiti.
#
# Veri: https://www.kaggle.com/datasets/tabishalam0/traffic-signs-dataset-germany-uk-usa
#   python haftalik2_trafik_isaretleri.py --veri <zip'ten çıkan dataset klasörü>
#
# Yöntem:
#  1) Kırmızı piksel maskesi (RGB, HSV, Lab ve YCrCb uzaylarında ayrı ayrı)
#  2) Maske temizlenip yumuşatılır, Hough çember dönüşümü aday çemberleri bulur
#  3) Doğrulama: adayın çevresinin en az %55'i kırmızı olmalı (kırmızı halka / disk)
import argparse
import glob
import os
import time
import cv2
import numpy as np

# Sınıf -> kırmızı çember içeriyor mu? (ülkeye göre değişiyor)
#  Almanya / İngiltere: hız limitleri, girilmez, park yasağı, U dönüşü yasağı kırmızı çerçeveli daire
#  ABD: hız limiti beyaz dikdörtgen (kırmızı yok); park ve U dönüşü yasağında kırmızı çember-çizgi sembolü
KIRMIZI_CEMBERLI = {
    "Germany": {"speed_limit_30", "speed_limit_50", "speed_limit_80", "no_entry", "no_parking", "no_u_turn"},
    "United_Kingdom": {"speed_limit_30", "speed_limit_50", "speed_limit_80", "no_entry", "no_parking", "no_u_turn"},
    "United_States": {"no_entry", "no_parking", "no_u_turn"},
}


# ---------------------------------------------------------------- renk uzaylarında kırmızı
def kirmizi_rgb(r):
    b, g, rr = [r[:, :, i].astype(np.int32) for i in range(3)]
    return (rr > 100) & (rr > 1.6 * g) & (rr > 1.6 * b)


def kirmizi_hsv(r):
    # Kırmızı tonu 0° etrafında: H 0-10 ya da 165-179 (ikiye bölünmüş aralık)
    h, s, v = cv2.split(cv2.cvtColor(r, cv2.COLOR_BGR2HSV))
    return ((h <= 10) | (h >= 165)) & (s >= 90) & (v >= 60)


def kirmizi_lab(r):
    # a* kanalı yeşil(-)/kırmızı(+) ekseni; 8 bitte a = a* + 128
    L, a, b = cv2.split(cv2.cvtColor(r, cv2.COLOR_BGR2Lab))
    return (a >= 155) & (L >= 30)


def kirmizi_ycrcb(r):
    # Cr = kırmızı - parlaklık farkı
    _, cr, cb = cv2.split(cv2.cvtColor(r, cv2.COLOR_BGR2YCrCb))
    return (cr >= 160) & (cb <= 130)


UZAYLAR = {"RGB": kirmizi_rgb, "HSV": kirmizi_hsv, "Lab": kirmizi_lab, "YCrCb": kirmizi_ycrcb}


def kirmizi_cemberleri_bul(resim, kirmizi_fonksiyonu):
    maske = kirmizi_fonksiyonu(resim).astype(np.uint8) * 255
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    yumusak = cv2.GaussianBlur(maske, (7, 7), 2)
    adaylar = cv2.HoughCircles(yumusak, cv2.HOUGH_GRADIENT, dp=1, minDist=30, param1=100, param2=22,
                               minRadius=12, maxRadius=min(resim.shape[:2]) // 2)
    bulunan = []
    if adaylar is not None:
        acilar = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        bant = cv2.dilate(maske, np.ones((5, 5), np.uint8))     # ±2 piksel tolerans
        for x, y, r in adaylar[0]:
            px = np.clip(np.rint(x + r * np.cos(acilar)).astype(int), 0, resim.shape[1] - 1)
            py = np.clip(np.rint(y + r * np.sin(acilar)).astype(int), 0, resim.shape[0] - 1)
            if np.mean(bant[py, px] > 0) >= 0.55:               # çevrenin çoğu kırmızı mı?
                bulunan.append((int(x), int(y), int(r)))
    return bulunan, maske


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="dataset klasörü (sinif/ulke/*.jpg)")
    a = ap.parse_args()
    yollar = sorted(glob.glob(os.path.join(a.veri, "*", "*", "*.jp*g")))
    print(f"{len(yollar)} görüntü")

    sonuclar = {u: [] for u in UZAYLAR}           # (sınıf, ülke, beklenen, bulundu)
    sureler = {u: 0.0 for u in UZAYLAR}
    ornekler = []
    for i, yol in enumerate(yollar):
        sinif, ulke = yol.split(os.sep)[-3], yol.split(os.sep)[-2]
        beklenen = sinif in KIRMIZI_CEMBERLI.get(ulke, set())
        resim = cv2.imread(yol)
        if resim is None:
            continue
        for uzay, f in UZAYLAR.items():
            t0 = time.perf_counter()
            cemberler, maske = kirmizi_cemberleri_bul(resim, f)
            sureler[uzay] += time.perf_counter() - t0
            sonuclar[uzay].append((sinif, ulke, beklenen, len(cemberler) > 0))
            if uzay == "HSV" and i % 53 == 0 and len(ornekler) < 24:
                ornekler.append((resim, maske, cemberler, sinif, ulke, beklenen))

    satirlar = ["Etiket: sınıf/ülke kırmızı çemberli işaret mi (veri seti web'den toplanmış, görüntü düzeyinde etiket gürültülü)",
                "", f"{'Uzay':<7}{'kesinlik':>10}{'duyarlılık':>12}{'F1':>8}{'doğruluk':>10}{'ms/görüntü':>12}"]
    for uzay, s in sonuclar.items():
        b = np.array([x[2] for x in s]); t = np.array([x[3] for x in s])
        tp, fp, fn = np.sum(b & t), np.sum(~b & t), np.sum(b & ~t)
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        satirlar.append(f"{uzay:<7}{p:10.3f}{r:12.3f}{2 * p * r / max(p + r, 1e-9):8.3f}{np.mean(b == t):10.3f}"
                        f"{sureler[uzay] / len(s) * 1000:12.2f}")
    # Sınıf / ülke bazında HSV tespit oranı
    satirlar += ["", "HSV: sınıf/ülke bazında 'kırmızı çember bulundu' oranı (beklenen: + çemberli, - çembersiz)"]
    gruplar = {}
    for sinif, ulke, b, t in sonuclar["HSV"]:
        gruplar.setdefault((sinif, ulke, b), []).append(t)
    for (sinif, ulke, b), t in sorted(gruplar.items(), key=lambda k: (not k[0][2], k[0][0], k[0][1])):
        satirlar.append(f"  {'+' if b else '-'} {sinif:<20}{ulke:<16}%{np.mean(t) * 100:5.1f}  ({len(t)} görüntü)")
    print("\n".join(satirlar))
    with open("outputs/haftalik2_trafik_sonuclar.txt", "w") as f:
        f.write("\n".join(satirlar) + "\n")

    # Örnek görüntüler: çemberler çizili, beklenen etiket başlıkta
    kutular = []
    for resim, maske, cemberler, sinif, ulke, beklenen in ornekler:
        g = resim.copy()
        for x, y, r in cemberler:
            cv2.circle(g, (x, y), r, (0, 255, 0), 3)
        m = cv2.cvtColor(maske, cv2.COLOR_GRAY2BGR)
        kutu = np.hstack([cv2.resize(g, (160, 160)), cv2.resize(m, (160, 160))])
        dogru = beklenen == (len(cemberler) > 0)
        cv2.putText(kutu, f"{sinif[:14]} {ulke[:2]} {'+' if beklenen else '-'}", (3, 14), 0, 0.42, (255, 255, 255), 3)
        cv2.putText(kutu, f"{sinif[:14]} {ulke[:2]} {'+' if beklenen else '-'}", (3, 14), 0, 0.42, (0, 0, 0), 1)
        cv2.rectangle(kutu, (0, 0), (319, 159), (0, 200, 0) if dogru else (0, 0, 255), 3)
        kutular.append(kutu)
    while len(kutular) % 4:
        kutular.append(np.zeros_like(kutular[0]))
    cv2.imwrite("outputs/haftalik2_ornekler.png",
                np.vstack([np.hstack(kutular[i:i + 4]) for i in range(0, len(kutular), 4)]))


if __name__ == "__main__":
    main()
