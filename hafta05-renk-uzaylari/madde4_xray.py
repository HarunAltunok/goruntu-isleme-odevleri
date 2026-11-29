# MADDE 4: HUMS X-ray veri setinin ThreadsRGB klasöründeki 5 görüntüyü gri tona çevirip
# güvenlik operatörleri için yeniden renklendirme ve orijinal renkli görüntüyle karşılaştırma.
#
# Veri: https://www.kaggle.com/datasets/orvile/hums-x-ray-dataset
# ThreadsRGB klasöründen 5 görüntü resimler/xray/ içine konmalı.
import glob
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from renk import bgr2gray, bgr2hsv

# ---------------------------------------------------------------- renk paleti
# Havalimanı tarayıcılarındaki standart gösterim (çift enerjili X-ray):
#   turuncu = organik (düşük atom numarası: plastik, gıda, patlayıcılar, uyuşturucu)
#   yeşil   = karışık / hafif inorganik (alüminyum, cam, tuzlar)
#   mavi    = metal (yüksek atom numarası: demir, bakır, silah parçaları)
#   siyah   = ışını hiç geçirmeyen (çok kalın ya da çok yoğun) bölgeler
# Gri görüntüde yalnızca zayıflama miktarı var; parlak = ışın kolay geçti (az madde),
# koyu = ışın çok zayıfladı (yoğun / kalın madde). Bu yüzden parlaklık aralıkları
# operatörlerin alışık olduğu bu sıraya eşlendi.
#               gri değer   (B, G, R)
PALET_NOKTALARI = [(0,      (0, 0, 0)),        # ışın geçmedi: siyah
                   (40,     (110, 30, 10)),    # çok yoğun: koyu mavi
                   (85,     (230, 120, 40)),   # metal: mavi
                   (130,    (60, 170, 60)),    # karışık: yeşil
                   (175,    (30, 140, 240)),   # organik: turuncu
                   (220,    (150, 210, 255)),  # ince organik: açık turuncu
                   (255,    (255, 255, 255))]  # boş alan: beyaz


def palet_tablosu():
    """256 x 3 renk tablosu: noktalar arası doğrusal geçiş."""
    x = [p[0] for p in PALET_NOKTALARI]
    tablo = np.zeros((256, 3), dtype=np.uint8)
    for k in range(3):
        tablo[:, k] = np.rint(np.interp(np.arange(256), x, [p[1][k] for p in PALET_NOKTALARI]))
    return tablo


def renklendir(gri, tablo):
    return tablo[gri]                       # her gri seviye tablodaki rengini alır


if __name__ == "__main__":
    yollar = sorted(sum([glob.glob(f"resimler/xray/*.{u}") for u in ("png", "jpg", "jpeg", "bmp")], []))[:5]
    if not yollar:
        raise SystemExit("resimler/xray/ klasörüne ThreadsRGB'den 5 görüntü koyun.")
    tablo = palet_tablosu()

    satirlar = [f"{'Görüntü':<28}{'boyut':>12}{'renk tonu uyumu':>18}{'ort. |ΔL|':>11}"]
    fig, eksen = plt.subplots(len(yollar), 4, figsize=(20, 4.2 * len(yollar)))
    eksen = np.atleast_2d(eksen)
    for i, yol in enumerate(yollar):
        orijinal = cv2.imread(yol)
        gri = bgr2gray(orijinal)
        renkli = renklendir(gri, tablo)
        ad = os.path.splitext(os.path.basename(yol))[0]
        cv2.imwrite(f"outputs/madde4_{ad}_gri.png", gri)
        cv2.imwrite(f"outputs/madde4_{ad}_renkli.png", renkli)

        # Karşılaştırma: renk tonu (H) aynı renk grubuna düşüyor mu? (yalnız doygun piksellerde)
        h_o, s_o = bgr2hsv(orijinal)[:, :, 0].astype(int), bgr2hsv(orijinal)[:, :, 1]
        h_r = bgr2hsv(renkli)[:, :, 0].astype(int)
        doygun = s_o > 60
        ton_farki = np.minimum(np.abs(h_o - h_r), 180 - np.abs(h_o - h_r))
        uyum = float(np.mean(ton_farki[doygun] < 20)) if doygun.any() else float("nan")
        lab_o = cv2.cvtColor(orijinal, cv2.COLOR_BGR2Lab).astype(float)
        lab_r = cv2.cvtColor(renkli, cv2.COLOR_BGR2Lab).astype(float)
        dL = np.abs(lab_o[:, :, 0] - lab_r[:, :, 0]).mean() * 100 / 255
        satirlar.append(f"{ad:<28}{orijinal.shape[1]:>6}x{orijinal.shape[0]:<5}{uyum * 100:>16.1f}%{dL:>11.2f}")

        eksen[i, 0].imshow(orijinal[:, :, ::-1]); eksen[i, 0].set_title(f"{ad}: orijinal (çift enerji)")
        eksen[i, 1].imshow(gri, cmap="gray"); eksen[i, 1].set_title("Gri (kendi bgr2gray)")
        eksen[i, 2].imshow(renkli[:, :, ::-1]); eksen[i, 2].set_title("Yeniden renklendirilmiş")
        eksen[i, 3].imshow(np.where(doygun, ton_farki, np.nan), cmap="magma", vmin=0, vmax=90)
        eksen[i, 3].set_title(f"Ton farkı (doygun pikseller), uyum %{uyum * 100:.0f}")
        for e in eksen[i]:
            e.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/madde4_xray_karsilastirma.png", dpi=70)

    # Paletin kendisi
    plt.figure(figsize=(10, 1.6))
    plt.imshow(np.repeat(tablo[None, :, ::-1], 30, axis=0), aspect="auto")
    plt.yticks([]); plt.xlabel("gri seviye (0 = ışın geçmedi, 255 = boş alan)")
    plt.title("Kullanılan palet: siyah → mavi (metal) → yeşil (karışık) → turuncu (organik) → beyaz")
    plt.tight_layout()
    plt.savefig("outputs/madde4_palet.png", dpi=90)

    print("\n".join(satirlar))
    with open("outputs/madde4_karsilastirma.txt", "w") as f:
        f.write("\n".join(satirlar) + "\n")
