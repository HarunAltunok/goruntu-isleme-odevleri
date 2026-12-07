# MADDE 4: SIFT öznitelikleri ve görselleştirmesi
# MADDE 5: ORB öznitelikleri ve görselleştirmesi
# Ek: aynı görüntünün döndürülmüş + küçültülmüş + parlaklığı değiştirilmiş haliyle eşleştirme
import time
import cv2
import numpy as np

resim = cv2.imread("resimler/renkli.png")
gri = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)

ozellikler = {
    "SIFT": cv2.SIFT_create(nfeatures=1000),
    "ORB": cv2.ORB_create(nfeatures=1000),
}
satirlar = []
for ad, alg in ozellikler.items():
    alg.detectAndCompute(gri, None)                                  # ısınma (ilk çağrı ölçülmez)
    sureler = []
    for _ in range(10):
        t0 = time.perf_counter()
        noktalar, tanimlayicilar = alg.detectAndCompute(gri, None)
        sureler.append(time.perf_counter() - t0)
    sure = np.median(sureler) * 1000
    # zengin çizim: daire boyu = ölçek, çizgi = yön
    cizim = cv2.drawKeypoints(resim, noktalar, None, color=(0, 255, 0),
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite(f"outputs/madde{4 if ad == 'SIFT' else 5}_{ad.lower()}.png", cizim)
    satirlar.append(f"{ad}: {len(noktalar)} anahtar nokta, tanımlayıcı {tanimlayicilar.shape[1]} x "
                    f"{tanimlayicilar.dtype} ({'float, 128 boyut' if ad == 'SIFT' else '256 bit ikili'}), {sure:.1f} ms")

# ------------------------------------------------------------------ dönme / ölçek / parlaklık testi
h, w = gri.shape
M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 0.7)                 # 30 derece döndür, 0.7 ölçek
donmus = cv2.warpAffine(resim, M, (w, h), borderValue=(0, 0, 0))
donmus = cv2.convertScaleAbs(donmus, alpha=0.8, beta=30)             # parlaklık / kontrast değişimi
donmus_gri = cv2.cvtColor(donmus, cv2.COLOR_BGR2GRAY)

for ad, alg in ozellikler.items():
    n1, d1 = alg.detectAndCompute(gri, None)
    n2, d2 = alg.detectAndCompute(donmus_gri, None)
    norm = cv2.NORM_L2 if ad == "SIFT" else cv2.NORM_HAMMING
    eslesmeler = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    iyi = [m for m, n in (p for p in eslesmeler if len(p) == 2) if m.distance < 0.75 * n.distance]   # Lowe oran testi
    # Doğruluk: bilinen dönüşümle, eşleşen noktanın 3 pikselden yakın olup olmadığı
    dogru = 0
    for m in iyi:
        x, y = n1[m.queryIdx].pt
        beklenen = M @ np.array([x, y, 1.0])
        if np.hypot(*(np.array(n2[m.trainIdx].pt) - beklenen)) < 3:
            dogru += 1
    oran = dogru / max(len(iyi), 1)
    satirlar.append(f"{ad} eşleştirme (30° dönme, 0.7 ölçek, parlaklık): {len(iyi)} eşleşme, "
                    f"{dogru} doğru (%{oran * 100:.1f})")
    cizim = cv2.drawMatches(resim, n1, donmus, n2, sorted(iyi, key=lambda m: m.distance)[:60], None,
                            matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(f"outputs/madde{4 if ad == 'SIFT' else 5}_{ad.lower()}_eslestirme.png", cizim)

print("\n".join(satirlar))
with open("outputs/madde4_5_olcumler.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
