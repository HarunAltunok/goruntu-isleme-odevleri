# HAFTAYA KADAR ÖDEV 1: Canny kenar bulma algoritması sıfırdan
# Her adım ayrı bir alt fonksiyon:
#   1) gurultu_bastir         -> 5x5 Gauss filtre
#   2) sobel_gradyan          -> Sobel ile gradyan büyüklüğü ve yönü
#   3) non_maximum_suppression -> kenarları 1 piksel kalınlığa inceltme
#   4) histerezis_esikleme    -> güçlü kenarlar + onlara bağlı zayıf kenarlar
# OpenCV yalnızca resim okuma/yazma ve sonuç karşılaştırması için kullanıldı.
import time
from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt


def konvolusyon(resim, cekirdek):
    """2B konvolüsyon (kenarlarda yansıtma ile dolgu)."""
    cekirdek = np.flipud(np.fliplr(cekirdek.astype(np.float64)))
    kh, kw = cekirdek.shape
    py, px = kh // 2, kw // 2
    dolgu = np.pad(resim.astype(np.float64), ((py, py), (px, px)), mode="reflect")
    h, w = resim.shape
    sonuc = np.zeros((h, w))
    for i in range(kh):
        for j in range(kw):
            sonuc += cekirdek[i, j] * dolgu[i:i + h, j:j + w]
    return sonuc


# ------------------------------------------------------------ 1) Gürültü bastırma
def gauss_cekirdegi(boyut=5, sigma=1.4):
    r = boyut // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return k / k.sum()                       # toplam 1: parlaklık korunur


def gurultu_bastir(resim, sigma=1.4):
    return konvolusyon(resim, gauss_cekirdegi(5, sigma))


# ------------------------------------------------------------ 2) Sobel gradyan
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def sobel_gradyan(resim):
    # konvolusyon çekirdeği çevirdiği için çekirdeği önceden çeviriyoruz;
    # böylece gx > 0: soldan sağa parlaklık artıyor demek
    gx = konvolusyon(resim, SOBEL_X[::-1, ::-1])
    gy = konvolusyon(resim, SOBEL_Y[::-1, ::-1])
    buyukluk = np.hypot(gx, gy)
    yon = np.rad2deg(np.arctan2(gy, gx)) % 180     # 0..180 derece (kenar normali)
    return buyukluk, yon


# ------------------------------------------------------------ 3) Non-maximum suppression
def non_maximum_suppression(buyukluk, yon):
    """Gradyan yönü 4 sınıfa yuvarlanır (0, 45, 90, 135 derece). Her piksel, gradyan
    yönündeki iki komşusundan küçük değilse kalır, aksi halde sıfırlanır."""
    h, w = buyukluk.shape
    b = np.pad(buyukluk, 1)
    merkez = b[1:-1, 1:-1]
    # komşu ofsetleri: (dy, dx) gradyan yönünde ve tersinde
    sinif = ((yon + 22.5) // 45).astype(int) % 4
    ofsetler = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}  # 0°, 45°, 90°, 135°
    sonuc = np.zeros_like(buyukluk)
    for s, (dy, dx) in ofsetler.items():
        on = b[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        arka = b[1 - dy:h + 1 - dy, 1 - dx:w + 1 - dx]
        maske = (sinif == s) & (merkez >= on) & (merkez >= arka)
        sonuc[maske] = merkez[maske]
    return sonuc


# ------------------------------------------------------------ 4) Histerezis eşikleme
def histerezis_esikleme(nms, dusuk, yuksek):
    """yüksek eşiğin üstü: kesin kenar. düşük ile yüksek arası: zayıf kenar, ancak
    8-komşuluk ile bir kesin kenara bağlıysa kenar sayılır (BFS ile yayılım)."""
    guclu = nms >= yuksek
    zayif = (nms >= dusuk) & ~guclu
    kenar = guclu.copy()
    h, w = nms.shape
    kuyruk = deque(zip(*np.nonzero(guclu)))
    while kuyruk:
        y, x = kuyruk.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and zayif[ny, nx] and not kenar[ny, nx]:
                    kenar[ny, nx] = True
                    kuyruk.append((ny, nx))
    return kenar, guclu, zayif


def canny(resim, dusuk, yuksek, sigma=1.4, adimlari_dondur=False):
    yumusak = gurultu_bastir(resim, sigma)
    buyukluk, yon = sobel_gradyan(yumusak)
    nms = non_maximum_suppression(buyukluk, yon)
    kenar, guclu, zayif = histerezis_esikleme(nms, dusuk, yuksek)
    if adimlari_dondur:
        return kenar, dict(yumusak=yumusak, buyukluk=buyukluk, yon=yon, nms=nms, guclu=guclu, zayif=zayif)
    return kenar


if __name__ == "__main__":
    from kenar import dogruluk

    DUSUK, YUKSEK = 40, 100
    foto = cv2.imread("resimler/gercek.png", cv2.IMREAD_GRAYSCALE)

    bas = time.perf_counter()
    kenar, adim = canny(foto, DUSUK, YUKSEK, adimlari_dondur=True)
    sure_benim = (time.perf_counter() - bas) * 1000

    # OpenCV ile kıyas: aynı Gauss uygulanmış resim, aynı eşikler, L2 gradyan
    yumusak_u8 = np.clip(np.rint(adim["yumusak"]), 0, 255).astype(np.uint8)
    bas = time.perf_counter()
    opencv = cv2.Canny(yumusak_u8, DUSUK, YUKSEK, L2gradient=True) > 0
    sure_opencv = (time.perf_counter() - bas) * 1000
    p, r, f1 = dogruluk(kenar, opencv, tolerans=1)

    # Sentetik görüntüde gerçek kenara göre doğruluk
    sentetik = cv2.imread("resimler/sentetik.png", cv2.IMREAD_GRAYSCALE)
    gercek_kenar = cv2.imread("resimler/sentetik_kenar.png", cv2.IMREAD_GRAYSCALE) > 0
    s_benim = dogruluk(canny(sentetik, 36, 90), gercek_kenar)
    s_opencv = dogruluk(cv2.Canny(cv2.GaussianBlur(sentetik, (5, 5), 1.4), 36, 90, L2gradient=True) > 0,
                        gercek_kenar)

    satirlar = [
        f"Eşikler: düşük={DUSUK}, yüksek={YUKSEK}, Gauss 5x5 sigma=1.4",
        f"Fotoğraf: kendi Canny {sure_benim:.1f} ms, OpenCV Canny {sure_opencv:.2f} ms",
        f"Kendi Canny kenar pikseli: {kenar.sum()}, OpenCV: {opencv.sum()}",
        f"Birebir aynı piksel oranı: {np.mean(kenar == opencv) * 100:.2f}%",
        f"1 px toleransla OpenCV'ye göre: kesinlik={p:.3f} duyarlılık={r:.3f} F1={f1:.3f}",
        f"Sentetik (gerçek kenara göre F1): kendi={s_benim[2]:.3f}  OpenCV={s_opencv[2]:.3f}",
    ]
    print("\n".join(satirlar))
    with open("outputs/odev_canny_karsilastirma.txt", "w") as f:
        f.write("\n".join(satirlar) + "\n")
    cv2.imwrite("outputs/odev_canny_kendi.png", kenar.astype(np.uint8) * 255)

    # Adım adım görselleştirme
    histerezis_renkli = np.zeros(foto.shape + (3,), dtype=np.uint8)
    histerezis_renkli[adim["zayif"]] = (90, 90, 90)              # zayıf ama atılan: gri
    histerezis_renkli[kenar & adim["zayif"]] = (255, 200, 0)     # zayıftan kurtarılan: sarı
    histerezis_renkli[adim["guclu"]] = (255, 255, 255)           # güçlü: beyaz
    karsilastirma = np.zeros(foto.shape + (3,), dtype=np.uint8)
    karsilastirma[kenar & opencv] = (255, 255, 255)
    karsilastirma[kenar & ~opencv] = (255, 60, 60)
    karsilastirma[~kenar & opencv] = (60, 160, 255)

    fig, eksen = plt.subplots(2, 4, figsize=(22, 9))
    paneller = [
        (foto, "Giriş", "gray"), (adim["yumusak"], "1) Gauss 5x5 (σ=1.4)", "gray"),
        (np.clip(adim["buyukluk"] / np.percentile(adim["buyukluk"], 99.5), 0, 1), "2) Sobel gradyan büyüklüğü", "gray"),
        (adim["yon"], "2) Gradyan yönü (0-180°)", "hsv"),
        (np.clip(adim["nms"] / np.percentile(adim["buyukluk"], 99.5), 0, 1), "3) Non-maximum suppression", "gray"),
        (histerezis_renkli, "4) Histerezis: beyaz güçlü, sarı bağlı zayıf, gri atılan", None),
        (kenar, "Kendi Canny sonucu", "gray"),
        (karsilastirma, "Beyaz: ikisi de, kırmızı: sadece kendi, mavi: sadece OpenCV", None),
    ]
    for e, (g, ad, cmap) in zip(eksen.ravel(), paneller):
        e.imshow(g, cmap=cmap); e.set_title(ad); e.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/odev_canny_adimlar.png", dpi=75)

    kesit = (slice(60, 330), slice(300, 640))
    fig, eksen = plt.subplots(1, 3, figsize=(18, 5))
    for e, (g, ad) in zip(eksen, [(adim["buyukluk"], "Gradyan (NMS öncesi, kalın)"),
                                   (adim["nms"], "NMS sonrası (1 piksel)"), (kenar, "Histerezis sonrası")]):
        e.imshow(g[kesit] if g.dtype == bool else np.clip(g[kesit] / np.percentile(adim["buyukluk"], 99.5), 0, 1),
                 cmap="gray", interpolation="nearest")
        e.set_title(ad); e.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/odev_canny_yakin_plan.png", dpi=75)
