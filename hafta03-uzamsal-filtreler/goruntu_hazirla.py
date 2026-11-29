# Bu haftanın test görüntülerini üretir (scikit-image ile gelen örnek görüntülerden).
# Bir kez çalıştırmak yeterli; çıktılar resimler/ klasörüne yazılır.
import cv2
import numpy as np
from skimage import data

BOYUT = (1024, 768)
rng = np.random.default_rng(0)       # her çalıştırmada aynı gürültü


def kaydet(ad, resim):
    cv2.imwrite(f"resimler/{ad}", resim)
    print(f"{ad:24s} min={resim.min():3d} max={resim.max():3d}")


# 1) Düşük kontrastlı görüntü: madeni paralar, değerler [80, 155] aralığına sıkıştırıldı
paralar = cv2.resize(data.coins(), BOYUT)
dusuk = np.rint(80 + paralar.astype(np.float32) * (75 / 255)).astype(np.uint8)
kaydet("dusuk_kontrast.png", dusuk)

# 2) Doğal olarak düşük kontrastlı görüntü: ay yüzeyi (değerlerin %90'ı 96..123 arasında)
kaydet("ay.png", cv2.resize(data.moon(), BOYUT))

# 3) Gürültü için temiz kaynak ve gürültülü halleri
temiz = cv2.resize(data.camera(), BOYUT)
kaydet("temiz.png", temiz)

gauss = temiz.astype(np.float32) + rng.normal(0, 25, temiz.shape)
kaydet("gurultulu_gauss.png", np.clip(np.rint(gauss), 0, 255).astype(np.uint8))

tuz_biber = temiz.copy()
olasilik = rng.random(temiz.shape)
tuz_biber[olasilik < 0.05] = 0          # %5 siyah (biber)
tuz_biber[olasilik > 0.95] = 255        # %5 beyaz (tuz)
kaydet("tuz_biber.png", tuz_biber)
