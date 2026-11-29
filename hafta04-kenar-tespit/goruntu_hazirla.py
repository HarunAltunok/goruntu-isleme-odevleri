# Hafta 4 test görüntüleri:
#  - gercek.png        : gerçek bir fotoğrafın gri hali (görsel karşılaştırma)
#  - sentetik_temiz.png: kenarları kesin bilinen şekiller
#  - sentetik.png      : aynı görüntü + Gauss gürültüsü (doğruluk ölçümü burada yapılır)
#  - sentetik_kenar.png: gerçek kenar haritası (ground truth)
import cv2
import numpy as np
from skimage import data

G, Y = 1024, 768
rng = np.random.default_rng(0)

gercek = cv2.resize(cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2GRAY), (G, Y))
cv2.imwrite("resimler/gercek.png", gercek)

# Etiket görüntüsü: her şekil farklı bir etiket, her etiketin farklı bir parlaklığı var
etiket = np.zeros((Y, G), dtype=np.uint8)
cv2.rectangle(etiket, (80, 80), (380, 330), 1, -1)
cv2.circle(etiket, (650, 220), 140, 2, -1)
cv2.fillPoly(etiket, [np.array([[150, 700], [420, 420], [520, 700]])], 3)
cv2.ellipse(etiket, (800, 560), (170, 90), 30, 0, 360, 4, -1)
cv2.rectangle(etiket, (560, 430), (640, 720), 5, -1)
cv2.circle(etiket, (650, 220), 60, 6, -1)              # iç içe daire
parlaklik = np.array([60, 170, 110, 210, 140, 90, 230], dtype=np.float32)

# Arka plan hafif eğimli olsun (gerçekçi aydınlatma farkı)
egim = np.linspace(-15, 15, G, dtype=np.float32)[None, :]
temiz = parlaklik[etiket] + egim
# Kenarlar kamera bulanıklığı gibi hafif yumuşasın
temiz = cv2.GaussianBlur(temiz, (0, 0), 1.0)
cv2.imwrite("resimler/sentetik_temiz.png", np.clip(np.rint(temiz), 0, 255).astype(np.uint8))

gurultulu = temiz + rng.normal(0, 15, temiz.shape)
cv2.imwrite("resimler/sentetik.png", np.clip(np.rint(gurultulu), 0, 255).astype(np.uint8))

# Gerçek kenar: komşusuyla etiketi farklı olan pikseller (1 piksel kalınlık)
kenar = np.zeros_like(etiket, dtype=bool)
kenar[:, 1:] |= etiket[:, 1:] != etiket[:, :-1]
kenar[1:, :] |= etiket[1:, :] != etiket[:-1, :]
cv2.imwrite("resimler/sentetik_kenar.png", kenar.astype(np.uint8) * 255)
print("Gerçek kenar pikseli:", int(kenar.sum()))
