# MADDE 2: Her resim 128x128'e getirilir; renk + LBP + HOG vektörleri L2 ile normalize edilip
# uç uca eklenir. Çıktı: CV_32F öznitelik matrisi ve CV_32S etiket vektörü
import json
import os
import time
import cv2
import numpy as np
from ortak import CIKTI, TURLER, VERI
from oznitelik import oznitelik_vektoru, roi_al

with open(os.path.join(CIKTI, "bolme.json")) as f:
    bolme = json.load(f)

kayit, t0, n = {}, time.perf_counter(), 0
for b in ("egitim", "test"):
    satirlar = {t: [] for t in TURLER}
    for yol, _ in bolme[b]:
        roi = roi_al(cv2.imread(os.path.join(VERI, yol)))          # ROI = resmin tamamı
        for t in TURLER:
            satirlar[t].append(oznitelik_vektoru(roi, (t,)))
        n += 1
    for t in TURLER:
        kayit[f"{t}_{b}"] = np.array(satirlar[t], dtype=np.float32)
    kayit[f"y_{b}"] = np.array([e for _, e in bolme[b]], dtype=np.int32)
sure = (time.perf_counter() - t0) / n * 1000
np.savez_compressed(os.path.join(CIKTI, "oznitelikler.npz"), **kayit)

# Normalizasyon her resmin yalnızca kendi vektöründen hesaplanır; test kümesinden eğitime bilgi sızmaz.
satirlar = [f"{b:<7} matris {tuple(np.hstack([kayit[f'{t}_{b}'] for t in TURLER]).shape)} "
            f"{kayit[f'renk_{b}'].dtype} (CV_32F), etiket {kayit[f'y_{b}'].shape} {kayit[f'y_{b}'].dtype} (CV_32S)"
            for b in ("egitim", "test")]
satirlar.append("boyutlar: " + ", ".join(f"{t} {kayit[f'{t}_egitim'].shape[1]}" for t in TURLER))
satirlar.append(f"resim başına ortalama süre: {sure:.1f} ms")
print("\n".join(satirlar))
with open(os.path.join(CIKTI, "madde2_matris.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(satirlar) + "\n")
