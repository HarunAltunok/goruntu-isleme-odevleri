# MADDE 2: StereoBM kullanmadan kendi blok eşleştirme fonksiyonum
# MADDE 3: Blok benzerliği için SAD, SSD ve ZNCC karşılaştırması
# Maliyet fonksiyonları aynı imzaya sahip ve blok_eslestirme'ye parametre olarak veriliyor
# (C++'taki fonksiyon pointer'ının karşılığı).
import time
import numpy as np
import matplotlib.pyplot as plt
from stereo import MAKS_FARK, veri_oku, sag_referansli, dogruluk, blok_eslestirme, sad, ssd, zncc

sol, sag, gt, gecerli = veri_oku()
BLOK = 9
MALIYETLER = [("SAD", sad), ("SSD", ssd), ("ZNCC", zncc)]

# Parlaklık farkı testi: sağ kameranın pozlaması farklı olsaydı (kazanç 1.2, +25 ofset)
sag_parlak = np.clip(sag.astype(np.float32) * 1.2 + 25, 0, 255).astype(np.uint8)

satirlar = [f"{'Maliyet':<8}{'süre':>9}{'hatalı %':>10}{'ort. hata':>11}{'hatalı % (parlaklık farkı)':>28}"]
haritalar = {}
for ad, f in MALIYETLER:
    t0 = time.perf_counter()
    haritalar[ad] = blok_eslestirme(sol, sag, f, BLOK)           # sol görüntüye hizalı
    sure = (time.perf_counter() - t0) * 1000
    o = dogruluk(sag_referansli(lambda l, r: blok_eslestirme(l, r, f, BLOK), sol, sag), gt, gecerli)
    o2 = dogruluk(sag_referansli(lambda l, r: blok_eslestirme(l, r, f, BLOK), sol, sag_parlak), gt, gecerli)
    satirlar.append(f"{ad:<8}{sure:7.0f}ms{o['hatali_%']:10.2f}{o['ort_hata']:11.2f}{o2['hatali_%']:28.2f}")

# Blok boyutunun etkisi (SAD)
satirlar.append("")
satirlar.append("Blok boyutu etkisi (SAD): " + "  ".join(
    f"{b}x{b}: %{dogruluk(sag_referansli(lambda l, r: blok_eslestirme(l, r, sad, b), sol, sag), gt, gecerli)['hatali_%']:.1f}"
    for b in (3, 5, 9, 15, 21)))
print("\n".join(satirlar))
with open("outputs/madde2_3_olcumler.txt", "w") as f:
    f.write("Hatalı: |fark - gerçek| > 1 piksel. Kendi blok eşleştirmem, blok 9x9, 32 fark seviyesi.\n")
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(1, 4, figsize=(21, 4.6))
for e, (ad, _) in zip(eksen, MALIYETLER):
    im = e.imshow(haritalar[ad], cmap="jet", vmin=0, vmax=MAKS_FARK); e.set_title(f"Kendi BM, {ad}"); e.axis("off")
eksen[3].imshow(np.where(gecerli, gt, np.nan), cmap="jet", vmin=0, vmax=MAKS_FARK)
eksen[3].set_title("Gerçek fark (3. görüntüye hizalı)"); eksen[3].axis("off"); eksen[3].set_facecolor("black")
fig.colorbar(im, ax=eksen, fraction=0.015, label="fark (piksel)")
plt.savefig("outputs/madde2_3_karsilastirma.png", dpi=85, bbox_inches="tight")
