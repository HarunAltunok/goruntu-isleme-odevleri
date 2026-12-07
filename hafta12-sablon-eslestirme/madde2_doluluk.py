# MADDE 2: TM_CCOEFF_NORMED + eşik + cv2.dnn.NMSBoxes ile her iki fikstürdeki parçaları bulma,
# her cebi "doğru / boş / ters-eğik / kusurlu" olarak raporlama, doğru cevapla karşılaştırma,
# 0.6 ve 0.8 eşiklerinin fikstur_B üzerindeki farkı.
import json
import cv2
import matplotlib.pyplot as plt
from sablon import (oku, cevap_oku, tespit_et, dondurulmus_sablonlar, cep_olcumleri, cep_sinifla)

sablon = oku("resimler/sablon_parca.png")
donmus = dondurulmus_sablonlar(sablon)
h, w = sablon.shape
RENK = {"dogru": (0, 200, 0), "bos": (150, 150, 150), "ters/egik": (255, 140, 0), "kusurlu": (220, 0, 0)}

satirlar = []
fig, eksen = plt.subplots(2, 2, figsize=(22, 16))
for i, ad in enumerate("AB"):
    resim = oku(f"resimler/fikstur_{ad}.png")
    cevap = cevap_oku(f"resimler/fikstur_{ad}_dogru_cevap.json")
    skor = cv2.matchTemplate(resim, sablon, cv2.TM_CCOEFF_NORMED)

    for j, esik in enumerate((0.6, 0.8)):
        tespitler = tespit_et(skor, (h, w), esik)
        # Her tespiti bulunduğu cebe ata
        cep_tespit = {}
        for x, y, _, _, s in tespitler:
            for c in cevap["cepler"]:
                if c["x"] <= x + w / 2 <= c["x"] + c["w"] and c["y"] <= y + h / 2 <= c["y"] + c["h"]:
                    cep_tespit[(c["satir"], c["sutun"])] = s
        # Cep sınıflama: tespit + döndürülmüş şablon + boşluk ölçüsü
        rapor = []
        for c in cevap["cepler"]:
            duz, don, kontrast = cep_olcumleri(resim, sablon, c, skor, donmus)
            tahmin = cep_sinifla(duz, don, kontrast)
            rapor.append({"satir": c["satir"], "sutun": c["sutun"], "tahmin": tahmin, "dogru_cevap": c["durum"],
                          "esik_ustu_tespit": (c["satir"], c["sutun"]) in cep_tespit,
                          "ncc": round(duz, 3), "donuk_ncc": round(don, 3)})
        dogru_sayisi = sum(r["tahmin"] == r["dogru_cevap"] for r in rapor)
        # Yalnızca eşiğe güvenilseydi: "eşik üstü tespit varsa doğru parça var" kabulü
        sadece_esik = sum((r["esik_ustu_tespit"]) == (r["dogru_cevap"] == "dogru") for r in rapor)
        hatali_kabul = [f"({r['satir']},{r['sutun']}) {r['dogru_cevap']}" for r in rapor
                        if r["esik_ustu_tespit"] and r["dogru_cevap"] != "dogru"]
        kacan = [f"({r['satir']},{r['sutun']})" for r in rapor
                 if not r["esik_ustu_tespit"] and r["dogru_cevap"] == "dogru"]
        satirlar += [f"fikstur_{ad}, eşik {esik}: NMS sonrası {len(tespitler)} tespit",
                     f"  sınıflama doğru cevapla uyumu: {dogru_sayisi}/{len(rapor)}",
                     f"  yalnız eşiğe güvenilseydi ('tespit = doğru parça'): {sadece_esik}/{len(rapor)} cep doğru",
                     f"    doğru parça sanılan sorunlu cepler: {', '.join(hatali_kabul) or 'yok'}",
                     f"    kaçırılan doğru parçalar: {', '.join(kacan) or 'yok'}"]
        with open(f"outputs/madde2_fikstur_{ad}_esik{esik}_rapor.json", "w") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=1)

        renkli = cv2.cvtColor(resim, cv2.COLOR_GRAY2BGR)
        for r, c in zip(rapor, cevap["cepler"]):
            cv2.rectangle(renkli, (c["x"], c["y"]), (c["x"] + c["w"], c["y"] + c["h"]), RENK[r["tahmin"]], 4)
            cv2.putText(renkli, r["tahmin"], (c["x"] + 3, c["y"] + c["h"] + 16), 0, 0.5, RENK[r["tahmin"]], 2)
            if r["tahmin"] != r["dogru_cevap"]:
                cv2.putText(renkli, "X", (c["x"] + c["w"] - 18, c["y"] + 20), 0, 0.8, (255, 0, 255), 3)
        for x, y, _, _, s in tespitler:
            cv2.rectangle(renkli, (x, y), (x + w, y + h), (255, 255, 0), 1)
        eksen[i, j].imshow(renkli)
        eksen[i, j].set_title(f"fikstur_{ad}, eşik {esik}: {len(tespitler)} tespit (sarı), "
                              f"sınıflama {dogru_sayisi}/{len(rapor)} doğru", fontsize=13)
        eksen[i, j].axis("off")
plt.tight_layout()
plt.savefig("outputs/madde2_doluluk.png", dpi=55)
print("\n".join(satirlar))
with open("outputs/madde2_sonuclar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")
