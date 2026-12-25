# MADDE 4: Konveyör videolarında şablonla parça bulma, x = 480 çizgisini soldan sağa geçen
#          her parçayı bir kez sayma, sayaçlı çıktı videosu, doğru cevapla karşılaştırma.
# MADDE 5: Zor videoda eşik 0.5 -> 0.9 taraması; parçaların kaçmaya ve kare pul / somunların
#          yanlışlıkla sayılmaya başladığı eşikler; fikstür şablonunun videoda denenmesi.
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sablon import oku, cevap_oku, tespit_et

CIZGI_X = 480
ESIK = 0.8                                    # Madde 4'te kullanılan eşik (Madde 5 taramasından)
ESIKLER = [round(e, 2) for e in np.arange(0.5, 0.91, 0.05)]


class Sayac:
    """Basit izleyici: her tespit, bir önceki karedeki en yakın iza bağlanır (yatay 40, dikey 25 px).
    Bir iz x = 480'i soldan sağa geçtiği anda bir kez sayılır."""

    def __init__(self):
        self.izler = []           # {"x", "y", "dx", "son", "sayildi"}
        self.sayi = 0
        self.olaylar = []         # (kare, y): sayıldığı an

    def guncelle(self, merkezler, kare):
        kullanilan = set()
        for iz in self.izler:
            tahmin = iz["x"] + iz["dx"]
            en_iyi, en_iyi_d = None, 1e9
            for i, (x, y) in enumerate(merkezler):
                if i in kullanilan:
                    continue
                d = abs(x - tahmin)
                if d < 40 and abs(y - iz["y"]) < 25 and d < en_iyi_d:
                    en_iyi, en_iyi_d = i, d
            if en_iyi is not None:
                kullanilan.add(en_iyi)
                x, y = merkezler[en_iyi]
                if not iz["sayildi"] and iz["x"] < CIZGI_X <= x:
                    iz["sayildi"] = True
                    self.sayi += 1
                    self.olaylar.append((kare, y))
                iz["dx"], iz["x"], iz["y"], iz["son"] = x - iz["x"], x, y, kare
        for i, (x, y) in enumerate(merkezler):
            if i not in kullanilan:
                self.izler.append({"x": x, "y": y, "dx": 0.0, "son": kare, "sayildi": x >= CIZGI_X})
        self.izler = [iz for iz in self.izler if kare - iz["son"] <= 5]      # kaybolan izleri sil


def videoyu_isle(video, sablon, esikler, kaydet=None, gosterilen_esik=None):
    h, w = sablon.shape
    sayaclar = {e: Sayac() for e in esikler}
    kaynak = cv2.VideoCapture(video)
    yazici = None
    kare = 0
    en_yuksek_skor = []
    while True:
        tamam, goruntu = kaynak.read()
        if not tamam:
            break
        gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)      # her kare bir kez
        en_yuksek_skor.append(float(skor.max()))
        tespitler = {}
        for e in esikler:
            tespitler[e] = tespit_et(skor, (h, w), e, nms_esik=0.2)
            sayaclar[e].guncelle([(x + w / 2, y + h / 2) for x, y, _, _, _ in tespitler[e]], kare)
        if kaydet:
            e = gosterilen_esik
            cikti = goruntu.copy()
            cv2.line(cikti, (CIZGI_X, 0), (CIZGI_X, cikti.shape[0]), (0, 0, 255), 2)
            for x, y, _, _, s in tespitler[e]:
                cv2.rectangle(cikti, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(cikti, f"{s:.2f}", (x, y - 4), 0, 0.45, (0, 255, 0), 1)
            cv2.rectangle(cikti, (8, 8), (300, 52), (0, 0, 0), -1)
            cv2.putText(cikti, f"SAYI: {sayaclar[e].sayi}", (16, 42), 0, 1.1, (0, 255, 255), 3)
            if yazici is None:
                yazici = cv2.VideoWriter(kaydet, cv2.VideoWriter_fourcc(*"mp4v"), kaynak.get(cv2.CAP_PROP_FPS), cikti.shape[1::-1])
            yazici.write(cikti)
        kare += 1
    kaynak.release()
    if yazici:
        yazici.release()
    return sayaclar, np.array(en_yuksek_skor)


TUR = {"hedef": "hedef", "square": "kare_pul", "hex": "somun"}       # dosyadaki adlar -> rapordaki adlar


def video_cevabi(ad):
    """Geçiş listesi + kare kutuları dosyasından geçiş anındaki y konumu."""
    cevap = cevap_oku(f"resimler/konveyor_{ad}_dogru_cevap.json")
    kareler = cevap_oku(f"resimler/konveyor_{ad}_kare_kutulari.json")["kareler"]
    gecisler = []
    for i, g in enumerate(cevap["gecisler"]):
        nesneler = [n for n in kareler[g["kare"]] if n["tur"] == g["tur"]]
        yakin = min(nesneler, key=lambda n: abs(n["merkez_xy"][0] - CIZGI_X))
        gecisler.append({"id": i, "tur": TUR[g["tur"]], "cizgi_karesi": g["kare"], "y": yakin["merkez_xy"][1]})
    tuzaklar = {t: sum(g["tur"] == t for g in gecisler) for t in ("kare_pul", "somun")}
    return {"dogru_sayi": cevap["cizgiyi_gecen_hedef_parca"], "tuzaklar": tuzaklar, "gecisler": gecisler}


def olaylari_eslestir(olaylar, cevap):
    """Sayılan her olay hangi gerçek nesneydi? (aynı kare ±3 ve y ±20 içindeki geçiş)"""
    turler = {"hedef": 0, "kare_pul": 0, "somun": 0, "hayalet": 0}
    kullanilan = set()
    for k, y in olaylar:
        aday = [g for g in cevap["gecisler"] if g["id"] not in kullanilan
                and abs(g["cizgi_karesi"] - k) <= 3 and abs(g["y"] - y) <= 20]
        if aday:
            g = min(aday, key=lambda g: abs(g["cizgi_karesi"] - k))
            kullanilan.add(g["id"])
            turler[g["tur"]] += 1
        else:
            turler["hayalet"] += 1
    return turler


sablon = oku("resimler/sablon_konveyor.png")
satirlar = [f"MADDE 4 - sayım (TM_CCOEFF_NORMED, eşik {ESIK}, NMS 0.2)"]
for ad in ("kolay", "zor"):
    cevap = video_cevabi(ad)
    sayaclar, maks = videoyu_isle(f"resimler/konveyor_{ad}.mp4", sablon, ESIKLER if ad == "zor" else [ESIK],
                                  kaydet=f"outputs/konveyor_{ad}_sayim.mp4", gosterilen_esik=ESIK)
    s = sayaclar[ESIK]
    t = olaylari_eslestir(s.olaylar, cevap)
    satirlar.append(f"  {ad:<6}: sayılan {s.sayi}, doğru cevap {cevap['dogru_sayi']} hedef "
                    f"(tuzak: {cevap['tuzaklar']}) -> sayılanların dağılımı {t}")
    if ad == "zor":
        zor_sayaclar, zor_cevap = sayaclar, cevap

# ------------------------------------------------------------------ MADDE 5: eşik taraması
satirlar += ["", "MADDE 5 - zor video, eşik taraması",
             f"{'eşik':>6}{'sayılan':>9}{'hedef':>10}{'kare pul':>10}{'somun':>8}{'hayalet':>9}   (doğru: "
             f"{zor_cevap['dogru_sayi']} hedef, tuzak {zor_cevap['tuzaklar']})"]
tablo = []
for e in ESIKLER:
    t = olaylari_eslestir(zor_sayaclar[e].olaylar, zor_cevap)
    tablo.append((e, zor_sayaclar[e].sayi, t))
    satirlar.append(f"{e:6.2f}{zor_sayaclar[e].sayi:9d}{t['hedef']:10d}{t['kare_pul']:10d}{t['somun']:8d}{t['hayalet']:9d}")
kacma = next((e for e, _, t in tablo if t["hedef"] < zor_cevap["dogru_sayi"]), None)
tuzak = max((e for e, _, t in tablo if t["kare_pul"] + t["somun"] > 0), default=None)
satirlar += [f"Hedef parçaların kaçmaya başladığı ilk eşik: {kacma}",
             f"Kare pul / somunun hâlâ sayıldığı en yüksek eşik: {tuzak}"]

# Fikstür şablonu videoda
fikstur_sablon = oku("resimler/sablon_parca.png")
fs, fmaks = videoyu_isle("resimler/konveyor_kolay.mp4", fikstur_sablon, [0.5, 0.6, 0.7, 0.75, 0.8])
_, kmaks = videoyu_isle("resimler/konveyor_kolay.mp4", sablon, [ESIK])
satirlar += ["", "Fikstür şablonu (sablon_parca.png) kolay videoda:",
             f"  karelerdeki en yüksek NCC: ortalama {fmaks.mean():.3f}, en fazla {fmaks.max():.3f}"
             f"  (sahneden kırpılmış şablonla: ortalama {kmaks.mean():.3f})",
             "  sayım: " + ", ".join(f"eşik {e}: {fs[e].sayi}" for e in (0.5, 0.6, 0.7, 0.75, 0.8))]
print("\n".join(satirlar))
with open("outputs/madde4_5_sonuclar.txt", "w") as f:
    f.write("\n".join(satirlar) + "\n")

fig, eksen = plt.subplots(1, 2, figsize=(16, 5))
eksen[0].plot(ESIKLER, [t["hedef"] for _, _, t in tablo], "o-", label="sayılan hedef parça")
eksen[0].plot(ESIKLER, [t["kare_pul"] + t["somun"] for _, _, t in tablo], "s-", label="sayılan tuzak (kare pul + somun)")
eksen[0].axhline(zor_cevap["dogru_sayi"], color="g", ls="--", label=f"doğru: {zor_cevap['dogru_sayi']} hedef")
eksen[0].set_xlabel("eşik"); eksen[0].set_ylabel("sayı"); eksen[0].legend(); eksen[0].grid(alpha=0.3)
eksen[0].set_title("Zor video: eşiğe göre sayım")
eksen[1].hist(kmaks, bins=30, alpha=0.7, label="sahneden kırpılmış şablon")
eksen[1].hist(fmaks, bins=30, alpha=0.7, label="fikstür şablonu")
eksen[1].set_xlabel("karedeki en yüksek NCC"); eksen[1].legend(); eksen[1].set_title("Kolay video: şablon seçiminin etkisi")
plt.tight_layout()
plt.savefig("outputs/madde5_esik_analizi.png", dpi=80)
