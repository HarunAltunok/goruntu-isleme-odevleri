# Hafta 12 test verisini üretir (dersin orijinal dosyaları elde olmadığı için aynı isimlerle,
# ödev metnindeki senaryoya göre sentetik olarak). Orijinal dosyalar resimler/ klasörüne
# konursa bu betiğe gerek kalmaz; diğer betikler yalnızca dosya adlarını kullanır.
#
# Üretilenler (resimler/):
#   fikstur_A.png, fikstur_B.png        4x6 cepli fikstür; B'de soldan sağa eğimli ışık
#   sablon_parca.png                    fikstür A'dan kırpılmış tek parça şablonu
#   fikstur_A_dogru_cevap.json, fikstur_B_dogru_cevap.json
#   konveyor_kolay.mp4, konveyor_zor.mp4   soldan sağa akan bant, hedef parça: rondela
#   sablon_konveyor.png                 kolay videonun bir karesinden kırpılmış rondela
#   konveyor_kolay_dogru_cevap.json, konveyor_zor_dogru_cevap.json
import json
import cv2
import numpy as np

rng = np.random.default_rng(12)

# ============================================================ FİKSTÜR
SATIR, SUTUN = 4, 6
CEP_W, CEP_H = 120, 100                # cep boyutu
ARALIK_X, ARALIK_Y = 150, 140          # cep merkezleri arası
KENAR_X, KENAR_Y = 95, 110             # ilk cep merkezi
F_W, F_H = KENAR_X * 2 + ARALIK_X * (SUTUN - 1), KENAR_Y * 2 + ARALIK_Y * (SATIR - 1) + 20


def parca_ciz(kusur=None):
    """Asimetrik braket parçası (90x60): sol üstte büyük delik, sağda küçük delik,
    sağ üst köşede çentik. 180 derece dönünce farklı görünür (ters algılanabilsin diye)."""
    p = np.zeros((70, 100), np.uint8)
    m = np.zeros_like(p)
    gövde = np.array([[5, 5], [80, 5], [95, 20], [95, 65], [5, 65]], np.int32)   # sağ üst çentik
    cv2.fillPoly(p, [gövde], 205); cv2.fillPoly(m, [gövde], 255)
    cv2.polylines(p, [gövde], True, 150, 2)
    cv2.rectangle(p, (12, 50), (88, 56), 175, -1)                                 # kabartma şerit
    if kusur != "delik_yok":
        cv2.circle(p, (27, 27), 12, 55, -1)                                       # büyük delik
    cv2.circle(p, (75, 40), 7, 55, -1)                                            # küçük delik
    if kusur == "kirik":
        cv2.fillPoly(p, [np.array([[5, 40], [5, 65], [32, 65]], np.int32)], 0)    # kırık köşe
        cv2.fillPoly(m, [np.array([[5, 40], [5, 65], [32, 65]], np.int32)], 0)
    return p, m


def fikstur_uret(durumlar, egik_isik, etiket):
    zemin = np.full((F_H, F_W), 120, np.float32) + rng.normal(0, 6, (F_H, F_W))  # metal plaka dokusu
    zemin = cv2.GaussianBlur(zemin, (0, 0), 1.2)
    cepler = []
    for r in range(SATIR):
        for c in range(SUTUN):
            cx, cy = KENAR_X + c * ARALIK_X, KENAR_Y + r * ARALIK_Y
            x0, y0 = cx - CEP_W // 2, cy - CEP_H // 2
            zemin[y0:y0 + CEP_H, x0:x0 + CEP_W] = 70 + rng.normal(0, 4, (CEP_H, CEP_W))   # koyu cep
            cv2.rectangle(zemin, (x0, y0), (x0 + CEP_W, y0 + CEP_H), 95, 2)
            durum = durumlar[r][c]
            if durum != "bos":
                kusur = {"kusurlu_delik": "delik_yok", "kusurlu_kirik": "kirik"}.get(durum)
                p, m = parca_ciz(kusur)
                aci = {"ters": 180, "egik": float(rng.choice([-20, -15, 15, 20]))}.get(durum, rng.uniform(-1.5, 1.5))
                R = cv2.getRotationMatrix2D((50, 35), aci, 1.0)
                p = cv2.warpAffine(p, R, (100, 70)); m = cv2.warpAffine(m, R, (100, 70))
                ox, oy = cx - 50 + int(rng.integers(-3, 4)), cy - 35 + int(rng.integers(-3, 4))
                bolge = zemin[oy:oy + 70, ox:ox + 100]
                bolge[m > 0] = p[m > 0] + rng.normal(0, 3, (m > 0).sum())
            cepler.append({"satir": r, "sutun": c, "x": int(x0), "y": int(y0), "w": CEP_W, "h": CEP_H,
                           "durum": {"dogru": "dogru", "bos": "bos", "ters": "ters/egik", "egik": "ters/egik"}
                           .get(durum, "kusurlu"), "detay": durum})
    if etiket:      # parlak beyaz barkod etiketi (normalize edilmemiş korelasyonu yanıltır)
        cv2.rectangle(zemin, (F_W - 230, F_H - 30), (F_W - 20, F_H - 4), 250, -1)
        for i in range(30):
            x = F_W - 225 + i * 7
            cv2.line(zemin, (x, F_H - 27), (x, F_H - 7), 30 if i % 3 else 250, 2)
        cv2.rectangle(zemin, (20, F_H - 30), (260, F_H - 4), 245, -1)
    if egik_isik:   # soldan sağa eğimli aydınlatma: solda %45 karanlık, sağda %30 parlak
        isik = np.linspace(0.55, 1.30, F_W, dtype=np.float32)[None, :]
        zemin = zemin * isik
    return np.clip(np.rint(zemin), 0, 255).astype(np.uint8), cepler


D, B, T, E, K1, K2 = "dogru", "bos", "ters", "egik", "kusurlu_delik", "kusurlu_kirik"
durum_A = [[D, D, D, D, D, D],
           [D, B, D, D, T, D],
           [D, D, K1, D, D, D],
           [D, D, D, E, D, D]]
durum_B = [[D, D, B, D, D, D],
           [T, D, D, K1, D, E],
           [D, E, D, D, B, D],
           [D, K2, D, D, D, T]]
fA, cA = fikstur_uret(durum_A, egik_isik=False, etiket=True)
fB, cB = fikstur_uret(durum_B, egik_isik=True, etiket=True)
cv2.imwrite("resimler/fikstur_A.png", fA)
cv2.imwrite("resimler/fikstur_B.png", fB)
for ad, cepler in [("A", cA), ("B", cB)]:
    ozet = {d: sum(c["durum"] == d for c in cepler) for d in ["dogru", "bos", "ters/egik", "kusurlu"]}
    with open(f"resimler/fikstur_{ad}_dogru_cevap.json", "w") as f:
        json.dump({"fikstur": f"fikstur_{ad}.png", "ozet": ozet, "cepler": cepler}, f, ensure_ascii=False, indent=1)

# Şablon: A'nın (0,0) cebindeki doğru parçadan kırpılır
c0 = cA[0]
cx, cy = c0["x"] + CEP_W // 2, c0["y"] + CEP_H // 2
cv2.imwrite("resimler/sablon_parca.png", fA[cy - 38:cy + 38, cx - 53:cx + 53])

# ============================================================ KONVEYÖR VİDEOLARI
V_W, V_H, FPS = 960, 360, 25
CIZGI_X = 480
BANT_Y0, BANT_Y1 = 70, 290


def nesne_ciz(tur, boyut=62):
    """rondela (hedef): daire + merkez delik | kare_pul: kare + delik | somun: altıgen + delik"""
    s = boyut + 8
    p = np.zeros((s, s), np.uint8)
    m = np.zeros_like(p)
    c = s // 2
    r = boyut // 2
    if tur == "rondela":
        cv2.circle(p, (c, c), r, 200, -1); cv2.circle(m, (c, c), r, 255, -1)
        cv2.circle(p, (c, c), r - 6, 175, 2)
    elif tur == "kare_pul":
        cv2.rectangle(p, (c - r + 3, c - r + 3), (c + r - 3, c + r - 3), 200, -1)
        cv2.rectangle(m, (c - r + 3, c - r + 3), (c + r - 3, c + r - 3), 255, -1)
    else:   # somun
        aci = np.deg2rad(np.arange(6) * 60 + 30)
        altigen = np.stack([c + r * np.cos(aci), c + r * np.sin(aci)], 1).astype(np.int32)
        cv2.fillPoly(p, [altigen], 190); cv2.fillPoly(m, [altigen], 255)
    cv2.circle(p, (c, c), r // 2 - 2, 40, -1)                     # merkez delik
    return p, m


def video_uret(ad, zor):
    sure = 16
    n_kare = sure * FPS
    hiz = 8.0 if zor else 6.0
    # nesne listesi: (tür, giriş karesi, y merkezi)
    nesneler = []
    kare = 5
    while kare < n_kare - (CIZGI_X + 40) / hiz - 3:            # video bitmeden çizgiye ulaşsın
        if zor and rng.random() < 0.35:
            tur = str(rng.choice(["kare_pul", "somun"]))
        else:
            tur = "rondela"
        y = int(rng.integers(BANT_Y0 + 45, BANT_Y1 - 45))
        nesneler.append({"tur": tur, "giris": kare, "y": y,
                         "faz": float(rng.uniform(0, 360)), "boyut": int(rng.integers(58, 67)) if zor else 62})
        kare += int(rng.integers(12, 20)) if zor else int(rng.integers(18, 28))
    yazici = cv2.VideoWriter(f"resimler/konveyor_{'zor' if zor else 'kolay'}.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (V_W, V_H), isColor=False)
    bant_doku = (rng.normal(0, 7, (BANT_Y1 - BANT_Y0, V_W * 3)) + 85).astype(np.float32)
    bant_doku = cv2.GaussianBlur(bant_doku, (0, 0), 1.0)
    for i in range(int(V_W * 0.25), V_W * 3, 40):
        bant_doku[:, i:i + 3] -= 25                                 # bant çıtaları (hareketi göstersin)
    gecis = []
    sablon_kare = None
    for k in range(n_kare):
        g = np.full((V_H, V_W), 150, np.float32)
        kaydir = int(k * hiz) % (V_W * 2)
        g[BANT_Y0:BANT_Y1] = bant_doku[:, V_W * 2 - kaydir: V_W * 3 - kaydir]
        for n in nesneler:
            x = -40 + (k - n["giris"]) * hiz
            if -60 < x < V_W + 60:
                p, m = nesne_ciz(n["tur"], n["boyut"])
                if n["tur"] != "rondela":
                    R = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), n["faz"] + k * 2, 1.0)
                    p, m = cv2.warpAffine(p, R, p.shape[::-1]), cv2.warpAffine(m, R, m.shape[::-1])
                s = p.shape[0]
                x0, y0 = int(round(x)) - s // 2, n["y"] - s // 2
                xa, xb = max(x0, 0), min(x0 + s, V_W)
                if xb > xa:
                    bolge = g[y0:y0 + s, xa:xb]
                    mm = m[:, xa - x0:xb - x0] > 0
                    bolge[mm] = p[:, xa - x0:xb - x0][mm]
                if sablon_kare is None and not zor and n["tur"] == "rondela" and abs(x - 300) < hiz / 2:
                    sablon_kare = (k, int(round(x)), n["y"])
        if zor:
            g = g * (1 + 0.12 * np.sin(k / 7.0)) + rng.normal(0, 6, g.shape)   # ışık titremesi + gürültü
            g = cv2.blur(g, (5, 1))                                              # yatay hareket bulanıklığı
        g8 = np.clip(np.rint(g), 0, 255).astype(np.uint8)
        if sablon_kare is not None and sablon_kare[0] == k:
            _, sx, sy = sablon_kare
            cv2.imwrite("resimler/sablon_konveyor.png", g8[sy - 36:sy + 36, sx - 36:sx + 36])
        yazici.write(g8)
    yazici.release()
    for i, n in enumerate(nesneler):
        k_cizgi = n["giris"] + (CIZGI_X + 40) / hiz                 # x = 480'e vardığı kare
        if k_cizgi < n_kare:
            gecis.append({"id": i, "tur": n["tur"], "cizgi_karesi": int(np.ceil(k_cizgi)), "y": n["y"]})
    cevap = {"video": f"konveyor_{'zor' if zor else 'kolay'}.mp4", "kare_sayisi": n_kare, "fps": FPS,
             "cizgi_x": CIZGI_X, "dogru_sayi": sum(g["tur"] == "rondela" for g in gecis),
             "tuzaklar": {"kare_pul": sum(g["tur"] == "kare_pul" for g in gecis),
                          "somun": sum(g["tur"] == "somun" for g in gecis)},
             "gecisler": gecis}
    with open(f"resimler/konveyor_{'zor' if zor else 'kolay'}_dogru_cevap.json", "w") as f:
        json.dump(cevap, f, ensure_ascii=False, indent=1)
    print(ad, "kare:", n_kare, "rondela:", cevap["dogru_sayi"], "tuzak:", cevap["tuzaklar"])


video_uret("kolay", zor=False)
video_uret("zor", zor=True)
print("fikstür A:", json.load(open("resimler/fikstur_A_dogru_cevap.json"))["ozet"])
print("fikstür B:", json.load(open("resimler/fikstur_B_dogru_cevap.json"))["ozet"])
