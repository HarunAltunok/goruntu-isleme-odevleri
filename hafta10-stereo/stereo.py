# Hafta 10 ortak fonksiyonlar: veri okuma, kendi blok eşleştirmem, maliyet fonksiyonları,
# kendi SGBM gerçeklemem ve doğruluk ölçümü.
import cv2
import numpy as np

MAKS_FARK = 32          # 1. ve 3. görüntü arasında gerçek fark 10..28 piksel


def veri_oku():
    """sol = 1. görüntü, sağ = 3. görüntü (gri), gerçek fark 3. görüntüye hizalı.
    truedisp.row3.col3 = (3. ve 4. kamera arası fark) * 16. 1 ile 3 arası taban çizgisi 2 kat
    olduğundan: gerçek fark = truedisp / 16 * 2 = truedisp / 8. 0 = bilinmiyor."""
    sol = cv2.imread("resimler/sol_1.png", cv2.IMREAD_GRAYSCALE)
    sag = cv2.imread("resimler/sag_3.png", cv2.IMREAD_GRAYSCALE)
    gt_ham = cv2.imread("resimler/gercek_fark_3.png", cv2.IMREAD_GRAYSCALE)
    return sol, sag, gt_ham.astype(np.float32) / 8, gt_ham > 0


def sag_referansli(fark_fonksiyonu, sol, sag):
    """Fark haritasını sağ görüntüye hizalı üretir: iki görüntü yatay çevrilip yer değiştirilir,
    sonuç tekrar çevrilir. Böylece gerçek fark haritasıyla (3. görüntü) piksel piksel kıyaslanır."""
    return np.fliplr(fark_fonksiyonu(np.fliplr(sag).copy(), np.fliplr(sol).copy()))


def dogruluk(fark, gt, gecerli, esik=1.0):
    """Hatalı piksel oranı (|fark - gerçek| > eşik) ve ortalama mutlak hata.
    Değer üretilemeyen pikseller (nan / negatif) hatalı sayılır."""
    var = np.isfinite(fark) & (fark >= 0)
    f = np.where(var, fark, -1000)
    hata = np.abs(f - gt)[gecerli]
    hata_var = np.abs(f - gt)[gecerli & var]
    return {"hatali_%": float(np.mean(hata > esik) * 100),
            "kapsama_%": float(np.mean(var[gecerli]) * 100),
            "hatali_bulunanlarda_%": float(np.mean(hata_var > esik) * 100) if hata_var.size else float("nan"),
            "ort_hata": float(np.mean(np.minimum(hata, MAKS_FARK)))}


# ------------------------------------------------------------------ pencere toplamı
def pencere_toplami(x, blok):
    """Her pikselin blok x blok komşuluğundaki toplam, integral görüntü (toplamlı tablo) ile.
    Her piksel 4 okuma ile hesaplanır; blok boyutundan bağımsız."""
    r = blok // 2
    p = np.pad(x, r + 1, mode="edge").astype(np.float64)
    ig = p.cumsum(0).cumsum(1)
    h, w = x.shape
    return (ig[blok:blok + h, blok:blok + w] - ig[:h, blok:blok + w]
            - ig[blok:blok + h, :w] + ig[:h, :w]).astype(np.float32)


# ------------------------------------------------------------------ maliyet fonksiyonları
# Hepsi aynı imza: (sol, kaydırılmış sağ, blok) -> piksel başına maliyet (küçük = iyi eşleşme).
def sad(sol, sag, blok):
    """Sum of Absolute Differences"""
    return pencere_toplami(np.abs(sol - sag), blok)


def ssd(sol, sag, blok):
    """Sum of Squared Differences"""
    return pencere_toplami((sol - sag) ** 2, blok)


def zncc(sol, sag, blok):
    """Zero-mean Normalized Cross Correlation; benzerlik [-1, 1], maliyet = 1 - ZNCC."""
    n = blok * blok
    ms, mr = pencere_toplami(sol, blok) / n, pencere_toplami(sag, blok) / n
    kov = pencere_toplami(sol * sag, blok) / n - ms * mr
    vs = pencere_toplami(sol * sol, blok) / n - ms ** 2
    vr = pencere_toplami(sag * sag, blok) / n - mr ** 2
    return 1 - kov / np.sqrt(np.maximum(vs * vr, 1e-6))


def maliyet_hacmi(sol, sag, maliyet_fonksiyonu, blok, maks_fark=MAKS_FARK):
    """C[d, y, x] = sol(x) ile sağ(x - d) bloklarının maliyeti."""
    sol = sol.astype(np.float32)
    sag = sag.astype(np.float32)
    h, w = sol.shape
    hacim = np.full((maks_fark, h, w), np.inf, dtype=np.float32)
    for d in range(maks_fark):
        kaydirilmis = np.empty_like(sag)
        kaydirilmis[:, d:] = sag[:, :w - d]
        kaydirilmis[:, :d] = sag[:, :1]                    # görüntü dışı: kenar tekrarı
        c = maliyet_fonksiyonu(sol, kaydirilmis, blok)
        c[:, :d] = np.inf                                   # sağ görüntüde karşılığı yok
        hacim[d] = c
    return hacim


def blok_eslestirme(sol, sag, maliyet_fonksiyonu=sad, blok=9, maks_fark=MAKS_FARK):
    """Kendi blok eşleştirmem (StereoBM benzeri): her piksel için en düşük maliyetli fark
    (winner-takes-all). maliyet_fonksiyonu parametre olarak verilir (SAD / SSD / ZNCC)."""
    hacim = maliyet_hacmi(sol, sag, maliyet_fonksiyonu, blok, maks_fark)
    return np.argmin(hacim, axis=0).astype(np.float32)


# ------------------------------------------------------------------ SGBM
YONLER_8 = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def yol_maliyeti(C, dy, dx, P1, P2):
    """Tek bir yön r = (dy, dx) boyunca toplanmış maliyet (Hirschmüller 2008):
        L_r(p, d) = C(p, d) + min( L_r(p-r, d),
                                   L_r(p-r, d-1) + P1,  L_r(p-r, d+1) + P1,
                                   min_k L_r(p-r, k) + P2 ) - min_k L_r(p-r, k)
    P1: komşu pikselde farkın 1 değişmesinin cezası (eğimli yüzeyler)
    P2: farkın 1'den fazla sıçramasının cezası (süreksizlikler, nesne sınırları)
    C: (H, W, D). Dönüş: (H, W, D)."""
    H, W, D = C.shape
    L = np.empty_like(C)
    if dx != 0:                                          # sütun sütun ilerle
        sutunlar = range(W) if dx > 0 else range(W - 1, -1, -1)
        onceki = None
        for x in sutunlar:
            c = C[:, x, :]
            if onceki is None:
                L[:, x, :] = c
            else:
                o = np.full_like(onceki, np.nan)        # önceki = (y - dy, x - dx)
                if dy == 0:
                    o[:] = onceki
                elif dy > 0:
                    o[dy:] = onceki[:-dy]
                else:
                    o[:dy] = onceki[-dy:]
                L[:, x, :] = _adim(c, o, P1, P2)
            onceki = L[:, x, :]
    else:                                                # satır satır ilerle
        satirlar = range(H) if dy > 0 else range(H - 1, -1, -1)
        onceki = None
        for y in satirlar:
            c = C[y]
            L[y] = c if onceki is None else _adim(c, onceki, P1, P2)
            onceki = L[y]
    return L


def _adim(c, onceki, P1, P2):
    """c, onceki: (N, D). Önceki pikseli olmayan satırlar (nan) için L = C."""
    yok = np.isnan(onceki[:, 0])
    o = np.where(yok[:, None], 0, onceki)
    min_o = o.min(axis=1, keepdims=True)
    asagi = np.full_like(o, np.inf); asagi[:, 1:] = o[:, :-1] + P1
    yukari = np.full_like(o, np.inf); yukari[:, :-1] = o[:, 1:] + P1
    en_iyi = np.minimum(np.minimum(o, asagi), np.minimum(yukari, min_o + P2))
    return np.where(yok[:, None], c, c + en_iyi - min_o)


def sgbm(sol, sag, P1=8.0, P2=32.0, blok=5, yonler=YONLER_8, maks_fark=MAKS_FARK):
    """Kendi Semi-Global Block Matching gerçeklemem.
    1) Piksel maliyeti: blok x blok ortalama mutlak fark (gri seviye birimi)
    2) 8 yönde yol maliyetleri toplanır
    3) Toplam maliyette en küçük fark seçilir"""
    hacim = maliyet_hacmi(sol, sag, sad, blok, maks_fark) / (blok * blok)
    hacim[~np.isfinite(hacim)] = 255.0                    # karşılığı olmayanlara yüksek maliyet
    C = np.ascontiguousarray(np.moveaxis(hacim, 0, -1))  # (H, W, D)
    S = np.zeros_like(C)
    for dy, dx in yonler:
        S += yol_maliyeti(C, dy, dx, P1, P2)
    return np.argmin(S, axis=2).astype(np.float32)


def renkli_fark(fark, maks=MAKS_FARK):
    """Fark haritasını renklendirir: kırmızı/sarı = büyük fark = yakın, mavi = uzak, siyah = geçersiz."""
    f = np.nan_to_num(fark, nan=-1)
    renkli = cv2.applyColorMap(np.clip(f * 255 / maks, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    renkli[f < 0] = 0
    return renkli
