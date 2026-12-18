# =============================================================================
# Fason Stok Risk Ajanı  |  ENM457/458 Lisans Tezi
# Modeller: XGBoost · SVM · Random Forest · Isolation Forest
#
# SIZINTISIZ SÜRÜM (v2). Risk etiketi stok gününün eşiklerinden üretildiği için stok günü ve
# türevleri (stok yaş günü, aylık tüketim = miktar / stok günü) modele GİRDİ OLARAK VERİLMEZ;
# verilirse model yalnızca etiket kuralını geri öğrenir (tek eşik kuralı bile F1 ≈ 0,99 yapar).
# Model şu soruyu yanıtlar: "stok günü bilinmeden, parti ve tedarikçi özelliklerinden risk
# sınıfı ne kadar öngörülebilir?"  Operasyonel risk sınıfı ise kural (eşik) ile belirlenir.
#
#   - 8 özellik: kayıt bazlı 4 (miktar, kalan kapasite ayı, satış adedi, segment kodu) +
#     tedarikçi bazlı 4 (ortalama / medyan / maksimum stok günü, risk skoru)
#   - Tedarikçi istatistikleri her CV katında yalnızca o katın eğitim kısmından hesaplanır
#   - Parti bazlı katlama (StratifiedGroupKFold): aynı parti 14 haftalık raporda tekrar
#     ettiği için bir partinin tüm kayıtları ya eğitimde ya testte yer alır
#   - Eksik değerler KNNImputer ile; SVM için StandardScaler
#   - k=7, Macro F1; Gap = Train F1 − Test F1
#   - SVM (linear, C=100) · RF (200, depth 10, leaf 3) · XGBoost (200, depth 6, lr 0.10)
#   - Isolation Forest: 200 ağaç, kontaminasyon = (ACİL+KRİTİK)/N, ROC-AUC (ACİL pozitif)
#   - Karşılaştırma için final rapordaki sızıntılı kurulum (11 özellik, kayıt bazlı katlama)
#     da ölçülür ve "veri_sizintisi" altında raporlanır
#
# Kullanım:
#   python fason_stok_ai.py          analiz + fason_analiz_sonuc.json
#   python fason_stok_ai.py --grid   hiperparametre tabloları (SVM grid, RF ablasyon, XGB grid)
# =============================================================================

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.impute import KNNImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("[UYARI] xgboost kurulu değil. pip install xgboost")

# =============================================================================
# AYARLAR
# =============================================================================

_KLASOR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(_KLASOR, "fason_stok_raporu.xlsx")
SHEET_NAME = "Sheet1"
MOQ_PATH   = os.path.join(_KLASOR, "..", "stok_risk", "moq.xlsx")   # satış adedi kaynağı
SEG_PATH   = os.path.join(_KLASOR, "..", "stok_risk", "seg.xlsx")   # ürün segmenti kaynağı

CV_KATMAN    = 7
RANDOM_STATE = 42
SINIFLAR     = ["ACİL", "KRİTİK", "RİSKLİ", "İZLE", "NORMAL"]

# Etiket eşikleri (gün): ≤15 NORMAL, 16–30 İZLE, 31–60 RİSKLİ, 61–180 KRİTİK, >180 ACİL
ESIK_ACIL, ESIK_KRITIK, ESIK_RISKLI, ESIK_IZLE = 180, 60, 30, 15

# Etiketi doğrudan belirleyen özellikler — modele verilmez (yalnızca sızıntı karşılaştırmasında kullanılır)
SIZINTILI_OZELLIKLER = ["Stok_Gun", "Stok_Yas_Gun", "Aylik_Tuketim"]
KAYIT_OZELLIKLERI = ["Miktar", "Kalan_Kapasite_Ay", "Satis_Adedi", "Segment_Kodu"]
TEDI_OZELLIKLERI  = ["Tedi_Ort_Stok_Gun", "Tedi_Medyan_Stok_Gun", "Tedi_Maks_Stok_Gun",
                     "Tedi_Risk_Skoru"]
ÖZELLIKLER = KAYIT_OZELLIKLERI + TEDI_OZELLIKLERI
RAPOR_OZELLIKLERI = SIZINTILI_OZELLIKLER + ÖZELLIKLER      # final rapordaki 11 özellik


# =============================================================================
# BÖLÜM 1 — ETİKET, AKSİYON
# =============================================================================

def _risk_etiketi(row) -> str:
    """Stok_Gun eşiklerine göre risk etiketi (dict ya da DataFrame satırı alır)."""
    sg = float(row.get("Stok_Gun", 0) or 0)
    if sg > ESIK_ACIL:   return "ACİL"
    if sg > ESIK_KRITIK: return "KRİTİK"
    if sg > ESIK_RISKLI: return "RİSKLİ"
    if sg > ESIK_IZLE:   return "İZLE"
    return "NORMAL"


def aksiyon_sec(risk: str, gun: float, miktar: float) -> str:
    if risk == "ACİL":
        if gun > 300:
            return "Get finance approval for a scrap-or-return decision; set a stock block in SAP"
        if miktar > 1000:
            return "Assess an urgent sales channel (B-grade / discount market); review the supplier contract"
        return "Call an urgent supplier meeting; start an SAP escalation"
    if risk == "KRİTİK":
        if miktar > 500:
            return "Place no new orders and freeze the open order; prepare a stock-reduction plan"
        if gun > 120:
            return "Contact the supplier within 24 hours; get a quote from an alternative supplier"
        return "Contact the supplier within 24 hours; start weekly progress tracking"
    if risk == "RİSKLİ":
        if gun > 45:
            return "Add to the weekly watch list; alert sales planning"
        return "Add to the weekly watch list; start a supplier performance review"
    if risk == "İZLE":
        if gun > 22:
            return "Monthly check; postpone the reorder decision and watch the sales trend"
        return "A monthly check is enough; standard process continues"
    return "Routine monitoring; standard order cycle continues"


# =============================================================================
# BÖLÜM 2 — VERİ YÜKLEME VE KAYIT BAZLI ÖZELLİKLER
# =============================================================================

def _dis_veri_ekle(df: pd.DataFrame) -> pd.DataFrame:
    """Satış adedi (moq.xlsx) ve ürün segmenti (seg.xlsx) bilgisini malzeme koduna göre ekler.
    Eşleşmeyen kayıtlarda Satis_Adedi boş kalır ve KNN ile tamamlanır."""
    df["Satis_Adedi"]  = np.nan
    df["Segment_Kodu"] = -1.0
    try:
        moq = pd.read_excel(MOQ_PATH, sheet_name="Satış Durumu Listesi",
                            usecols=["Malzeme", "Fırın Çıkışı Kodu", "Sales 12M M2(dec23-nov24 dz)"])
        moq.columns = ["Malzeme", "Firin_Kodu", "Satis"]
        moq["Malzeme"] = moq["Malzeme"].astype(str).str.strip()
        moq["Satis"]   = pd.to_numeric(moq["Satis"], errors="coerce")
        moq = moq.drop_duplicates("Malzeme")
        df["Satis_Adedi"] = df["Malzeme"].map(moq.set_index("Malzeme")["Satis"])
        try:
            seg = pd.read_excel(SEG_PATH, usecols=["Fırın Çıkışı Kodu", "Ürün Segmentasyonu"]).dropna()
            seg.columns = ["Firin_Kodu", "Segment"]
            seg = seg.drop_duplicates("Firin_Kodu")
            kodlar = {s: float(i) for i, s in enumerate(sorted(seg["Segment"].astype(str).unique()))}
            mal_seg = moq.merge(seg, on="Firin_Kodu", how="left").set_index("Malzeme")["Segment"]
            df["Segment_Kodu"] = df["Malzeme"].map(mal_seg).astype(str).map(kodlar).fillna(-1.0)
        except Exception as e:
            print(f"[BİLGİ] seg.xlsx okunamadı ({e}); segment kodu -1")
    except Exception as e:
        print(f"[BİLGİ] moq.xlsx okunamadı ({e}); satış adedi boş")
    return df


def _kayit_ozellikleri(df: pd.DataFrame) -> pd.DataFrame:
    """Kayıt bazlı türetilmiş özellikler (tedarikçi istatistiği içermez, sızıntı riski yok)."""
    # Stok yaş günü: giriş tarihinden rapor tarihine kadar geçen gün
    yas = (pd.to_datetime(df["Rapor_Tarihi"]) - pd.to_datetime(df["Giris_Tarihi"])).dt.days
    df["Stok_Yas_Gun"] = yas.where(yas >= 0).fillna(df["Stok_Gun"]).astype(float)
    # Aylık tüketim tahmini: miktar / stok günü
    df["Aylik_Tuketim"] = df["Miktar"] / df["Stok_Gun"].clip(lower=1)
    # Kalan kapasite ayı: eldeki miktarın aylık satışa oranı (satış verisi yoksa boş → KNN)
    aylik_satis = df["Satis_Adedi"] / 12.0
    df["Kalan_Kapasite_Ay"] = np.where(aylik_satis > 0, df["Miktar"] / aylik_satis, np.nan)
    return df


def load_and_prepare(data_path: str = DATA_PATH, sheet: str = SHEET_NAME) -> pd.DataFrame:
    """fason_stok_raporu.xlsx dosyasını okur ve model için hazırlar."""
    df = pd.read_excel(data_path, sheet_name=sheet, engine="openpyxl")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "Tedarikçi": "Tedarikci", "Tahditsiz klnb.": "Miktar", "Stok Gün": "Stok_Gun",
        "Malzeme kısa metni": "Malzeme_Aciklama", "MALZEME+PARTİ": "Parti_Key",
        "Temel ölçü birimi": "Birim", "Rapor Tarihi": "Rapor_Tarihi", "Giriş Tarihi": "Giris_Tarihi",
    })
    df["Tedarikci"] = df["Tedarikci"].astype(str).str.strip()      # "Beta Ceramics" / "Beta Ceramics " ayrımını giderir
    df["Malzeme"]   = df["Malzeme"].astype(str).str.strip()
    # Sayısala dönüşmeyen değerler NaN → 0
    df["Stok_Gun"]  = pd.to_numeric(df["Stok_Gun"], errors="coerce").fillna(0).astype(float)
    df["Miktar"]    = pd.to_numeric(df["Miktar"],   errors="coerce").fillna(0).astype(float)
    for kol, varsayilan in [("Malzeme_Aciklama", ""), ("Birim", "M2")]:
        if kol not in df.columns:
            df[kol] = varsayilan
    if "Parti_Key" not in df.columns:
        df["Parti_Key"] = df["Malzeme"]
    for kol in ("Rapor_Tarihi", "Giris_Tarihi"):
        df[kol] = pd.to_datetime(df[kol], errors="coerce") if kol in df.columns else pd.NaT

    df = _kayit_ozellikleri(_dis_veri_ekle(df))
    df["Risk_Seviyesi"] = df.apply(_risk_etiketi, axis=1)
    print(f"[VERİ] {len(df)} kayıt — {df['Parti_Key'].nunique()} farklı parti, "
          f"{df['Rapor_Tarihi'].nunique()} rapor tarihi, tedarikçiler: {sorted(df['Tedarikci'].unique())}")
    return df.reset_index(drop=True)


def generate_mock_data(n: int = 1742, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Gerçek Excel yokken demo için sentetik veri (gerçek dosyayla aynı sütun yapısı)."""
    rng = np.random.default_rng(seed)
    tedi  = rng.choice(["Beta Ceramics", "Gamma Tiles", "Delta Surfaces", "Epsilon Fason", "Zeta Ceramics", "Theta Porcelain"], size=n,
                       p=[0.35, 0.24, 0.14, 0.15, 0.06, 0.06])
    olcek = pd.Series(tedi).map({"Beta Ceramics": 38, "Gamma Tiles": 50, "Delta Surfaces": 42, "Epsilon Fason": 21,
                                 "Zeta Ceramics": 25, "Theta Porcelain": 20}).values
    gun   = np.round(rng.gamma(shape=1.1, scale=olcek)).clip(0, 400)
    ebat  = rng.choice(["30X60", "60X120", "45X45", "60X60", "30X30", "90X90"], size=n)
    renk  = rng.choice(["BEYAZ MAT", "GRİ R10B", "ANTRASİT", "BROWN R10", "FLAKES R9", "KREM"], size=n)
    kod   = np.array([f"K{rng.integers(100, 280):06d}" for _ in range(n)])
    rapor = pd.Timestamp("2026-01-26") + pd.to_timedelta(rng.integers(0, 14, n) * 7, unit="D")
    df = pd.DataFrame({
        "Tedarikci": tedi, "Malzeme": kod,
        "Malzeme_Aciklama": [f"{e} {r} Fason" for e, r in zip(ebat, renk)],
        "Parti_Key": [f"{k}-{rng.integers(1, 4)}" for k in kod],
        "Miktar": rng.lognormal(6.0, 1.3, n).round(1), "Birim": "M2", "Stok_Gun": gun,
        "Rapor_Tarihi": rapor, "Giris_Tarihi": rapor - pd.to_timedelta(gun, unit="D"),
        "Satis_Adedi": np.where(rng.random(n) < 0.45, rng.lognormal(8.5, 1.2, n), np.nan),
        "Segment_Kodu": rng.integers(-1, 3, n).astype(float),
    })
    df = _kayit_ozellikleri(df)
    df["Risk_Seviyesi"] = df.apply(_risk_etiketi, axis=1)
    return df


# =============================================================================
# BÖLÜM 3 — TEDARİKÇİ İSTATİSTİKLERİ (fold içi)
# =============================================================================

def tedarikci_istatistik(df_fit: pd.DataFrame) -> pd.DataFrame:
    """Tedarikçi bazlı istatistikleri YALNIZCA df_fit üzerinden hesaplar.
    Risk skoru (0–1): 0.5·ortalama + 0.3·maksimum + 0.2·kayıt sayısı; her bileşen
    en yüksek tedarikçiye göre ölçeklenir."""
    g = df_fit.groupby("Tedarikci")["Stok_Gun"].agg(["mean", "median", "max", "count"])
    skor = 0.5 * g["mean"] / (g["mean"].max() or 1) + 0.3 * g["max"] / (g["max"].max() or 1) \
         + 0.2 * g["count"] / (g["count"].max() or 1)
    return pd.DataFrame({"Tedi_Ort_Stok_Gun": g["mean"], "Tedi_Medyan_Stok_Gun": g["median"],
                         "Tedi_Maks_Stok_Gun": g["max"], "Tedi_Risk_Skoru": skor.round(4)})


def tedi_ozellik_ekle(df: pd.DataFrame, istatistik: pd.DataFrame) -> pd.DataFrame:
    """Hesaplanmış tedarikçi istatistiklerini kayıtlara uygular (bilinmeyen tedarikçi → genel ortalama)."""
    d = df.drop(columns=[k for k in TEDI_OZELLIKLERI if k in df.columns]).join(istatistik, on="Tedarikci")
    for k in TEDI_OZELLIKLERI:
        d[k] = d[k].fillna(istatistik[k].mean())
    return d


def ozellik_hazirla(df: pd.DataFrame) -> tuple:
    """(X, y, özellik adları). Tedarikçi sütunları yoksa tüm veri üzerinden hesaplanır."""
    if not set(TEDI_OZELLIKLERI) <= set(df.columns):
        df = tedi_ozellik_ekle(df, tedarikci_istatistik(df))
    return df[ÖZELLIKLER].astype(float).values, df["Risk_Seviyesi"].values, list(ÖZELLIKLER)


# =============================================================================
# BÖLÜM 4 — MODELLER VE ÇAPRAZ DOĞRULAMA
# =============================================================================

def _svm(kernel="linear", C=100, gamma="scale", probability=False):
    return make_pipeline(KNNImputer(n_neighbors=5), StandardScaler(),
                         SVC(kernel=kernel, C=C, gamma=gamma, class_weight="balanced",
                             decision_function_shape="ovr", probability=probability,
                             random_state=RANDOM_STATE))


def _rf(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced"):
    return make_pipeline(KNNImputer(n_neighbors=5),
                         RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                                min_samples_leaf=min_samples_leaf, class_weight=class_weight,
                                                random_state=RANDOM_STATE, n_jobs=-1))


def _xgb(n_estimators=200, max_depth=6, learning_rate=0.10):
    return make_pipeline(KNNImputer(n_neighbors=5),
                         XGBClassifier(objective="multi:softprob", n_estimators=n_estimators,
                                       max_depth=max_depth, learning_rate=learning_rate, subsample=0.8,
                                       colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                                       random_state=RANDOM_STATE, verbosity=0))


def modelleri_tanimla(olasilik: bool = False) -> dict:
    """Final rapordaki nihai konfigürasyonlar."""
    modeller = {}
    if XGB_OK:
        modeller["XGBoost"] = {"model": _xgb(), "agirlik": True, "renk": "#D4924A", "kisa": "XGB"}
    modeller["Random Forest"] = {"model": _rf(), "agirlik": False, "renk": "#5B9CD6", "kisa": "RF"}
    modeller["SVM"] = {"model": _svm(probability=olasilik), "agirlik": False, "renk": "#AB82D8", "kisa": "SVM",
                       "etiket": "SVM (linear, C=100)"}
    return modeller


def _egit(model, X, y, agirlik: bool):
    """XGBoost'ta sınıf dengesi sample_weight ile, RF ve SVM'de class_weight='balanced' ile sağlanır."""
    model = clone(model)
    if agirlik:
        model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": compute_sample_weight("balanced", y)})
    else:
        model.fit(X, y)
    return model


def cv_degerlendir(df: pd.DataFrame, model, agirlik: bool = False, k: int = CV_KATMAN,
                   parti_bazli: bool = True, ozellikler: list | None = None) -> dict:
    """k-katlı tabakalı CV. Tedarikçi istatistikleri her katta yalnızca eğitim kısmından hesaplanır.
    parti_bazli=True: aynı partinin kayıtları eğitim ve test arasında bölünmez.
    ozellikler: varsayılan sızıntısız ÖZELLIKLER; RAPOR_OZELLIKLERI verilirse rapordaki kurulum."""
    ozellikler = ozellikler or ÖZELLIKLER
    le = LabelEncoder().fit(df["Risk_Seviyesi"])
    y  = le.transform(df["Risk_Seviyesi"])
    etiketler = np.arange(len(le.classes_))
    if parti_bazli:
        katlar = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE) \
                 .split(df, y, groups=df["Parti_Key"].astype(str))
    else:
        katlar = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE).split(df, y)
    s = {"f1": [], "train_f1": [], "acc": [], "prec": [], "rec": [], "sinif": []}
    for tr, vl in katlar:
        ist = tedarikci_istatistik(df.iloc[tr])          # yalnızca eğitim katı
        d_tr, d_vl = tedi_ozellik_ekle(df.iloc[tr], ist), tedi_ozellik_ekle(df.iloc[vl], ist)
        X_tr, X_vl = d_tr[ozellikler].astype(float).values, d_vl[ozellikler].astype(float).values
        m = _egit(model, X_tr, y[tr], agirlik)
        tahmin = m.predict(X_vl)
        s["f1"].append(f1_score(y[vl], tahmin, average="macro", zero_division=0))
        s["train_f1"].append(f1_score(y[tr], m.predict(X_tr), average="macro", zero_division=0))
        s["acc"].append(accuracy_score(y[vl], tahmin))
        s["prec"].append(precision_score(y[vl], tahmin, average="macro", zero_division=0))
        s["rec"].append(recall_score(y[vl], tahmin, average="macro", zero_division=0))
        s["sinif"].append(f1_score(y[vl], tahmin, average=None, labels=etiketler, zero_division=0))
    f1, train = float(np.mean(s["f1"])), float(np.mean(s["train_f1"]))
    return {"f1": round(f1, 4), "f1_std": round(float(np.std(s["f1"])), 4), "train_f1": round(train, 4),
            "gap": round(train - f1, 4), "acc": round(float(np.mean(s["acc"])), 4),
            "prec": round(float(np.mean(s["prec"])), 4), "rec": round(float(np.mean(s["rec"])), 4),
            "sinif_f1": {str(c): round(float(v), 4) for c, v in zip(le.classes_, np.mean(s["sinif"], axis=0))}}


def compare_models(df: pd.DataFrame) -> tuple:
    """Üç modeli sızıntısız kurulumla (stok günü yok, parti bazlı k=7 CV) karşılaştırır, rapordaki
    sızıntılı kurulumu da ölçer ve en iyi modeli tüm veriyle eğitir.
    Döner: (model paketi, tablo, sızıntı karşılaştırması)"""
    print(f"\n{'='*78}\n  Fason Stok Risk — Model Karşılaştırması  (sızıntısız: stok günü yok, parti bazlı k={CV_KATMAN} CV)\n{'='*78}")
    print(f"  {'Model':<22} {'Macro F1':>9} {'±':>7} {'Train F1':>9} {'Gap':>8} {'Doğruluk':>9}")
    modeller, sonuc = modelleri_tanimla(), {}
    for ad, b in modeller.items():
        r = sonuc[ad] = cv_degerlendir(df, b["model"], b["agirlik"])
        print(f"  {b.get('etiket', ad):<22} {r['f1']:>9.4f} {r['f1_std']:>7.3f} {r['train_f1']:>9.4f} {r['gap']:>8.4f} {r['acc']*100:>8.2f}%")

    en_iyi = max(sonuc, key=lambda a: sonuc[a]["f1"])
    # Karşılaştırma: final rapordaki kurulum (stok günü girdi, kayıt bazlı katlama) ve tek eşik kuralı
    eski = cv_degerlendir(df, modeller[en_iyi]["model"], modeller[en_iyi]["agirlik"],
                          parti_bazli=False, ozellikler=RAPOR_OZELLIKLERI)
    sans = float(f1_score(df["Risk_Seviyesi"], [df["Risk_Seviyesi"].mode()[0]] * len(df),
                          average="macro", zero_division=0))
    sizinti = {"model": en_iyi, "sizintili_f1": eski["f1"], "sizintisiz_f1": sonuc[en_iyi]["f1"],
               "delta": round(eski["f1"] - sonuc[en_iyi]["f1"], 4), "taban_f1": round(sans, 4)}
    print(f"\n  Sızıntı karşılaştırması ({en_iyi}): rapordaki kurulum (stok günü girdi, kayıt bazlı katlama) "
          f"→ {eski['f1']:.4f}\n    sızıntısız kurulum → {sonuc[en_iyi]['f1']:.4f}  (Δ = {sizinti['delta']:+.4f}); "
          f"hep en sık sınıfı söyleyen taban → {sans:.4f}")

    tablo = pd.DataFrame([{"model": ad, "etiket": modeller[ad].get("etiket", ad),
                           "key": modeller[ad]["kisa"].lower(), "renk": modeller[ad]["renk"], **sonuc[ad]}
                          for ad in modeller])

    # Servis modeli: en iyi model, tüm veriyle (olasılık çıktısı açık)
    le = LabelEncoder().fit(df["Risk_Seviyesi"])
    ist = tedarikci_istatistik(df)
    X, y_str, _ = ozellik_hazirla(tedi_ozellik_ekle(df, ist))
    servis = modelleri_tanimla(olasilik=True)[en_iyi]
    paket = {"model": _egit(servis["model"], X, le.transform(y_str), servis["agirlik"]),
             "le": le, "isim": en_iyi, "istatistik": ist}
    print(f"  Nihai model: {en_iyi}  (Macro F1 = {sonuc[en_iyi]['f1']:.4f})")
    return paket, tablo, sizinti


# =============================================================================
# BÖLÜM 5 — ISOLATION FOREST (denetimsiz anomali tespiti)
# =============================================================================

def isolation_forest_analiz(df: pd.DataFrame) -> dict:
    """200 ağaç; kontaminasyon = (ACİL + KRİTİK) / N; ROC-AUC'de yalnızca ACİL pozitif sınıf."""
    X, y_str, _ = ozellik_hazirla(df)
    X = StandardScaler().fit_transform(KNNImputer(n_neighbors=5).fit_transform(X))
    kontaminasyon = float(np.clip(np.isin(y_str, ["ACİL", "KRİTİK"]).mean(), 0.01, 0.50))
    isf = IsolationForest(n_estimators=200, contamination=kontaminasyon,
                          random_state=RANDOM_STATE, n_jobs=-1).fit(X)
    skorlar = isf.score_samples(X)              # daha negatif = daha anomal
    anomal  = isf.predict(X) == -1
    acil    = (y_str == "ACİL")
    auc = float(roc_auc_score(acil.astype(int), -skorlar)) if 0 < acil.sum() < len(df) else float("nan")

    a = df[anomal].assign(IF_Skor=skorlar[anomal]).sort_values("IF_Skor").head(20)
    anormaliler = [{"tedarikci": str(r["Tedarikci"]), "malzeme": str(r.get("Malzeme_Aciklama") or r["Malzeme"]),
                    "stok_gun": round(float(r["Stok_Gun"]), 1), "skor": round(float(r["IF_Skor"]), 4),
                    "gercek_risk": str(r["Risk_Seviyesi"])} for _, r in a.iterrows()]
    print(f"  Isolation Forest — ROC-AUC (ACİL pozitif): {auc:.4f} | kontaminasyon {kontaminasyon:.3f} | "
          f"anomali {int(anomal.sum())} / {len(df)}, yakalanan ACİL {int((anomal & acil).sum())} / {int(acil.sum())}")
    return {"auc": round(auc, 4), "anormaliler": anormaliler, "kontaminasyon": round(kontaminasyon, 4),
            "n_anomali": int(anomal.sum()), "yakalanan_acil": int((anomal & acil).sum())}


# =============================================================================
# BÖLÜM 6 — TAHMİN
# =============================================================================

def predict_all(paket: dict | None, df: pd.DataFrame) -> pd.DataFrame:
    """Operasyonel risk sınıfı (Risk_Seviyesi) stok günü eşiklerinden gelir ve aksiyonu belirler.
    ML_Risk: modelin stok gününü görmeden yaptığı tahmin (paket None ise kural etiketiyle aynı)."""
    ist = paket["istatistik"] if paket else tedarikci_istatistik(df)
    df = tedi_ozellik_ekle(df, ist)
    if not paket:
        df["ML_Risk"], df["Guven_Skoru"] = df.apply(_risk_etiketi, axis=1), 1.0
    else:
        X, _, _ = ozellik_hazirla(df)
        df["ML_Risk"]     = paket["le"].inverse_transform(paket["model"].predict(X))
        df["Guven_Skoru"] = paket["model"].predict_proba(X).max(axis=1)
    df["Aksiyon_Onerisi"] = [aksiyon_sec(r, g, m) for r, g, m in zip(df["Risk_Seviyesi"], df["Stok_Gun"], df["Miktar"])]
    df["Risk_Nedeni"] = ("Stok günü " + df["Stok_Gun"].round(0).astype(int).astype(str)
                         + " | tedarikçi ort. " + df["Tedi_Ort_Stok_Gun"].round(1).astype(str)
                         + " gün | tedarikçi risk skoru " + df["Tedi_Risk_Skoru"].round(2).astype(str))
    return df


def tek_kayit_tahmin(paket: dict | None, girdi: dict) -> dict:
    """Tek bir fason kaydı için anlık risk (proxy /api/fason-tahmin).
    girdi: {tedarikci, stok_gun, miktar, satis_adedi?, segment_kodu?}
    risk  : stok günü eşiklerinden (kesin, kural tabanlı)
    ml    : modelin stok gününü görmeden, parti ve tedarikçi özelliklerinden tahmini (paket varsa)"""
    gun    = float(girdi.get("stok_gun", 0) or 0)
    miktar = float(girdi.get("miktar", girdi.get("siparis_miktari", 0)) or 0)
    risk   = _risk_etiketi({"Stok_Gun": gun})
    cevap  = {"risk": risk, "aksiyon": aksiyon_sec(risk, gun, miktar), "guven": 1.0, "mod": "kural_tabanlı"}
    if not paket:
        return cevap
    satis = girdi.get("satis_adedi")
    satis = float(satis) if satis not in (None, "") else np.nan
    satir = pd.DataFrame([{
        "Tedarikci": str(girdi.get("tedarikci", "")).strip(), "Miktar": miktar, "Satis_Adedi": satis,
        "Kalan_Kapasite_Ay": miktar / (satis / 12) if satis > 0 else np.nan,
        "Segment_Kodu": float(girdi.get("segment_kodu", -1)),
    }])
    X = tedi_ozellik_ekle(satir, paket["istatistik"])[ÖZELLIKLER].astype(float).values
    olasilik = paket["model"].predict_proba(X)[0]
    cevap["ml"] = {"risk": str(paket["le"].inverse_transform([int(np.argmax(olasilik))])[0]),
                   "guven": round(float(olasilik.max()), 3), "model": paket["isim"],
                   "olasiliklar": {str(c): round(float(p), 3) for c, p in zip(paket["le"].classes_, olasilik)}}
    return cevap


# =============================================================================
# BÖLÜM 7 — ANA FONKSİYON
# =============================================================================

SON_PAKET = None      # son eğitilen servis modeli (proxy anlık tahmin için kullanır)


def run_all(data_path: str = DATA_PATH, sheet: str = SHEET_NAME) -> dict:
    """Tüm analizi çalıştırır; proxy.py bu fonksiyonu çağırır."""
    global SON_PAKET
    is_mock = False
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"{data_path} bulunamadı")
        df = load_and_prepare(data_path, sheet)
    except Exception as e:
        print(f"[BİLGİ] Gerçek veri yüklenemedi ({e}), sentetik veri üretiliyor...")
        df, is_mock = generate_mock_data(1742), True

    paket, tablo, sizinti = compare_models(df)
    SON_PAKET = paket
    isf_sonuc = isolation_forest_analiz(df)
    sonuc_df  = predict_all(paket, df)

    # Operasyonel dağılım kural etiketinden gelir; model tahmini ayrı raporlanır
    risk_dagilim   = {s: int((sonuc_df["Risk_Seviyesi"] == s).sum()) for s in SINIFLAR}
    gercek_dagilim = dict(risk_dagilim)

    tedi = sonuc_df.groupby("Tedarikci").agg(
        risk_skoru=("Tedi_Risk_Skoru", "first"),
        acil=("Risk_Seviyesi", lambda x: int((x == "ACİL").sum())),
        kritik=("Risk_Seviyesi", lambda x: int((x == "KRİTİK").sum())),
        riskli=("Risk_Seviyesi", lambda x: int((x == "RİSKLİ").sum())),
        toplam=("Risk_Seviyesi", "count"), ort_stok_gun=("Stok_Gun", "mean"), maks_stok_gun=("Stok_Gun", "max"),
    ).sort_values("risk_skoru", ascending=False)
    tedarikci_ozet = [{"ad": str(ad), "risk_skoru": round(float(r.risk_skoru), 3), "acil": int(r.acil),
                       "kritik": int(r.kritik), "riskli": int(r.riskli), "toplam": int(r.toplam),
                       "ort_stok_gun": round(float(r.ort_stok_gun), 1), "maks_stok_gun": int(r.maks_stok_gun)}
                      for ad, r in tedi.iterrows()]

    # En kritik kayıtlar: her partinin en yüksek stok günlü kaydı (aynı parti haftalık raporlarda tekrar eder)
    acil = (sonuc_df[sonuc_df["Risk_Seviyesi"] == "ACİL"].sort_values("Stok_Gun", ascending=False)
            .drop_duplicates("Parti_Key"))
    kritik_kayitlar = [{"tedarikci": str(r["Tedarikci"]), "malzeme": str(r.get("Malzeme_Aciklama") or r["Malzeme"]),
                        "stok_gun": round(float(r["Stok_Gun"]), 1), "miktar": round(float(r["Miktar"]), 0),
                        "birim": "m²" if str(r.get("Birim", "M2")).upper() == "M2" else str(r.get("Birim")),
                        "risk": str(r["Risk_Seviyesi"]), "aksiyon": str(r["Aksiyon_Onerisi"])[:150],
                        "guven": 1.0} for _, r in acil.head(10).iterrows()]

    model_karsilastirma = [{"model": str(r["model"]), "etiket": str(r["etiket"]), "key": str(r["key"]),
                            "renk": str(r["renk"]), "f1": float(r["f1"]), "f1_std": float(r["f1_std"]),
                            "train_f1": float(r["train_f1"]), "gap": float(r["gap"]),
                            "acc": round(float(r["acc"]) * 100, 2), "prec": float(r["prec"]),
                            "rec": float(r["rec"]), "sinif_f1": r["sinif_f1"]} for _, r in tablo.iterrows()]
    model_karsilastirma.append({"model": "Isolation Forest", "key": "iforest", "renk": "#4EC49A",
                                "f1": None, "auc": isf_sonuc["auc"], "anomali": True})

    return {
        "meta": {
            "toplam_kayit": len(sonuc_df), "farkli_parti": int(sonuc_df["Parti_Key"].nunique()),
            "analiz_tarihi": pd.Timestamp.now().strftime("%d.%m.%Y %H:%M"),
            "veri_kaynagi": "Sentetik Demo Verisi" if is_mock else os.path.basename(data_path),
            "is_mock": is_mock, "kullanilan_model": paket["isim"], "cv_katman": CV_KATMAN,
            "ozellikler": ÖZELLIKLER, "cikarilan_ozellikler": SIZINTILI_OZELLIKLER,
            "katlama": "parti bazlı (StratifiedGroupKFold)",
        },
        "risk_dagilim": risk_dagilim, "gercek_dagilim": gercek_dagilim,
        "tedarikci_ozet": tedarikci_ozet, "kritik_kayitlar": kritik_kayitlar,
        "model_karsilastirma": model_karsilastirma, "veri_sizintisi": sizinti,
        "isolation_forest": isf_sonuc,
    }


# =============================================================================
# BÖLÜM 8 — HİPERPARAMETRE ANALİZİ (rapor Tablo 2.3.2.4.1 – 2.3.2.6.3)
# =============================================================================

def hiperparametre_analizi(df: pd.DataFrame) -> dict:
    """SVM grid search (9 kombinasyon), RF ablasyonu (k = 3, 5, 7) ve XGBoost grid search."""
    cikti = {}

    print(f"\n--- SVM grid search (k={CV_KATMAN} CV, Macro F1) ---")
    print(f"  {'kernel':<8}{'C':>5} {'gamma':<7}{'Test F1':>9}{'Train F1':>10}{'Gap':>8}")
    kombinasyonlar = [("rbf", C, g) for C in (1, 10, 100) for g in ("scale", "auto")] + \
                     [("linear", C, "scale") for C in (1, 10, 100)]
    cikti["svm_grid"] = []
    for kernel, C, gamma in kombinasyonlar:
        r = cv_degerlendir(df, _svm(kernel, C, gamma))
        cikti["svm_grid"].append({"kernel": kernel, "C": C, "gamma": gamma if kernel == "rbf" else "—",
                                  "test_f1": r["f1"], "train_f1": r["train_f1"], "gap": r["gap"]})
        print(f"  {kernel:<8}{C:>5} {gamma if kernel == 'rbf' else '—':<7}{r['f1']:>9.4f}{r['train_f1']:>10.4f}{r['gap']:>8.4f}")

    print("\n--- RF ablasyonu (her seferinde tek parametre; taban: 200 ağaç, depth 10, leaf 3, balanced) ---")
    ozel = {0: 1.0, 1: 2.0, 2: 1.0, 3: 1.0, 4: 1.0}        # 'custom': ikinci sınıfa (KRİTİK) 2 kat ağırlık
    deneyler = {"n_estimators": [100, 200, 300], "max_depth": [5, 10, None],
                "min_samples_leaf": [1, 3, 10], "class_weight": [None, "balanced", "custom"]}
    cikti["rf_ablasyon"] = {}
    for parametre, degerler in deneyler.items():
        print(f"  {parametre:<18}{'k=3':>9}{'k=5':>9}{'k=7':>9}")
        cikti["rf_ablasyon"][parametre] = []
        for d in degerler:
            arg = {parametre: (ozel if d == "custom" else d)}
            f1 = {k: cv_degerlendir(df, _rf(**arg), k=k)["f1"] for k in (3, 5, 7)}
            cikti["rf_ablasyon"][parametre].append({"deger": str(d), **{f"k{k}": v for k, v in f1.items()}})
            print(f"  {str(d):<18}{f1[3]:>9.4f}{f1[5]:>9.4f}{f1[7]:>9.4f}")

    if XGB_OK:
        print(f"\n--- XGBoost grid search (k={CV_KATMAN} CV; taban: 200 ağaç, depth 6, lr 0.10) ---")
        cikti["xgb_grid"] = {}
        for parametre, degerler in {"n_estimators": [100, 200, 300], "max_depth": [4, 6, 8],
                                    "learning_rate": [0.05, 0.10, 0.20]}.items():
            print(f"  {parametre:<16}{'Macro F1':>10}{'Std':>9}")
            cikti["xgb_grid"][parametre] = []
            for d in degerler:
                r = cv_degerlendir(df, _xgb(**{parametre: d}), agirlik=True)
                cikti["xgb_grid"][parametre].append({"deger": d, "f1": r["f1"], "std": r["f1_std"]})
                print(f"  {str(d):<16}{r['f1']:>10.4f}{r['f1_std']:>9.4f}")
    return cikti


# =============================================================================
# BÖLÜM 9 — DOĞRUDAN ÇALIŞTIRMA
# =============================================================================

if __name__ == "__main__":
    import time
    t0 = time.time()

    if "--grid" in sys.argv:
        veri = load_and_prepare() if os.path.exists(DATA_PATH) else generate_mock_data()
        tablolar = hiperparametre_analizi(veri)
        cikti = os.path.join(_KLASOR, "fason_hiperparametre.json")
        with open(cikti, "w", encoding="utf-8") as f:
            json.dump(tablolar, f, ensure_ascii=False, indent=2)
        print(f"\n[OK] Hiperparametre analizi tamamlandı ({time.time() - t0:.0f}s). Sonuç: {cikti}")
        sys.exit(0)

    sonuc = run_all()
    print("\n--- Risk dağılımı (stok günü eşikleri) ---")
    for s in SINIFLAR:
        print(f"  {s:<8}: {sonuc['risk_dagilim'][s]:>4}")
    print("\n--- Sınıf bazlı F1 ---")
    for m in sonuc["model_karsilastirma"]:
        if not m.get("anomali"):
            print(f"  {m['model']:<14}: " + "  ".join(f"{s}={m['sinif_f1'].get(s, float('nan')):.3f}" for s in SINIFLAR))
    print("\n--- Tedarikçiler ---")
    for t in sonuc["tedarikci_ozet"]:
        print(f"  {t['ad']:<10} skor={t['risk_skoru']:.2f}  kayıt={t['toplam']:>4}  ACİL={t['acil']:>3}  "
              f"KRİTİK={t['kritik']:>3}  ort={t['ort_stok_gun']:>5.1f} gün")

    cikti = os.path.join(_KLASOR, "fason_analiz_sonuc.json")
    with open(cikti, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[OK] Analiz tamamlandı ({time.time() - t0:.1f}s). Sonuç: {cikti}")
