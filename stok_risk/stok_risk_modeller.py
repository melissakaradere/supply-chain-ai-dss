# =============================================================================
# Stok Analizi Ajanı (v3: veri sızıntısı giderilmiş)
# Çok Katmanlı YZ ile Tedarik Zinciri | ENM458 Lisans Tezi
# Melissa Bilge Karadere
#
# Final rapor Bölüm 3.2.2.3 ve 4.3'e göre:
#   - Özellik seti yalnızca ürünün yapısal karakteristikleri (8 özellik).
#     Satış, üretim, satış/üretim oranı ve Satış Grubu modele GİRMEZ; bunlar
#     yalnızca etiket kuralında kullanılır (v1 ve v2'deki sızıntının nedeni).
#   - %80 / %20 tabakalı ayrım, k=5 tabakalı çapraz doğrulama, Makro F1.
#   - Eğitim–test doğruluk farkı %5'i aşarsa model "sorunlu" işaretlenir.
#   - En iyi model için öğrenme eğrisi çizilir.
#
# Modeller: Random Forest · Gradient Boosting · Karar Ağacı ·
#           Lojistik Regresyon · SVM
# Çalıştır: python stok_risk_modeller.py
# =============================================================================

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, learning_curve)
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)

# =============================================================================
# AYARLAR
# =============================================================================

KLASOR        = os.path.dirname(os.path.abspath(__file__))
DOSYALAR      = {"segmentasyon": os.path.join(KLASOR, "seg.xlsx"),
                 "moq_satis":    os.path.join(KLASOR, "moq.xlsx")}
CIKTI_KLASORU = os.path.join(KLASOR, "ciktilar")
TEST_ORANI    = 0.20
CV_KATMAN     = 5
RANDOM_STATE  = 42
GAP_ESIGI     = 5.0        # eğitim–test doğruluk farkı (yüzde puan)

SINIFLAR = ["Yüksek Risk", "Orta Risk", "Stok Fazlası", "Düşük Risk"]

# v3 özellik seti — yalnızca yapısal ürün özellikleri
FEATURE_KOLONLARI = ["mpq_num", "reduced_mpq", "kiln_sku_kumule", "uretim_yili",
                     "MOQ_m2", "has_moq", "Segment_enc", "Kapasite_enc"]
FEATURE_ADLARI = {"mpq_num": "MPQ", "reduced_mpq": "Reduced MPQ", "kiln_sku_kumule": "Kiln SKU Kümüle",
                  "uretim_yili": "Üretim Yılı", "MOQ_m2": "MOQ (m²)", "has_moq": "MOQ kısıtı var",
                  "Segment_enc": "Segment", "Kapasite_enc": "Kapasite Grubu"}

AKSIYON = {"Yüksek Risk":  "ACİL - Üretimi artır / stoğu güvence altına al",
           "Orta Risk":    "İZLE - Haftalık kontrol et",
           "Stok Fazlası": "ATIL STOK - Promosyon / depo değişimi",
           "Düşük Risk":   "NORMAL - Rutin takip"}


# =============================================================================
# VERİ
# =============================================================================

def veri_yukle(dosyalar=DOSYALAR) -> pd.DataFrame:
    """Üç kaynağı (satış durumu, segmentasyon, MOQ) Seri üzerinden sol birleştirir."""
    print("[1/6] Veri okunuyor...")
    seg   = pd.read_excel(dosyalar["segmentasyon"])
    moq   = pd.read_excel(dosyalar["moq_satis"], sheet_name="MOQ Listesi")
    satis = pd.read_excel(dosyalar["moq_satis"], sheet_name="Satış Durumu Listesi")
    print(f"      Segmentasyon : {len(seg):,} satır | MOQ : {len(moq):,} satır | Satış Durumu : {len(satis):,} satır")

    # Segmentasyonda aynı seriye ait birden fazla kayıt var: seri bazında en sık değer alınır
    seg_agg = seg.groupby("Seri")["Ürün Segmentasyonu"].agg(lambda x: x.mode()[0]).reset_index()
    df = satis.merge(seg_agg, on="Seri", how="left")

    moq.columns = ["Seri", "MOQ_Statu"]
    df = df.merge(moq, on="Seri", how="left")
    df["MOQ_Statu"] = df["MOQ_Statu"].fillna("No MOQ Limit")
    df["MOQ_m2"]    = df["MOQ_Statu"].apply(lambda x: int(x.split()[0]) if x != "No MOQ Limit" else 0)
    print(f"      Birleştirilmiş toplam: {len(df):,} satır\n")
    return df


def ozellik_olustur(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Özellikler oluşturuluyor...")
    say = lambda kol: pd.to_numeric(df[kol], errors="coerce").fillna(0)
    # Etiket kuralında kullanılan, modele girmeyen değişkenler
    df["sales"]  = say("Sales 12M M2(dec23-nov24 dz)")
    df["uretim"] = say("2025 Üretim KMY")
    df["satis_uretim_oran"] = np.where(df["uretim"] > 0, df["sales"] / df["uretim"], 0)
    # Model özellikleri
    df["mpq_num"]         = say("MPQ")
    df["reduced_mpq"]     = say("Reduced MPQ")
    df["kiln_sku_kumule"] = say("Kiln SKU Kümüle")
    df["uretim_yili"]     = say("Üretim yılı")
    df["has_moq"]         = (df["MOQ_m2"] > 0).astype(int)
    df["Segment_enc"]  = LabelEncoder().fit_transform(df["Ürün Segmentasyonu"].fillna("Bilinmiyor"))
    df["Kapasite_enc"] = LabelEncoder().fit_transform(df["Kapasite Grup Tanım(TR)"].fillna("Bilinmiyor"))
    print(f"      Model özellikleri ({len(FEATURE_KOLONLARI)}): {', '.join(FEATURE_ADLARI.values())}\n")
    return df


def risk_ata(row) -> str:
    """Kural tabanlı hedef değişken:
      Yüksek Risk  : Çok Satan + satış/üretim > 8
      Orta Risk    : Çok Satan + oran > 4   veya   Orta Satan + oran > 6
      Stok Fazlası : Az Satan + satış = 0
      Düşük Risk   : diğerleri"""
    grup, oran = row["Satış Grubu"], row["satis_uretim_oran"]
    if grup == "Çok Satan" and oran > 8:    return "Yüksek Risk"
    if grup == "Çok Satan" and oran > 4:    return "Orta Risk"
    if grup == "Orta Satan" and oran > 6:   return "Orta Risk"
    if grup == "Az Satan" and row["sales"] <= 0: return "Stok Fazlası"
    return "Düşük Risk"


# =============================================================================
# MODELLER (final rapor Bölüm 3.2.2.3)
# =============================================================================

def modelleri_tanimla() -> dict:
    return {
        "Random Forest": {"key": "rf", "model": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)},
        "Gradient Boosting": {"key": "gb", "model": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, subsample=0.8, max_depth=4,
            min_samples_leaf=5, random_state=RANDOM_STATE)},
        "Karar Ağacı": {"key": "dt", "model": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE)},
        "SVM": {"key": "svm", "model": make_pipeline(StandardScaler(), SVC(
            kernel="rbf", gamma="scale", class_weight="balanced", random_state=RANDOM_STATE))},
        "Lojistik Regresyon": {"key": "lr", "model": make_pipeline(StandardScaler(), LogisticRegression(
            C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE))},
    }


def modelleri_egit_ve_karsilastir(X, y, X_train, X_test, y_train, y_test) -> dict:
    print("[4/6] Modeller eğitiliyor...\n")
    cv = StratifiedKFold(n_splits=CV_KATMAN, shuffle=True, random_state=RANDOM_STATE)
    print(f"  {'Model':<20} {'Train':>7} {'Test':>7} {'Gap':>7} {'MacroF1':>8} {'Prec':>7} {'Recall':>7}  {CV_KATMAN}-kat CV (F1)")
    sonuclar = {}
    for isim, bilgi in modelleri_tanimla().items():
        model = bilgi["model"]
        model.fit(X_train, y_train)
        y_tahmin  = model.predict(X_test)
        train_acc = accuracy_score(y_train, model.predict(X_train)) * 100
        test_acc  = accuracy_score(y_test, y_tahmin) * 100
        cv_f1     = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
        r = {
            "key": bilgi["key"], "model": model, "y_tahmin": y_tahmin,
            "train_acc": train_acc, "test_acc": test_acc, "gap": train_acc - test_acc,
            "f1":   f1_score(y_test, y_tahmin, average="macro", zero_division=0),
            "prec": precision_score(y_test, y_tahmin, average="macro", zero_division=0),
            "rec":  recall_score(y_test, y_tahmin, average="macro", zero_division=0),
            "sinif_recall": dict(zip(SINIFLAR, recall_score(y_test, y_tahmin, average=None,
                                                             labels=SINIFLAR, zero_division=0))),
            "cm": confusion_matrix(y_test, y_tahmin, labels=SINIFLAR),
            "cv_mean": cv_f1.mean(), "cv_std": cv_f1.std(),
        }
        r["sorunlu"] = abs(r["gap"]) > GAP_ESIGI
        sonuclar[isim] = r
        print(f"  {isim:<20} {train_acc:>6.2f}% {test_acc:>6.2f}% {r['gap']:>+6.2f}% {r['f1']:>8.4f} "
              f"{r['prec']:>7.4f} {r['rec']:>7.4f}  {r['cv_mean']:.4f} ± {r['cv_std']:.4f}"
              f"{'   ⚠ gap > %5' if r['sorunlu'] else ''}")
    print()
    return sonuclar


# =============================================================================
# ÇIKTILAR
# =============================================================================

RENK = {"Random Forest": "#00d4ff", "Gradient Boosting": "#00ff88", "Karar Ağacı": "#ffd60a",
        "SVM": "#a855f7", "Lojistik Regresyon": "#ff6b8a"}
BG, SURF, BORD, METIN = "#080c14", "#0e1420", "#1e2a40", "#c8d8e8"


def _ax(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_color(BORD)
    ax.tick_params(colors=METIN, labelsize=9)
    ax.title.set_color(METIN); ax.xaxis.label.set_color(METIN); ax.yaxis.label.set_color(METIN)
    ax.grid(alpha=0.12, color="#ffffff", linewidth=0.5)


def grafik_ciz(sonuclar: dict, n_kayit: int):
    isimler = list(sonuclar)
    renkler = [RENK[i] for i in isimler]
    x = np.arange(len(isimler))
    fig, axs = plt.subplots(1, 3, figsize=(20, 6), facecolor=BG)

    ax = axs[0]; _ax(ax)
    ax.bar(x - 0.2, [sonuclar[i]["train_acc"] for i in isimler], 0.4, color=renkler, alpha=0.45, label="Eğitim")
    ax.bar(x + 0.2, [sonuclar[i]["test_acc"] for i in isimler], 0.4, color=renkler, label="Test")
    for k, i in enumerate(isimler):
        ax.text(k + 0.2, sonuclar[i]["test_acc"] + 1, f"{sonuclar[i]['test_acc']:.1f}", ha="center", color=METIN, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(isimler, fontsize=8, rotation=12); ax.set_ylim(0, 100)
    ax.set_title("Eğitim / Test Doğruluğu (%)", fontweight="bold")
    ax.legend(facecolor=SURF, edgecolor=BORD, labelcolor=METIN, fontsize=9)

    ax = axs[1]; _ax(ax)
    ax.bar(x, [sonuclar[i]["f1"] for i in isimler], color=renkler)
    for k, i in enumerate(isimler):
        ax.text(k, sonuclar[i]["f1"] + 0.01, f"{sonuclar[i]['f1']:.4f}", ha="center", color=METIN, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(isimler, fontsize=8, rotation=12); ax.set_ylim(0, 0.7)
    ax.set_title("Makro F1 (Test)", fontweight="bold")

    ax = axs[2]; _ax(ax)
    ax.barh(isimler[::-1], [sonuclar[i]["cv_mean"] for i in isimler[::-1]],
            xerr=[sonuclar[i]["cv_std"] for i in isimler[::-1]], color=renkler[::-1],
            error_kw={"ecolor": "#ffffff", "alpha": 0.5, "capsize": 3})
    ax.set_xlim(0, 0.7); ax.set_title(f"{CV_KATMAN}-Katlı CV Makro F1", fontweight="bold")

    fig.suptitle("Stok Analizi Ajanı (v3): Model Karşılaştırması", color=METIN, fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01, f"{n_kayit:,} kayıt | %80/%20 tabakalı ayrım | class_weight=balanced | {CV_KATMAN}-katlı CV | "
             f"özellikler: {', '.join(FEATURE_ADLARI.values())}", ha="center", color="#5a7090", fontsize=8)
    yol = os.path.join(CIKTI_KLASORU, "model_karsilastirma_dashboard.png")
    plt.savefig(yol, dpi=140, bbox_inches="tight", facecolor=BG); plt.close()
    print(f"      Grafik          : {yol}")


def ogrenme_egrisi_ciz(isim: str, model, X, y):
    cv = StratifiedKFold(n_splits=CV_KATMAN, shuffle=True, random_state=RANDOM_STATE)
    boyut, egitim, dogrulama = learning_curve(model, X, y, cv=cv, scoring="f1_macro",
                                              train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=BG); _ax(ax)
    for skor, etiket, renk in [(egitim, "Eğitim", "#00d4ff"), (dogrulama, "Doğrulama (CV)", "#00ff88")]:
        ort, ss = skor.mean(axis=1), skor.std(axis=1)
        ax.plot(boyut, ort, "o-", color=renk, label=etiket)
        ax.fill_between(boyut, ort - ss, ort + ss, color=renk, alpha=0.15)
    ax.set_xlabel("Eğitim örnek sayısı"); ax.set_ylabel("Makro F1")
    ax.set_title(f"Öğrenme Eğrisi — {isim}", fontweight="bold")
    ax.legend(facecolor=SURF, edgecolor=BORD, labelcolor=METIN)
    yol = os.path.join(CIKTI_KLASORU, "ogrenme_egrisi.png")
    plt.savefig(yol, dpi=140, bbox_inches="tight", facecolor=BG); plt.close()
    print(f"      Öğrenme eğrisi  : {yol}")
    return {"boyut": [int(b) for b in boyut], "egitim": [round(float(v), 4) for v in egitim.mean(axis=1)],
            "dogrulama": [round(float(v), 4) for v in dogrulama.mean(axis=1)]}


def ciktilari_kaydet(df, sonuclar, en_iyi, test_idx, egri):
    rapor = pd.DataFrame([{
        "Model": i, "Train Doğr. (%)": round(r["train_acc"], 2), "Test Doğr. (%)": round(r["test_acc"], 2),
        "Gap (%)": round(r["gap"], 2), "Macro F1": round(r["f1"], 4), "Precision": round(r["prec"], 4),
        "Recall": round(r["rec"], 4), f"{CV_KATMAN}-Katlı CV (F1)": round(r["cv_mean"], 4),
        "CV Std": round(r["cv_std"], 4), "Gap > %5": "EVET" if r["sorunlu"] else "hayır",
    } for i, r in sonuclar.items()]).sort_values("Macro F1", ascending=False)
    yol = os.path.join(CIKTI_KLASORU, "model_karsilastirma_rapor.xlsx")
    rapor.to_excel(yol, index=False); print(f"      Excel raporu    : {yol}")

    test_df = df.loc[test_idx].copy()
    test_df["Risk_Tahmin"] = sonuclar[en_iyi]["y_tahmin"]
    test_df["Aksiyon"] = test_df["Risk_Tahmin"].map(AKSIYON)
    kolonlar = ["Seri", "Malzeme kısa metni", "Satış Grubu", "Ürün Segmentasyonu", "sales", "uretim",
                "satis_uretim_oran", "Risk_Kategorisi", "Risk_Tahmin", "Aksiyon"]
    yol = os.path.join(CIKTI_KLASORU, "tahmin_sonuclari.xlsx")
    test_df[[k for k in kolonlar if k in test_df.columns]].to_excel(yol, index=False)
    print(f"      Tahmin sonuçları: {yol}")

    # Arayüz (stok_command_center.html) için özet
    yuksek = df[df["Risk_Kategorisi"] == "Yüksek Risk"].sort_values("sales", ascending=False)
    ozet = {
        "meta": {"toplam_kayit": int(len(df)), "analiz_tarihi": pd.Timestamp.now().strftime("%d.%m.%Y %H:%M"),
                 "surum": "v3", "test_orani": TEST_ORANI, "cv_katman": CV_KATMAN,
                 "ozellikler": list(FEATURE_ADLARI.values()), "en_iyi_model": en_iyi},
        "risk_dagilim": {s: int((df["Risk_Kategorisi"] == s).sum()) for s in SINIFLAR},
        "modeller": [{"isim": i, "key": r["key"], "train_acc": round(r["train_acc"], 2),
                      "test_acc": round(r["test_acc"], 2), "gap": round(r["gap"], 2), "f1": round(r["f1"], 4),
                      "prec": round(r["prec"], 4), "rec": round(r["rec"], 4), "cv": round(r["cv_mean"], 4),
                      "cv_std": round(r["cv_std"], 4), "sorunlu": bool(r["sorunlu"]),
                      "sinif_recall": {s: round(float(v), 4) for s, v in r["sinif_recall"].items()}}
                     for i, r in sonuclar.items()],
        "kritik_urunler": [{"seri": str(r["Seri"]), "urun": str(r["Malzeme kısa metni"]),
                            "satis": round(float(r["sales"])), "uretim": round(float(r["uretim"])),
                            "oran": round(float(r["satis_uretim_oran"]), 2)} for _, r in yuksek.head(10).iterrows()],
        "ogrenme_egrisi": egri,
    }
    yol = os.path.join(CIKTI_KLASORU, "stok_analiz_sonuc.json")
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print(f"      Arayüz özeti    : {yol}\n")
    return ozet


# =============================================================================
# ANA AKIŞ
# =============================================================================

def main() -> dict:
    print("=" * 78)
    print("  Stok Analizi Ajanı (v3)  |  ENM458 Lisans Tezi")
    print("=" * 78 + "\n")
    os.makedirs(CIKTI_KLASORU, exist_ok=True)

    df = ozellik_olustur(veri_yukle())

    print("[3/6] Hedef değişken (kural tabanlı risk etiketi) oluşturuluyor...")
    df["Risk_Kategorisi"] = df.apply(risk_ata, axis=1)
    for s in SINIFLAR:
        n = int((df["Risk_Kategorisi"] == s).sum())
        print(f"      {s:<14}: {n:>6,}  (%{n / len(df) * 100:.1f})")
    print()

    X, y = df[FEATURE_KOLONLARI].fillna(0), df["Risk_Kategorisi"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_ORANI, random_state=RANDOM_STATE, stratify=y)

    sonuclar = modelleri_egit_ve_karsilastir(X, y, X_train, X_test, y_train, y_test)
    en_iyi = max(sonuclar, key=lambda k: sonuclar[k]["f1"])
    print(f"  >>> En iyi model (Makro F1): {en_iyi} — F1 = {sonuclar[en_iyi]['f1']:.4f}")
    print("      Sınıf bazlı recall: " + " | ".join(f"{s} %{v * 100:.0f}" for s, v in sonuclar[en_iyi]["sinif_recall"].items()) + "\n")

    print("[5/6] Grafikler...")
    grafik_ciz(sonuclar, len(df))
    egri = ogrenme_egrisi_ciz(en_iyi, modelleri_tanimla()[en_iyi]["model"], X, y)

    print("[6/6] Raporlar...")
    ozet = ciktilari_kaydet(df, sonuclar, en_iyi, X_test.index, egri)
    print("=" * 78 + f"\n  Tüm çıktılar: {CIKTI_KLASORU}\n" + "=" * 78)
    return ozet


if __name__ == "__main__":
    main()
