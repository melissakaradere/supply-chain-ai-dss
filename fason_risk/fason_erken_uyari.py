# =============================================================================
# Fason Erken Uyarı Modeli (follow-up to the thesis)
#
# Soru: "Bu hafta 60 günün altındaki bir parti, önümüzdeki 4 hafta içinde KRİTİK (>60 gün)
#        seviyesine geçecek mi?"
#
# Ana modelden farkı: etiket GELECEKTEKİ durumdur, girdiler ise yalnızca rapor tarihinde
# bilinen bilgilerdir. Bu yüzden bugünkü stok günü girdi olarak kullanılabilir (sızıntı yok).
# Belirsizlik, partinin bu sürede satılıp stoktan düşüp düşmeyeceğidir.
#
#   - Gözlem: (parti, rapor haftası) — yalnızca stok günü <= 60 olanlar
#   - Etiket: sonraki 28 gün içindeki bir raporda aynı parti > 60 günle görünürse 1
#   - Sağdan sansür: rapor tarihi + 28 gün, son rapor tarihini aşıyorsa gözlem atılır
#   - Doğrulama: (1) parti bazlı StratifiedGroupKFold k=5 (zamanı karıştırır, iyimser),
#     (2) kayan zaman penceresi (rolling origin) — gerçek kullanıma en yakın ölçüm
#   - Tedarikçi istatistikleri her katta yalnızca eğitim kısmından hesaplanır
#   - Tabanlar: sınıf oranı ve kural "stok günü >= 32" (parti kalırsa 28 günde 60'ı geçer)
#
# Çalıştır: python fason_risk/fason_erken_uyari.py   → fason_risk/erken_uyari_sonuc.json
# =============================================================================

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fason_stok_ai as fa  # noqa: E402

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

UFUK_GUN = 28
ESIK = fa.ESIK_KRITIK          # 60 gün
RS = fa.RANDOM_STATE


def gozlem_tablosu(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Rapor_Tarihi"] = pd.to_datetime(d["Rapor_Tarihi"])
    d = (d.sort_values(["Parti_Key", "Rapor_Tarihi"])
           .groupby(["Parti_Key", "Rapor_Tarihi"], as_index=False)
           .agg(Tedarikci=("Tedarikci", "first"), Stok_Gun=("Stok_Gun", "max"), Miktar=("Miktar", "sum"),
                Satis_Adedi=("Satis_Adedi", "first"), Segment_Kodu=("Segment_Kodu", "first")))
    son_rapor = d["Rapor_Tarihi"].max()
    satirlar = []
    for _, g in d.groupby("Parti_Key"):
        g = g.reset_index(drop=True)
        ilk_miktar = g.loc[0, "Miktar"]
        for i, r in g.iterrows():
            if r["Stok_Gun"] > ESIK or r["Rapor_Tarihi"] + pd.Timedelta(days=UFUK_GUN) > son_rapor:
                continue
            gelecek = g[(g["Rapor_Tarihi"] > r["Rapor_Tarihi"]) &
                        (g["Rapor_Tarihi"] <= r["Rapor_Tarihi"] + pd.Timedelta(days=UFUK_GUN))]
            onceki = g.loc[i - 1, "Miktar"] if i > 0 else np.nan
            satirlar.append({
                "Parti_Key": r["Parti_Key"], "Rapor_Tarihi": r["Rapor_Tarihi"], "Tedarikci": r["Tedarikci"],
                "Stok_Gun": r["Stok_Gun"], "Miktar": r["Miktar"], "Log_Miktar": np.log1p(r["Miktar"]),
                "Gorulme_Sayisi": i + 1,
                "Miktar_Degisim_Ilk": (r["Miktar"] - ilk_miktar) / ilk_miktar if ilk_miktar else 0.0,
                "Miktar_Degisim_Son": (r["Miktar"] - onceki) / onceki if i > 0 and onceki else np.nan,
                "Satis_Adedi": r["Satis_Adedi"],
                "Kalan_Kapasite_Ay": r["Miktar"] / (r["Satis_Adedi"] / 12) if r["Satis_Adedi"] and r["Satis_Adedi"] > 0 else np.nan,
                "Segment_Kodu": r["Segment_Kodu"],
                "y": int((gelecek["Stok_Gun"] > ESIK).any()),
            })
    return pd.DataFrame(satirlar)


KAYIT = ["Stok_Gun", "Log_Miktar", "Gorulme_Sayisi", "Miktar_Degisim_Ilk", "Miktar_Degisim_Son",
         "Satis_Adedi", "Kalan_Kapasite_Ay", "Segment_Kodu"]
TEDI = ["Tedi_Kritik_Orani", "Tedi_Ort_Stok_Gun", "Tedi_Kayit"]


def tedi_istatistik(train: pd.DataFrame) -> pd.DataFrame:
    g = train.groupby("Tedarikci").agg(Tedi_Kritik_Orani=("y", "mean"), Tedi_Ort_Stok_Gun=("Stok_Gun", "mean"),
                                       Tedi_Kayit=("y", "size"))
    # az kayıtlı tedarikçide oranı genel ortalamaya doğru çek (Bayes yumuşatma, m=10)
    m, p = 10, train["y"].mean()
    g["Tedi_Kritik_Orani"] = (g["Tedi_Kritik_Orani"] * g["Tedi_Kayit"] + p * m) / (g["Tedi_Kayit"] + m)
    return g


def matris(df, ist):
    d = df.join(ist, on="Tedarikci")
    for k in TEDI:
        d[k] = d[k].fillna(ist[k].mean())
    return d[KAYIT + TEDI].astype(float).values


def modeller():
    m = {"Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(class_weight="balanced", max_iter=2000)),
         "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                                               class_weight="balanced", random_state=RS, n_jobs=-1))}
    if XGBClassifier is not None:
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, eval_metric="logloss", random_state=RS)
    return m


def metrikler(y, skor, esik=0.5):
    tah = (skor >= esik).astype(int)
    return {"roc_auc": round(float(roc_auc_score(y, skor)), 4), "pr_auc": round(float(average_precision_score(y, skor)), 4),
            "f1": round(float(f1_score(y, tah, zero_division=0)), 4),
            "precision": round(float(precision_score(y, tah, zero_division=0)), 4),
            "recall": round(float(recall_score(y, tah, zero_division=0)), 4)}


def kural_skor(df):
    """Taban: parti stokta kalırsa 28 günde 60'ı geçer → bugünkü stok günü >= 32 ise 1."""
    return (df["Stok_Gun"] >= ESIK - UFUK_GUN).astype(float).values


def degerlendir(obs: pd.DataFrame) -> dict:
    y = obs["y"].values
    sonuc = {"gozlem": int(len(obs)), "parti": int(obs["Parti_Key"].nunique()), "pozitif_oran": round(float(y.mean()), 4)}
    # (1) parti bazlı CV
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
    oof = {k: np.zeros(len(obs)) for k in modeller()}
    train_f1 = {k: [] for k in modeller()}
    for tr, te in cv.split(obs, y, groups=obs["Parti_Key"]):
        ist = tedi_istatistik(obs.iloc[tr])
        Xtr, Xte = matris(obs.iloc[tr], ist), matris(obs.iloc[te], ist)
        for ad, model in modeller().items():
            m = clone(model)
            if ad == "XGBoost":
                m.set_params(scale_pos_weight=(1 - y[tr].mean()) / max(y[tr].mean(), 1e-6))
            m.fit(Xtr, y[tr])
            oof[ad][te] = m.predict_proba(Xte)[:, 1]
            train_f1[ad].append(f1_score(y[tr], (m.predict_proba(Xtr)[:, 1] >= 0.5).astype(int)))
    sonuc["parti_bazli_cv"] = {ad: {**metrikler(y, s), "train_f1": round(float(np.mean(train_f1[ad])), 4)}
                               for ad, s in oof.items()}
    sonuc["parti_bazli_cv"]["Kural (stok günü >= 32)"] = metrikler(y, kural_skor(obs))
    # (2) kayan zaman penceresi (rolling origin): her rapor haftası c için, etiket ufku c'den
    #     önce kapanmış gözlemlerle eğit (rapor + 28 gün <= c), yalnızca c haftasını tahmin et.
    #     Gerçek kullanıma en yakın ve gelecekten bilgi sızdırmayan değerlendirme budur.
    H = pd.Timedelta(days=UFUK_GUN)
    tarihler = sorted(obs["Rapor_Tarihi"].unique())
    tahmin = {ad: [] for ad in list(modeller()) + ["Kural (stok günü >= 32)"]}
    gercek = []
    for c in tarihler[4:]:
        tr, te = obs[obs["Rapor_Tarihi"] + H <= c], obs[obs["Rapor_Tarihi"] == c]
        if len(te) == 0 or tr["y"].nunique() < 2:
            continue
        ist = tedi_istatistik(tr)
        Xtr, Xte = matris(tr, ist), matris(te, ist)
        gercek.append(te["y"].values)
        for ad, model in modeller().items():
            m = clone(model)
            if ad == "XGBoost":
                m.set_params(scale_pos_weight=(1 - tr["y"].mean()) / max(tr["y"].mean(), 1e-6))
            m.fit(Xtr, tr["y"].values)
            tahmin[ad].append(m.predict_proba(Xte)[:, 1])
        tahmin["Kural (stok günü >= 32)"].append(kural_skor(te))
    yz = np.concatenate(gercek)
    sonuc["kayan_pencere"] = {"test_gozlem": int(len(yz)), "test_pozitif": int(yz.sum()),
                              **{ad: {k: v for k, v in metrikler(yz, np.concatenate(p)).items() if k in ("roc_auc", "pr_auc")}
                                 for ad, p in tahmin.items()}}
    return sonuc


def main(data_path=fa.DATA_PATH):
    df = fa.load_and_prepare(data_path) if os.path.exists(data_path) else fa.generate_mock_data()
    obs = gozlem_tablosu(df)
    s = degerlendir(obs)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "erken_uyari_sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    return s


if __name__ == "__main__":
    main()
