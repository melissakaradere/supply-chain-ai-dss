"""
base_agent.py — Satın Alma Eskalasyon Tahmini Ajanı: ortak iskelet
====================================================================
Motorin, PTF, USD/TRY ve EUR/TRY ajanlarının türediği BaseAgent sınıfı.

Yöntem (final rapor Bölüm 3.2.2.2 ve 4.2):
  - Günlük veri aylık ortalamaya indirgenir.
  - %80 eğitim / %20 test; eğitim setinin %20'si validation.
  - Walk-forward validation: her adımda model yalnızca o ana kadar gerçekleşen
    veriyi görür ve bir sonraki ayı tahmin eder.
  - Birincil ölçüt MAPE. |Test − Val| MAPE farkı %5 altı kabul edilebilir,
    %10 üstü yapısal kırılma bulgusu sayılır.
  - Tahmin, parametreye özgü eşikle karşılaştırılarak aksiyon önerisine çevrilir.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Callable, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class TahminSonucu:
    parametre: str
    son_deger: float
    bir_sonraki_tahmin: float
    degisim_yuzde: float
    son_6_ay_ort: float
    en_iyi_model: str
    tum_modeller: Dict[str, dict]
    karar: str
    gerekce: str
    test_gercek: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    test_tahmin: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    egitim_serisi: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    val_modeller: Dict[str, dict] = field(default_factory=dict)
    veri_kalitesi_uyari: Optional[str] = None
    birim: str = ""
    esik: float = 0.0
    tahmin_ayi: Optional[pd.Timestamp] = None

    def sozluk(self) -> dict:
        """agent_sonuclar.json için sade sözlük."""
        test = self.tum_modeller[self.en_iyi_model]["MAPE"]
        val  = self.val_modeller.get(self.en_iyi_model, {}).get("MAPE", float("nan"))
        gap  = test - val
        seri = pd.concat([self.egitim_serisi, self.test_gercek]).iloc[-48:]
        yuvarla = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)
        return {
            "parametre": self.parametre, "birim": self.birim, "esik_yuzde": self.esik,
            "son_deger": yuvarla(self.son_deger), "tahmin": yuvarla(self.bir_sonraki_tahmin),
            "tahmin_ayi": self.tahmin_ayi.strftime("%Y-%m") if self.tahmin_ayi is not None else None,
            "degisim_yuzde": yuvarla(self.degisim_yuzde), "son_6_ay_ort": yuvarla(self.son_6_ay_ort),
            "en_iyi_model": self.en_iyi_model, "test_mape": yuvarla(test), "val_mape": yuvarla(val),
            "gap": yuvarla(gap),
            "overfitting": "yok" if abs(gap) <= 5 else ("dikkat" if abs(gap) <= 10 else "yapısal kırılma"),
            "karar": self.karar, "gerekce": self.gerekce, "uyari": self.veri_kalitesi_uyari,
            "veri_baslangic": self.egitim_serisi.index.min().strftime("%Y-%m"),
            "veri_bitis": self.test_gercek.index.max().strftime("%Y-%m"),
            "ay_sayisi": int(len(self.egitim_serisi) + len(self.test_gercek)),
            "modeller": {ad: {"test_mape": yuvarla(m["MAPE"]), "mae": yuvarla(m["MAE"]), "rmse": yuvarla(m["RMSE"]),
                              "val_mape": yuvarla(self.val_modeller.get(ad, {}).get("MAPE", float("nan")))}
                         for ad, m in self.tum_modeller.items()},
            "seri": {"tarih": [t.strftime("%Y-%m") for t in seri.index], "deger": [yuvarla(v) for v in seri.values]},
            "test": {"tarih": [t.strftime("%Y-%m") for t in self.test_gercek.index],
                     "gercek": [yuvarla(v) for v in self.test_gercek.values],
                     "tahmin": [yuvarla(v) for v in self.test_tahmin.values]},
        }


class BaseAgent(ABC):
    birim = ""

    def __init__(self, parametre: str):
        self.parametre = parametre

    # ---- alt sınıfların tanımladıkları ----
    @abstractmethod
    def load_data(self) -> pd.Series: ...
    @abstractmethod
    def pick_models(self) -> Dict[str, Callable]: ...
    @abstractmethod
    def get_threshold(self) -> float: ...
    @abstractmethod
    def action_labels(self) -> Dict[str, str]: ...

    def build_rationale(self, forecast, degisim, karar) -> str:
        return f"{self.parametre}: {forecast:.2f} ({degisim:+.1f}%). Decision: {karar}."

    # ---- ortak yardımcılar ----
    @staticmethod
    def aylik_seri(df: pd.DataFrame, deger_kolonu: str, ad: str) -> pd.Series:
        """tarih + değer tablosunu aylık ortalama seriye çevirir; eksik aylar doğrusal doldurulur."""
        df = df.copy()
        df["tarih"] = pd.to_datetime(df["tarih"])
        s = df.sort_values("tarih").set_index("tarih")[deger_kolonu].astype(float).resample("MS").mean()
        s = s.interpolate(method="linear").dropna()
        s.name = ad
        return s

    @staticmethod
    def _metrics(y_true, y_pred) -> Dict[str, float]:
        y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
        return {"MAE":  float(mean_absolute_error(y_true, y_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)}

    # ---- modeller (hepsi walk-forward, bir adım ileri) ----
    def _naive(self, train, test):
        history, preds = list(train.values), []
        for actual in test.values:
            preds.append(history[-1]); history.append(actual)
        return pd.Series(preds, index=test.index)

    def _naive_drift(self, train, test, window=3):
        history, preds = list(train.values), []
        for actual in test.values:
            recent  = history[-(window + 1):]
            growths = [recent[i] / recent[i - 1] for i in range(1, len(recent))]
            preds.append(history[-1] * float(np.mean(growths))); history.append(actual)
        return pd.Series(preds, index=test.index)

    def _sarima_log(self, train, test, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)):
        history, preds = list(np.log(np.maximum(train.values, 0.01))), []
        for actual in test.values:
            try:
                fit = SARIMAX(history, order=order, seasonal_order=seasonal_order,
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
                tahmin = float(np.exp(fit.forecast(1)[0]))
            except Exception:
                tahmin = float("nan")
            preds.append(tahmin if np.isfinite(tahmin) else float(np.exp(history[-1])))
            history.append(np.log(max(actual, 0.01)) if np.isfinite(actual) else history[-1])
        return pd.Series(preds, index=test.index)

    def _holt_winters(self, train, test):
        """Çarpımsal trendli üstel düzleştirme (yüzdesel büyüyen TL serileri için)."""
        history, preds = list(train.values), []
        for actual in test.values:
            try:
                fit = ExponentialSmoothing(history, trend="mul", seasonal=None,
                                           initialization_method="estimated").fit(optimized=True)
                tahmin = float(fit.forecast(1)[0])
                preds.append(tahmin if np.isfinite(tahmin) and tahmin > 0 else history[-1])
            except Exception:
                preds.append(history[-1])
            history.append(actual)
        return pd.Series(preds, index=test.index)

    # ---- ana akış ----
    def run(self, verbose: bool = True) -> TahminSonucu:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # statsmodels yakınsama uyarıları
            return self._run(verbose)

    def _run(self, verbose: bool) -> TahminSonucu:
        s = self.load_data()
        n = len(s)
        if n < 30:
            raise ValueError(f"{self.parametre}: en az 30 aylık veri gerekli ({n} ay var)")
        test_n  = int(n * 0.20)
        train_n = n - test_n
        val_n   = max(6, int(train_n * 0.20))
        train, test = s.iloc[:train_n], s.iloc[train_n:]
        train2, val = train.iloc[:-val_n], train.iloc[-val_n:]

        if verbose:
            print(f"\n{'='*72}\n  {self.parametre.upper()} AJANI  (walk-forward, 80/20 train/test)\n{'='*72}")
            print(f"  Veri   : {s.index.min().date()} → {s.index.max().date()}  ({n} ay)")
            print(f"  Bölüm  : Train {len(train2)}  Val {len(val)}  Test {len(test)}\n")

        tum, val_sonuc = {}, {}
        for name, fn in self.pick_models().items():
            try:
                preds = fn(train, test)
                m_test = self._metrics(test, preds)
                m_val  = self._metrics(val, fn(train2, val))
                tum[name], val_sonuc[name] = {"metrics": m_test, "preds": preds}, m_val
                if verbose:
                    fark = m_test["MAPE"] - m_val["MAPE"]
                    durum = "yapısal kırılma" if abs(fark) > 10 else "dikkat" if abs(fark) > 5 else "ok"
                    print(f"  {name:<18} Val %{m_val['MAPE']:>6.2f}   Test %{m_test['MAPE']:>6.2f}   Gap {fark:>+6.2f}   {durum}")
            except Exception as e:
                if verbose:
                    print(f"  {name:<18} HATA: {str(e)[:60]}")
        if not tum:
            raise RuntimeError(f"{self.parametre}: hiçbir model çalışmadı")

        best_name = min(tum, key=lambda k: tum[k]["metrics"]["MAPE"])
        best = tum[best_name]

        # Bir sonraki ayın tahmini: en iyi model, eldeki tüm seriyle
        sonraki_ay = s.index[-1] + pd.offsets.MonthBegin(1)
        try:
            forecast = float(self.pick_models()[best_name](s, pd.Series([np.nan], index=[sonraki_ay])).iloc[0])
            if not np.isfinite(forecast):
                raise ValueError
        except Exception:
            forecast = float(s.iloc[-1])

        recent_mean = float(s.iloc[-6:].mean())
        degisim = (forecast - recent_mean) / recent_mean * 100
        esik, labels = self.get_threshold(), self.action_labels()
        karar = labels["artar"] if degisim >= esik else labels["azalir"] if degisim <= -esik else labels["sabit"]
        gerekce = self.build_rationale(forecast, degisim, karar)

        if verbose:
            print(f"\n  >> En iyi model : {best_name} (Test MAPE %{best['metrics']['MAPE']:.2f}, "
                  f"Val MAPE %{val_sonuc[best_name]['MAPE']:.2f})")
            print(f"  >> {sonraki_ay.strftime('%Y-%m')} tahmini : {forecast:.2f} {self.birim}  "
                  f"(son 6 ay ort. {recent_mean:.2f}, %{degisim:+.1f}; eşik ±%{esik:g})")
            print(f"  >> Karar        : {karar}\n  >> Gerekçe      : {gerekce}")

        return TahminSonucu(
            parametre=self.parametre, son_deger=float(s.iloc[-1]), bir_sonraki_tahmin=forecast,
            degisim_yuzde=degisim, son_6_ay_ort=recent_mean, en_iyi_model=best_name,
            tum_modeller={k: v["metrics"] for k, v in tum.items()}, val_modeller=val_sonuc,
            karar=karar, gerekce=gerekce, test_gercek=test, test_tahmin=best["preds"], egitim_serisi=train,
            birim=self.birim, esik=esik, tahmin_ayi=sonraki_ay,
        )
