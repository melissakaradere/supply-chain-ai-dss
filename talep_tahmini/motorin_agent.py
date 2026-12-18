"""
MotorinAgent — Motorin (TL/lt) tahmin ajanı
============================================
Modeller: Naive · Naive+Drift · SARIMA-log · Holt-Winters · Brent+USD-Ridge

Brent+USD-Ridge, motorin = f(Brent USD/varil, USD/TRY) ilişkisini Ridge regresyonla
kurar; USD/TRY için DolarAgent'ın tahmini dış değişken olarak verilebilir
(multi-agent bağlantısı).

Veri önceliği (hepsi bu klasörde aranır):
  1) motorin_gunluk.csv       Opet API günlük pompa fiyatı   (opet_motorin_indir.py)
  2) motorin_aylik.csv        aylık ortalama
  3) EskalasyonRaporu.xlsm    "Motorin" sayfası (yedek)
Dış değişken: motorin_brent_dolar.csv  (doviz_indir.py üretir; yoksa Ridge modeli atlanır)
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Callable, Optional
from sklearn.linear_model import Ridge

from base_agent import BaseAgent, TahminSonucu

KLASOR = os.path.dirname(os.path.abspath(__file__))


class MotorinAgent(BaseAgent):
    birim = "TL/lt"

    # Türetilmiş fiyat kontrolü için yaklaşık sabitler
    OTV_TL_LT, RAFINERI_ORN, KDV_ORN = 14.0, 0.40, 0.20

    def __init__(self, veri_klasoru: str = KLASOR, usd_tahmin: Optional[float] = None):
        super().__init__("Motorin")
        self.veri_klasoru = veri_klasoru
        self.usd_tahmin = usd_tahmin          # DolarAgent'ın bir sonraki ay USD/TRY tahmini
        self._exog: Optional[pd.DataFrame] = None

    def _yol(self, ad: str) -> str:
        return os.path.join(self.veri_klasoru, ad)

    def load_data(self) -> pd.Series:
        if os.path.exists(self._yol("motorin_gunluk.csv")):
            s = self.aylik_seri(pd.read_csv(self._yol("motorin_gunluk.csv")), "fiyat", "Motorin")
        elif os.path.exists(self._yol("motorin_aylik.csv")):
            s = self.aylik_seri(pd.read_csv(self._yol("motorin_aylik.csv")), "fiyat", "Motorin")
        elif os.path.exists(self._yol("EskalasyonRaporu.xlsm")):
            df = pd.read_excel(self._yol("EskalasyonRaporu.xlsm"), sheet_name="Motorin", header=0).iloc[:, :2].dropna()
            df.columns = ["tarih", "fiyat"]
            s = self.aylik_seri(df, "fiyat", "Motorin")
        else:
            raise FileNotFoundError("Motorin verisi yok: önce opet_motorin_indir.py çalıştırın (motorin_gunluk.csv)")

        self._exog = None
        if os.path.exists(self._yol("motorin_brent_dolar.csv")):
            ex = pd.read_csv(self._yol("motorin_brent_dolar.csv"))
            if {"tarih", "brent_usd", "usd_try"} <= set(ex.columns):
                ex["tarih"] = pd.to_datetime(ex["tarih"])
                ex = ex.set_index("tarih")[["brent_usd", "usd_try"]].astype(float).resample("MS").mean()
                ex = ex.reindex(s.index).interpolate().ffill().bfill()
                if not ex.isna().any().any():
                    self._exog = ex
        return s

    # ---- Brent + USD Ridge (walk-forward) ----
    def _brent_exog(self, train, test):
        if self._exog is None:
            raise RuntimeError("Brent/USD verisi yok (motorin_brent_dolar.csv)")
        son = self._exog.iloc[-1]
        preds, X_gecmis, y_gecmis = [], self._exog.loc[train.index].values, train.values.astype(float)
        for tarih, gercek in test.items():
            if tarih in self._exog.index:
                x = self._exog.loc[tarih].values
            else:   # gelecek ay: Brent son değer, USD/TRY DolarAgent tahmini (varsa)
                x = np.array([son["brent_usd"], self.usd_tahmin if self.usd_tahmin else son["usd_try"]])
            preds.append(max(float(Ridge(alpha=1.0).fit(X_gecmis, y_gecmis).predict(x.reshape(1, -1))[0]), 0.1))
            if np.isfinite(gercek):
                X_gecmis, y_gecmis = np.vstack([X_gecmis, x]), np.append(y_gecmis, gercek)
        return pd.Series(preds, index=test.index)

    def veri_kalitesi_kontrol(self, pompa: pd.Series) -> Optional[str]:
        """Pompa fiyatı ile Brent+USD'den türetilen fiyat arasındaki sapma (son 6 ay)."""
        if self._exog is None:
            return None
        son = pompa.iloc[-6:]
        ex = self._exog.loc[son.index]
        turetilmis = (ex["brent_usd"] * ex["usd_try"] / 159.0 * (1 + self.RAFINERI_ORN) + self.OTV_TL_LT) * (1 + self.KDV_ORN)
        sapma = float((abs(son - turetilmis) / turetilmis * 100).mean())
        if sapma > 25:
            return (f"Data quality warning: the pump price deviates by {sapma:.1f}% on average from the price "
                    f"derived from Brent+USD. The data source should be checked.")
        return None

    def pick_models(self) -> Dict[str, Callable]:
        modeller = {"Naive": self._naive, "Naive+Drift": self._naive_drift,
                    "SARIMA-log": self._sarima_log, "Holt-Winters": self._holt_winters}
        if self._exog is not None:
            modeller["Brent+USD-Ridge"] = self._brent_exog
        return modeller

    def get_threshold(self) -> float:
        return 5.0

    def action_labels(self) -> Dict[str, str]:
        return {"artar": "NAKLIYE_ESKALASYON_TETIKLE", "azalir": "NAKLIYE_PAZARLIK_FIRSATI", "sabit": "IZLE"}

    def build_rationale(self, forecast, degisim, karar):
        if karar == "NAKLIYE_ESKALASYON_TETIKLE":
            return (f"Diesel is rising to {forecast:.2f} TL/L ({degisim:+.1f}%). The escalation clause in the freight "
                    f"contracts will be triggered. Inform the purchasing team and request quotes from alternative carriers.")
        if karar == "NAKLIYE_PAZARLIK_FIRSATI":
            return (f"Diesel may fall to {forecast:.2f} TL/L ({degisim:+.1f}%). Negotiate a price reduction in new freight "
                    f"agreements and lock long-term contracts at this level.")
        return f"Diesel is stable ({forecast:.2f} TL/L, {degisim:+.1f}%). The current freight plan can be kept."

    def run(self, verbose: bool = True) -> TahminSonucu:
        sonuc = super().run(verbose=verbose)
        sonuc.veri_kalitesi_uyari = self.veri_kalitesi_kontrol(pd.concat([sonuc.egitim_serisi, sonuc.test_gercek]))
        if sonuc.veri_kalitesi_uyari and verbose:
            print(f"  ⚠ {sonuc.veri_kalitesi_uyari}")
        return sonuc


if __name__ == "__main__":
    sonuc = MotorinAgent().run(verbose=True)
    print("\n" + pd.DataFrame(sonuc.tum_modeller).T.sort_values("MAPE").round(3).to_string())
