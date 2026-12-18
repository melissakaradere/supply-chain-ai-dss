"""
PtfAgent — Piyasa Takas Fiyatı (TL/MWh) tahmin ajanı
=====================================================
Modeller: Naive · Naive+Drift · SARIMA-log · Holt-Winters · Prophet

Prophet, 2022'deki yapısal kırılmayı (200–400 TL/MWh bandından 2000–3000 bandına)
yakalamak için eklenmiştir; changepoint_prior_scale = 0.5 (varsayılanın 10 katı).
Prophet kurulu değilse o model atlanır.

Veri önceliği (hepsi bu klasörde aranır):
  1) ptf_gunluk.csv         EPİAŞ saatlik PTF'nin günlük ortalaması (epias_ptf_indir.py)
  2) ptf_aylik.csv          aylık ortalama
  3) EskalasyonRaporu.xlsm  "PTF" sayfası (yedek; birim farkı olabilir)
"""

import os
import logging
import pandas as pd
from typing import Dict, Callable

from base_agent import BaseAgent

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
try:
    from prophet import Prophet
    PROPHET_OK = True
except Exception:
    PROPHET_OK = False

KLASOR = os.path.dirname(os.path.abspath(__file__))


class PtfAgent(BaseAgent):
    birim = "TL/MWh"

    def __init__(self, veri_klasoru: str = KLASOR):
        super().__init__("PTF")
        self.veri_klasoru = veri_klasoru

    def load_data(self) -> pd.Series:
        yol = lambda ad: os.path.join(self.veri_klasoru, ad)
        if os.path.exists(yol("ptf_gunluk.csv")):
            return self.aylik_seri(pd.read_csv(yol("ptf_gunluk.csv")), "fiyat", "PTF")
        if os.path.exists(yol("ptf_aylik.csv")):
            df = pd.read_csv(yol("ptf_aylik.csv"))
            return self.aylik_seri(df, [c for c in df.columns if c != "tarih"][0], "PTF")
        if os.path.exists(yol("EskalasyonRaporu.xlsm")):
            df = pd.read_excel(yol("EskalasyonRaporu.xlsm"), sheet_name="PTF", header=0).iloc[:, :2].dropna()
            df.columns = ["tarih", "fiyat"]
            return self.aylik_seri(df, "fiyat", "PTF")
        raise FileNotFoundError("PTF verisi yok: önce epias_ptf_indir.py çalıştırın (ptf_gunluk.csv)")

    def _prophet(self, train, test):
        if not PROPHET_OK:
            raise RuntimeError("Prophet kurulu değil")
        gecmis, preds = pd.DataFrame({"ds": train.index, "y": train.values}), []
        for tarih, gercek in test.items():
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                        changepoint_prior_scale=0.5)
            m.fit(gecmis)
            preds.append(max(float(m.predict(pd.DataFrame({"ds": [tarih]}))["yhat"].iloc[0]), 0.01))
            gecmis = pd.concat([gecmis, pd.DataFrame({"ds": [tarih], "y": [gercek]})], ignore_index=True).dropna()
        return pd.Series(preds, index=test.index)

    def pick_models(self) -> Dict[str, Callable]:
        modeller = {"Naive": self._naive, "Naive+Drift": self._naive_drift,
                    "SARIMA-log": self._sarima_log, "Holt-Winters": self._holt_winters}
        if PROPHET_OK:
            modeller["Prophet"] = self._prophet
        return modeller

    def get_threshold(self) -> float:
        return 15.0

    def action_labels(self) -> Dict[str, str]:
        return {"artar": "ENERJI_TUKETIMI_AZALT", "azalir": "ENERJI_YOGUN_URETIM_PLANI", "sabit": "IZLE"}

    def build_rationale(self, forecast, degisim, karar):
        if karar == "ENERJI_TUKETIMI_AZALT":
            return (f"PTF is rising to {forecast:.0f} TL/MWh ({degisim:+.1f}%). Shift energy-intensive production steps "
                    f"to the night tariff and optimise the kiln / glazing schedule.")
        if karar == "ENERJI_YOGUN_URETIM_PLANI":
            return (f"PTF may fall to {forecast:.0f} TL/MWh ({degisim:+.1f}%). Bring energy-intensive production plans "
                    f"forward and use this period to build stock.")
        return f"PTF {forecast:.0f} TL/MWh ({degisim:+.1f}%). PTF is volatile by nature; keep monitoring."


if __name__ == "__main__":
    sonuc = PtfAgent().run(verbose=True)
    print("\n" + pd.DataFrame(sonuc.tum_modeller).T.sort_values("MAPE").round(2).to_string())
