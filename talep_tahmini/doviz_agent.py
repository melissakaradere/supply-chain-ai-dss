"""
DolarAgent / EuroAgent — USD/TRY ve EUR/TRY tahmin ajanları
=============================================================
Modeller: Naive · Naive+Drift · SARIMA-log · Holt-Winters (çarpımsal trend)

Veri: usd_try_aylik.csv / eur_try_aylik.csv  (doviz_indir.py, yfinance, 2005'ten bugüne)
      Sütunlar: tarih, kur
Eşik: aylık değişim ±%3
"""

import os
import pandas as pd
from typing import Dict, Callable

from base_agent import BaseAgent

KLASOR = os.path.dirname(os.path.abspath(__file__))


class DovizAgent(BaseAgent):
    birim = "TL"
    dosya = ""

    def __init__(self, parametre: str, veri_klasoru: str = KLASOR):
        super().__init__(parametre)
        self.veri_klasoru = veri_klasoru

    def load_data(self) -> pd.Series:
        yol = os.path.join(self.veri_klasoru, self.dosya)
        if not os.path.exists(yol):
            raise FileNotFoundError(f"{self.parametre} verisi yok: önce doviz_indir.py çalıştırın ({self.dosya})")
        df = pd.read_csv(yol)
        return self.aylik_seri(df, [c for c in df.columns if c != "tarih"][0], self.parametre)

    def pick_models(self) -> Dict[str, Callable]:
        return {"Naive": self._naive, "Naive+Drift": self._naive_drift,
                "SARIMA-log": self._sarima_log, "Holt-Winters": self._holt_winters}

    def get_threshold(self) -> float:
        return 3.0

    def action_labels(self) -> Dict[str, str]:
        return {"artar": "KUR_ESKALASYON_TETIKLE", "azalir": "DOVIZLI_ALIM_FIRSATI", "sabit": "IZLE"}

    def build_rationale(self, forecast, degisim, karar):
        if karar == "KUR_ESKALASYON_TETIKLE":
            return (f"{self.parametre} is rising to {forecast:.2f} ({degisim:+.1f}%). Update the escalation calculation in "
                    f"FX-indexed contracts and consider bringing imported raw-material purchases forward.")
        if karar == "DOVIZLI_ALIM_FIRSATI":
            return (f"{self.parametre} may fall back to {forecast:.2f} ({degisim:+.1f}%). An opportunity to lock in prices "
                    f"and renegotiate FX-denominated purchases.")
        return f"{self.parametre} is stable ({forecast:.2f}, {degisim:+.1f}%). Current contract terms can be kept."


class DolarAgent(DovizAgent):
    dosya = "usd_try_aylik.csv"

    def __init__(self, veri_klasoru: str = KLASOR):
        super().__init__("USD/TRY", veri_klasoru)


class EuroAgent(DovizAgent):
    dosya = "eur_try_aylik.csv"

    def __init__(self, veri_klasoru: str = KLASOR):
        super().__init__("EUR/TRY", veri_klasoru)


if __name__ == "__main__":
    for ajan in (DolarAgent(), EuroAgent()):
        sonuc = ajan.run(verbose=True)
        print("\n" + pd.DataFrame(sonuc.tum_modeller).T.sort_values("MAPE").round(3).to_string())
