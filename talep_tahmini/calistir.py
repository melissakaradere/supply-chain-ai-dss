"""
calistir.py — Satın Alma Eskalasyon Tahmini Ajanı: dört ajanı çalıştırır
=========================================================================
Sıra: USD/TRY → EUR/TRY → Motorin (USD/TRY tahmini dış değişken olarak aktarılır) → PTF
Çıktı: agent_sonuclar.json  (talep_tahmini_agent.html bu dosyayı gösterir)

KULLANIM:
    python opet_motorin_indir.py     # motorin_gunluk.csv
    python epias_ptf_indir.py        # ptf_gunluk.csv
    python doviz_indir.py            # usd_try_aylik.csv, eur_try_aylik.csv, motorin_brent_dolar.csv
    python calistir.py
"""

import os
import sys
import json
import pandas as pd

KLASOR = os.path.dirname(os.path.abspath(__file__))
if KLASOR not in sys.path:
    sys.path.insert(0, KLASOR)

from doviz_agent import DolarAgent, EuroAgent
from motorin_agent import MotorinAgent
from ptf_agent import PtfAgent

CIKTI = os.path.join(KLASOR, "agent_sonuclar.json")


def calistir(veri_klasoru: str = KLASOR, cikti: str = CIKTI, verbose: bool = True) -> dict:
    ajanlar, hatalar, usd_tahmin = {}, {}, None

    def dene(anahtar, ajan):
        try:
            sonuc = ajan.run(verbose=verbose)
            ajanlar[anahtar] = sonuc.sozluk()
            return sonuc
        except Exception as e:
            hatalar[anahtar] = str(e)
            if verbose:
                print(f"\n  [{anahtar}] çalıştırılamadı: {e}")
            return None

    usd = dene("usd", DolarAgent(veri_klasoru))
    if usd is not None:
        usd_tahmin = usd.bir_sonraki_tahmin
    dene("eur", EuroAgent(veri_klasoru))
    dene("motorin", MotorinAgent(veri_klasoru, usd_tahmin=usd_tahmin))
    dene("ptf", PtfAgent(veri_klasoru))

    sonuc = {"meta": {"analiz_tarihi": pd.Timestamp.now().strftime("%d.%m.%Y %H:%M"),
                      "yontem": "walk-forward validation, %80/%20 train/test, eğitimin %20'si validation",
                      "calisan_ajan": len(ajanlar), "hatalar": hatalar},
             "ajanlar": ajanlar}
    if ajanlar:      # hiçbir ajan çalışmadıysa önceki sonuç dosyası korunur
        with open(cikti, "w", encoding="utf-8") as f:
            json.dump(sonuc, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"\n{'='*72}\n  ÖZET\n{'='*72}")
        print(f"  {'Parametre':<10} {'En iyi model':<16} {'Test MAPE':>10} {'Val MAPE':>10} {'Gap':>7}  Karar")
        for a in ajanlar.values():
            print(f"  {a['parametre']:<10} {a['en_iyi_model']:<16} %{a['test_mape']:>8.2f} %{a['val_mape']:>8.2f} "
                  f"{a['gap']:>+7.2f}  {a['karar']}")
        for k, h in hatalar.items():
            print(f"  {k:<10} — {h}")
        print(f"\n  Çıktı: {cikti}" if ajanlar else "\n  Hiçbir ajan çalışmadı; çıktı yazılmadı.")
    return sonuc


if __name__ == "__main__":
    calistir()
