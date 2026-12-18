"""
doviz_indir.py
==============
yfinance'tan USD/TRY, EUR/TRY ve Brent serilerini (2005'ten bugüne) çeker.

Çıktı (bu klasöre):
    usd_try_aylik.csv        tarih, kur          (aylık ortalama)
    eur_try_aylik.csv        tarih, kur
    motorin_brent_dolar.csv  tarih, brent_usd, usd_try, motorin_turetilmis

KULLANIM:
    pip install yfinance pandas
    python doviz_indir.py
"""

import os
import pandas as pd

BASLANGIC = "2005-01-01"
SEMBOLLER = {"usd_try": "USDTRY=X", "eur_try": "EURTRY=X", "brent_usd": "BZ=F"}

# MotorinAgent'taki türetilmiş fiyat formülüyle aynı sabitler
OTV_TL_LT, RAFINERI_ORN, KDV_ORN = 14.0, 0.40, 0.20


def aylik_kapanis(yf, sembol: str) -> pd.Series:
    df = yf.download(sembol, start=BASLANGIC, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"{sembol} için veri gelmedi")
    kapanis = df["Close"]
    if isinstance(kapanis, pd.DataFrame):       # yeni yfinance sürümleri çok seviyeli sütun döndürür
        kapanis = kapanis.iloc[:, 0]
    return kapanis.dropna().resample("MS").mean().dropna()


def main():
    try:
        import yfinance as yf
    except ImportError:
        print("yfinance yüklü değil: pip install yfinance")
        return
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    seriler = {}
    for ad, sembol in SEMBOLLER.items():
        try:
            seriler[ad] = aylik_kapanis(yf, sembol)
            print(f"  {sembol:<10} {len(seriler[ad])} ay  ({seriler[ad].index.min().date()} → {seriler[ad].index.max().date()})")
        except Exception as e:
            print(f"  {sembol:<10} HATA: {e}")

    for ad, dosya in [("usd_try", "usd_try_aylik.csv"), ("eur_try", "eur_try_aylik.csv")]:
        if ad in seriler:
            seriler[ad].rename("kur").rename_axis("tarih").round(4).to_csv(dosya)
            print(f"  → {dosya}")

    if "usd_try" in seriler and "brent_usd" in seriler:
        df = pd.concat([seriler["brent_usd"].rename("brent_usd"), seriler["usd_try"].rename("usd_try")], axis=1).dropna()
        ham = df["brent_usd"] * df["usd_try"] / 159.0 * (1 + RAFINERI_ORN)
        df["motorin_turetilmis"] = (ham + OTV_TL_LT) * (1 + KDV_ORN)
        df.rename_axis("tarih").round(4).to_csv("motorin_brent_dolar.csv")
        print("  → motorin_brent_dolar.csv")


if __name__ == "__main__":
    main()
