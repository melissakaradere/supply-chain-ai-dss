"""
epias_ptf_indir.py
==================
EPIAS'tan saatlik PTF verisi ceker.
Cikti:
    ptf_gunluk.csv  -> tarih, fiyat (gunluk ortalama)
    ptf_aylik.csv   -> tarih, fiyat (aylik ortalama)

KULLANIM:
    1) pip install eptr2 pandas
    2) Proje kokundeki .env dosyasina EPIAS_USERNAME / EPIAS_PASSWORD yaz
    3) python epias_ptf_indir.py
"""

import time
import pandas as pd
from datetime import datetime, timedelta

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ortak_env import env_yukle
env_yukle()   # kullanici adi / sifre proje kokundeki .env dosyasindan okunur
USERNAME = os.environ.get("EPIAS_USERNAME", "")
PASSWORD = os.environ.get("EPIAS_PASSWORD", "")

START_DATE     = "2011-12-01"
END_DATE       = datetime.today().strftime("%Y-%m-%d")
BEKLEME_SANIYE = 1.0
MAX_RETRY      = 3


def gun_ortalaması_al(eptr, tarih_str: str) -> float | None:
    """Bir gunun saatlik PTF ortalamasini al."""
    for deneme in range(MAX_RETRY):
        try:
            res = eptr.call("mcp", start_date=tarih_str, end_date=tarih_str)

            if hasattr(res, "to_dict"):
                kayitlar = res.to_dict(orient="records")
            elif isinstance(res, list):
                kayitlar = res
            else:
                return None

            if not kayitlar:
                return None

            # Fiyat kolonunu bul
            fiyat_col = None
            for col in ["price", "ptf", "mcp", "amount", "Price", "PTF"]:
                if col in kayitlar[0]:
                    fiyat_col = col
                    break
            if fiyat_col is None:
                fiyat_col = list(kayitlar[0].keys())[-1]

            fiyatlar = [float(k[fiyat_col]) for k in kayitlar
                        if k.get(fiyat_col) is not None and float(k[fiyat_col]) > 0]

            return round(sum(fiyatlar) / len(fiyatlar), 2) if fiyatlar else None

        except Exception as e:
            if deneme < MAX_RETRY - 1:
                time.sleep(BEKLEME_SANIYE * 2)
            else:
                return None


def main():
    try:
        from eptr2 import EPTR2
    except ImportError:
        print("eptr2 yuklu degil: pip install eptr2")
        return

    if not USERNAME or not PASSWORD:
        print(".env dosyasina EPIAS_USERNAME ve EPIAS_PASSWORD yazin!")
        return

    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # CSV'ler bu klasore yazilir
    print("="*55)
    print("  EPIAS PTF GUNLUK VERİ İNDİRME")
    print("="*55)

    print("\n  EPIAS'a baglaniliyor...")
    try:
        eptr = EPTR2(username=USERNAME, password=PASSWORD)
        print("  Baglanti basarili.\n")
    except Exception as e:
        print(f"  Hata: {e}")
        return

    # Gun listesi
    gunler = pd.date_range(START_DATE, END_DATE, freq="D")
    print(f"  Aralik: {START_DATE} -> {END_DATE}")
    print(f"  Toplam: {len(gunler)} gun\n")

    sonuclar = []

    for i, gun in enumerate(gunler):
        tarih_str = gun.strftime("%Y-%m-%d")
        ort = gun_ortalaması_al(eptr, tarih_str)

        if ort is not None:
            sonuclar.append({"tarih": tarih_str, "fiyat": ort})
            print(f"  [{i+1:4d}/{len(gunler)}] {tarih_str}: {ort:.2f} TL/MWh")
        else:
            # Veri yoksa onceki gunu kopyala (hafta sonu, tatil)
            if sonuclar:
                sonuclar.append({"tarih": tarih_str,
                                  "fiyat": sonuclar[-1]["fiyat"]})
                print(f"  [{i+1:4d}/{len(gunler)}] {tarih_str}: - (onceki gun)")
            else:
                print(f"  [{i+1:4d}/{len(gunler)}] {tarih_str}: - (veri yok)")

        time.sleep(BEKLEME_SANIYE)

        # Her 100 gunde ara kayit
        if (i + 1) % 100 == 0:
            ara = pd.DataFrame(sonuclar)
            ara.to_csv("ptf_gunluk_ara.csv", index=False)
            print(f"\n  --> Ara kayit: {len(sonuclar)} gun\n")

    # Gunluk CSV
    df = pd.DataFrame(sonuclar)
    df["tarih"] = pd.to_datetime(df["tarih"])
    df = df.sort_values("tarih").drop_duplicates("tarih")
    df.to_csv("ptf_gunluk.csv", index=False)

    # Aylik ortalama CSV
    df_aylik = (df.set_index("tarih")["fiyat"]
                  .resample("MS").mean()
                  .reset_index()
                  .rename(columns={"fiyat": "PTF_TL_MWh"}))
    df_aylik.to_csv("ptf_aylik.csv", index=False)

    print(f"\n  TAMAMLANDI!")
    print(f"  ptf_gunluk.csv : {len(df)} gun")
    print(f"  ptf_aylik.csv  : {len(df_aylik)} ay")
    print(f"\n  Son 5 gun:")
    print(df.tail().to_string(index=False))
    print(f"\n  Son 5 ay:")
    print(df_aylik.tail().to_string(index=False))


if __name__ == "__main__":
    main()
