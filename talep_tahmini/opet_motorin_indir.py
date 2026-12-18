"""
opet_motorin_indir.py
=====================
Opet API'sinden son 5 yillik GUNLUK motorin fiyatlarini ceker.
Hem gunluk hem aylik ortalama CSV uretir.

KULLANIM:
    python opet_motorin_indir.py

Cikti:
    motorin_gunluk.csv   -> tarih, fiyat (gunluk)
    motorin_aylik.csv    -> tarih, fiyat (aylik ortalama)

District kodu 011002 = Bozuyuk (EskalasyonRaporu'ndaki gibi)
"""

import requests
import pandas as pd
from datetime import datetime, timedelta
import time

DISTRICT_CODE = "011002"
GUN_SAYISI    = 365 * 5 + 2   # 5 yil + tampon
BEKLEME       = 0.3            # istek arasi bekleme (saniye)

HEADERS = {
    "accept":     "*/*",
    "origin":     "https://www.opet.com.tr",
    "referer":    "https://www.opet.com.tr/",
    "channel":    "Web",
    "user-agent": "Mozilla/5.0",
}


def tek_gun_cek(tarih_str: str) -> float | None:
    """Bir gunun Motorin UltraForce fiyatini cek."""
    url = (
        "https://api.opet.com.tr/api/fuelprices/prices/archive"
        f"?DistrictCode={DISTRICT_CODE}"
        f"&StartDate={tarih_str}T00:00:00.000Z"
        f"&EndDate={tarih_str}T23:59:59.999Z"
        f"&IncludeAllProducts=true"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        for gun in (data if isinstance(data, list) else []):
            for item in gun.get("prices", []):
                urun = (item.get("productName") or "").lower()
                if "motorin ultraforce" in urun or "ultraforce" in urun:
                    amt = item.get("amount")
                    if amt is not None:
                        val = float(str(amt).replace(",", "."))
                        return val if val > 0 else None
    except Exception:
        pass
    return None


def main():
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # CSV'ler bu klasore yazilir
    print("=" * 55)
    print("  OPET MOTORİN GÜNLük VERİ İNDİRME")
    print("=" * 55)
    print(f"  Kaynak : Opet API / {DISTRICT_CODE}")
    print(f"  Periyot: Son {GUN_SAYISI} gun")

    bugun = datetime.now().date()
    bas   = bugun - timedelta(days=GUN_SAYISI)

    tarihler = pd.date_range(bas, bugun, freq="D")
    print(f"  Aralik : {bas} -> {bugun}")
    print(f"  Toplam : {len(tarihler)} gun\n")

    sonuclar = []
    bos_gun  = 0
    ara_kayit = 0

    for i, tarih in enumerate(tarihler):
        tarih_str = tarih.strftime("%Y-%m-%d")
        fiyat = tek_gun_cek(tarih_str)

        if fiyat:
            sonuclar.append({"tarih": tarih_str, "fiyat": fiyat})
            bos_gun = 0
            print(f"  [{i+1:4d}/{len(tarihler)}] {tarih_str}: {fiyat:.2f} TL/lt")
        else:
            # Hafta sonu veya fiyat yok — onceki gunu kopyala
            if sonuclar:
                sonuclar.append({"tarih": tarih_str,
                                  "fiyat": sonuclar[-1]["fiyat"]})
            bos_gun += 1
            if bos_gun <= 3:  # hafta sonu sessiz gec
                pass
            else:
                print(f"  [{i+1:4d}/{len(tarihler)}] {tarih_str}: - (veri yok)")

        time.sleep(BEKLEME)

        # Her 100 gunde ara kayit
        if (i + 1) % 100 == 0:
            ara = pd.DataFrame(sonuclar)
            ara.to_csv("motorin_gunluk_ara.csv", index=False)
            ara_kayit = len(sonuclar)
            print(f"\n  --> Ara kayit: {ara_kayit} gun kaydedildi\n")

    # Gunluk CSV
    df = pd.DataFrame(sonuclar)
    df["tarih"] = pd.to_datetime(df["tarih"])
    df = df.sort_values("tarih").drop_duplicates("tarih")
    df.to_csv("motorin_gunluk.csv", index=False)

    # Aylik ortalama CSV
    df_aylik = (df.set_index("tarih")["fiyat"]
                  .resample("MS").mean()
                  .reset_index()
                  .rename(columns={"tarih": "tarih", "fiyat": "fiyat"}))
    df_aylik.to_csv("motorin_aylik.csv", index=False)

    print(f"\n  TAMAMLANDI!")
    print(f"  motorin_gunluk.csv : {len(df)} gun")
    print(f"  motorin_aylik.csv  : {len(df_aylik)} ay")
    print(f"\n  Son 5 gunluk:")
    print(df.tail().to_string(index=False))
    print(f"\n  Son 5 aylik:")
    print(df_aylik.tail().to_string(index=False))


if __name__ == "__main__":
    main()
