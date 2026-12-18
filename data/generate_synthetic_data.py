"""
generate_synthetic_data.py — creates fully synthetic input files with the same structure as the
confidential company data used in the thesis.

    python data/generate_synthetic_data.py

Writes:
    stok_risk/seg.xlsx                 product segmentation (Sheet1)
    stok_risk/moq.xlsx                 "MOQ Listesi" + "Satış Durumu Listesi" sheets
    fason_risk/fason_stok_raporu.xlsx  weekly subcontractor (fason) stock report (Sheet1)

Every name, code and number here is randomly generated. No value comes from the real data;
only the column names and rough value ranges are kept, so the code runs end to end.
The column names stay in Turkish because the pipeline reads them exactly as the ERP export does.
"""

import os
import numpy as np
import pandas as pd

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNG = np.random.default_rng(2026)

FIRM = "Demo Tiles Co."                       # fictional manufacturer
SUPPLIERS = ["Beta Ceramics", "Gamma Tiles", "Delta Surfaces", "Epsilon Fason",
             "Zeta Ceramics", "Theta Porcelain"]  # fictional subcontractors
SERIES = ["QUILL", "PRISMO", "LUNA", "ORION", "AURA", "VEGA", "ATLAS", "SOLIS", "NIVA", "ROCCA",
          "STONEX", "WOODY", "CALMA", "DUNE", "FLINT", "MARMO", "OPAL", "SLATE", "URBAN", "VELA",
          "ZENITH", "ARENA", "BRISA", "CORAL", "DELTA", "ELMO", "FARO", "GRANO", "HALO", "ISLA"]
SERIES += [f"SERIE{i:02d}" for i in range(1, 91)]          # 120 series in total
SIZES = ["30X60", "60X60", "60X120", "45X45", "20X120", "120X120", "5X5", "2.5X2.5", "30X30", "80X80"]
COLOURS = ["WHITE MATT", "GREY R10B", "ANTHRACITE", "BEIGE R9", "TAUPE R10A", "IVORY GLOSS",
           "OAK R10B", "LINEN MATT", "BLACK POLISHED", "CREAM R9"]
CAPACITY = ["Large Porcelain", "Porcelain", "Wall", "Others", "Floor Mosaics", "Floor",
            "Porcelain Mosaics", "Large Wall", "Outdoor"]
CAP_P = [0.31, 0.27, 0.12, 0.07, 0.06, 0.06, 0.05, 0.03, 0.03]
SEGMENTS = ["very low", "low", "medium", "high"]


def _code(prefix, n_digits=6):
    return f"{prefix}{RNG.integers(10 ** (n_digits - 1), 10 ** n_digits)}"


def stok_verisi(n=6000):
    seri = RNG.choice(SERIES, size=n)
    # series-level hidden "popularity" drives segment, sales and structural features alike
    pop = {s: RNG.gamma(1.2, 1.0) for s in SERIES}
    p = np.array([pop[s] for s in seri])
    kap = RNG.choice(CAPACITY, size=n, p=CAP_P)
    size = RNG.choice(SIZES, size=n)
    colour = RNG.choice(COLOURS, size=n)
    malzeme = [f"K{RNG.integers(100000, 999999)}R{RNG.integers(1000, 9999)}DEMO{i:05d}" for i in range(n)]
    kisa = [f"{sz} {s} {c} {RNG.choice(['7.5MM', '8.5MM', '10MM', '20MM'])} nR"
            for sz, s, c in zip(size, seri, colour)]
    seri[0], kisa[0] = "QUILL", "30X60 QUILL WHITE MATT 7.5MM nR"           # fixed row used by kontrol.py
    firin = [f"F{RNG.integers(10000, 99999)}{RNG.choice(list('ABCDE'))}" for _ in range(n)]

    # sales: many near zero, a few very high; tied to popularity
    base = RNG.lognormal(mean=4.0 + 1.6 * np.log1p(p), sigma=1.6, size=n)
    zero = RNG.random(n) < np.clip(0.55 - 0.18 * p, 0.05, 0.9)
    sales = np.where(zero, RNG.choice([0, 0, 0, -RNG.integers(1, 300)], size=n), base).round(2)
    uretim = RNG.choice([500, 750, 1000, 1500, 2000, 3000, 4000, 6000], size=n,
                        p=[0.12, 0.12, 0.2, 0.18, 0.13, 0.15, 0.06, 0.04]).astype(float)
    # sales group (label input, not a model feature)
    q = pd.Series(sales).rank(pct=True).values
    grup = np.where(q > 0.985, "Çok Satan", np.where(q > 0.95, "Orta Satan", "Az Satan")).astype(object)
    grup[RNG.random(n) < 0.08] = None
    uretim[grup == None] = np.nan                                             # noqa: E711
    # structural features carry a weak, noisy signal about demand
    kiln_kum = (sales * RNG.lognormal(0.9, 0.7, n) + RNG.lognormal(5, 2, n)).round(2)
    mpq = RNG.choice(["8500", "8800", "5000", "2200", "3500", "650", "3950"], size=n).astype(object)
    rmpq = RNG.choice(["3000", "1000", "1500", "500", "2000", "750", "1300", "800"], size=n).astype(object)
    mpq[grup == None] = "OTHERS"                                              # noqa: E711
    rmpq[grup == None] = "OTHERS"                                             # noqa: E711
    yil = np.clip(np.round(2019 + 3 * np.tanh(p - 1) + RNG.normal(0, 3, n)), 2003, 2025)

    satis = pd.DataFrame({
        "Kapasite Grup Tanım(TR)": kap, "Anma Ebadı(EKS)": size, "Format grup tanım": size,
        "Seri": seri, "Malzeme": malzeme, "Malzeme kısa metni": kisa, "Kiln Sku": firin,
        "Fırın Çıkışı Kodu": firin, "Temel ölçü birimi": "M2", "Sales 12M M2(dec23-nov24 dz)": sales,
        "Satış Grubu": grup, "Kiln": RNG.choice([f"Kiln-{i}" for i in range(1, 9)], size=n),
        "MPQ": mpq, "Reduced MPQ": rmpq, "Kiln SKU Kümüle": kiln_kum, "2025 Üretim KMY": uretim,
        "Üretim yılı": yil, "Kalınlık": RNG.choice([7.5, 8.5, 10.0, 20.0], size=n),
    })
    moq = pd.DataFrame({"Serie": SERIES,
                        "Statu": RNG.choice(["No MOQ Limit", "500 m2 MOQ Limit"], size=len(SERIES))})
    seg_rows = satis.drop_duplicates("Fırın Çıkışı Kodu").sample(frac=0.6, random_state=1)
    seg_label = {s: SEGMENTS[min(3, int(pop[s] // 0.9))] for s in SERIES}
    seg = pd.DataFrame({
        "Seri": seg_rows["Seri"].values, "Fırın Çıkışı Kodu": seg_rows["Fırın Çıkışı Kodu"].values,
        "Malzeme kısa metni": seg_rows["Malzeme kısa metni"].values, "Format Grup": seg_rows["Anma Ebadı(EKS)"].values,
        "En çok satan kodu": seg_rows["Malzeme"].values,
        "Ürün Segmentasyonu": [seg_label[s] for s in seg_rows["Seri"]],
        "1.Fırın": seg_rows["Kiln"].values, "1.Fırın Üretim Miktarı": RNG.choice([500, 1000, 3000, 6000], size=len(seg_rows)),
    })
    return seg, moq, satis


def fason_verisi(satis, n_parti=560, n_hafta=14):
    scale = dict(zip(SUPPLIERS, [32, 48, 40, 22, 26, 18]))
    weights = np.array([0.33, 0.23, 0.15, 0.15, 0.07, 0.07])
    mal = satis.sample(n=380, random_state=3).reset_index(drop=True)
    rapor0 = pd.Timestamp("2026-01-05")
    rows = []
    for k in range(n_parti):
        tedi = RNG.choice(SUPPLIERS, p=weights)
        m = mal.iloc[RNG.integers(0, len(mal))]
        parti = f"P{RNG.integers(1000000, 9999999)}"
        giris = rapor0 - pd.Timedelta(days=int(RNG.gamma(1.1, scale[tedi])))
        miktar0 = float(np.round(RNG.lognormal(5.0 + 0.15 * np.log1p(max(m["Sales 12M M2(dec23-nov24 dz)"], 0)), 1.2), 2))
        for w in range(n_hafta):
            if RNG.random() < 0.25:                    # batch appears in ~25% of the weekly reports
                rapor = rapor0 + pd.Timedelta(weeks=w)
                gun = max(0, (rapor - giris).days + int(RNG.normal(0, 3)))
                rows.append({"Tedarikçi": tedi, "MALZEME+PARTİ": f"{m['Malzeme']}{parti}", "Malzeme": m["Malzeme"],
                             "Malzeme kısa metni": m["Malzeme kısa metni"], "Parti": parti,
                             "Tahditsiz klnb.": round(miktar0 * RNG.uniform(0.7, 1.0), 2),
                             "Temel ölçü birimi": "M2" if RNG.random() > 0.01 else "ADT",
                             "Giriş Tarihi": giris, "Stok Gün": gun, "Kategori": "",
                             "Rapor Tarihi ": rapor})
        if len(rows) > 1750:
            break
    df = pd.DataFrame(rows)
    df["Kategori"] = pd.cut(df["Stok Gün"], [-1, 15, 30, 60, 180, 365, 10 ** 6],
                            labels=["0-15 gün", "15-30 gün", "1-2 ay", "2-6 ay", "6-12 ay", "12ay+"]).astype(str)
    return df


def main():
    seg, moq, satis = stok_verisi()
    os.makedirs(os.path.join(KOK, "stok_risk"), exist_ok=True)
    os.makedirs(os.path.join(KOK, "fason_risk"), exist_ok=True)
    seg.to_excel(os.path.join(KOK, "stok_risk", "seg.xlsx"), index=False)
    with pd.ExcelWriter(os.path.join(KOK, "stok_risk", "moq.xlsx")) as w:
        moq.to_excel(w, sheet_name="MOQ Listesi", index=False)
        satis.to_excel(w, sheet_name="Satış Durumu Listesi", index=False)
    fason = fason_verisi(satis)
    fason.to_excel(os.path.join(KOK, "fason_risk", "fason_stok_raporu.xlsx"), sheet_name="Sheet1", index=False)
    print(f"Synthetic data written for {FIRM}: seg {len(seg)}, sales {len(satis)}, "
          f"subcontractor report {len(fason)} rows / {fason['Parti'].nunique()} batches.")


if __name__ == "__main__":
    main()
