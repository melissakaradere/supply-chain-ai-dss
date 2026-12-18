"""
kontrol.py — Projenin uçtan uca çalıştığını doğrular
======================================================
    python kontrol.py

Sırayla: stok analizi → fason analizi (data/generate_synthetic_data.py ile üretilen sentetik veri) →
eskalasyon ajanları (geçici klasörde sentetik seriyle; gerçek CSV'lere dokunmaz) →
sunucu uç noktaları (Flask test istemcisi; internet ve API anahtarı gerekmez).
"""

import os
import sys
import json
import tempfile
import numpy as np
import pandas as pd

KOK = os.path.dirname(os.path.abspath(__file__))
for alt in ("", "stok_risk", "fason_risk", "talep_tahmini"):
    sys.path.insert(0, os.path.join(KOK, alt))
sonuclar = []


def adim(ad):
    def sarici(fn):
        print(f"\n{'#'*78}\n# {ad}\n{'#'*78}")
        try:
            fn(); sonuclar.append((ad, True, ""))
        except Exception as e:
            import traceback; traceback.print_exc()
            sonuclar.append((ad, False, str(e)))
    return sarici


@adim("1. Stok Analizi Ajanı")
def _():
    import stok_risk_modeller as m
    ozet = m.main()
    assert len(ozet["modeller"]) == 5 and ozet["meta"]["en_iyi_model"]
    assert sum(ozet["risk_dagilim"].values()) == ozet["meta"]["toplam_kayit"]
    assert all(abs(x["gap"]) <= 5 for x in ozet["modeller"]), "eğitim–test farkı %5'i aşan model var"
    for dosya in ("model_karsilastirma_rapor.xlsx", "tahmin_sonuclari.xlsx", "ogrenme_egrisi.png", "stok_analiz_sonuc.json"):
        assert os.path.exists(os.path.join(m.CIKTI_KLASORU, dosya)), dosya


@adim("2. Fason Stok Risk Ajanı")
def _():
    import fason_stok_ai as fa
    s = fa.run_all()
    f1 = {m["model"]: m["f1"] for m in s["model_karsilastirma"] if not m.get("anomali")}
    assert set(f1) == {"XGBoost", "Random Forest", "SVM"}, f1
    assert not {"Stok_Gun", "Stok_Yas_Gun", "Aylik_Tuketim"} & set(s["meta"]["ozellikler"]), "stok günü girdi olmamalı"
    sz = s["veri_sizintisi"]
    assert sz["taban_f1"] < sz["sizintisiz_f1"] < sz["sizintili_f1"], sz
    assert sum(s["risk_dagilim"].values()) == s["meta"]["toplam_kayit"]
    t = fa.tek_kayit_tahmin(fa.SON_PAKET, {"tedarikci": "Beta Ceramics", "stok_gun": 200, "miktar": 1500})
    assert t["risk"] == "ACİL" and t["ml"]["risk"] in fa.SINIFLAR, t
    assert fa.tek_kayit_tahmin(None, {"stok_gun": 10, "miktar": 5})["risk"] == "NORMAL"
    kural = fa.predict_all(None, fa.generate_mock_data(300))
    assert {"ML_Risk", "Aksiyon_Onerisi"} <= set(kural.columns)
    print(f"\n  Macro F1: {f1} | veri: {s['meta']['veri_kaynagi']}")


@adim("3. Eskalasyon Tahmini Ajanı (sentetik seri)")
def _():
    import calistir
    T, rng = tempfile.mkdtemp(), np.random.default_rng(1)
    gun = pd.date_range("2021-06-01", "2026-05-31", freq="D")
    pd.DataFrame({"tarih": gun, "fiyat": 7 * np.exp(np.cumsum(rng.normal(0.0012, 0.008, len(gun))))}).to_csv(f"{T}/motorin_gunluk.csv", index=False)
    gun = pd.date_range("2011-12-01", "2026-05-15", freq="D")
    pd.DataFrame({"tarih": gun, "fiyat": 150 * np.exp(np.cumsum(rng.normal(0.0006, 0.03, len(gun))))}).to_csv(f"{T}/ptf_gunluk.csv", index=False)
    ay = pd.date_range("2005-01-01", "2026-05-01", freq="MS")
    usd = 1.4 * np.exp(np.cumsum(rng.normal(0.013, 0.035, len(ay))))
    pd.DataFrame({"tarih": ay, "kur": usd}).to_csv(f"{T}/usd_try_aylik.csv", index=False)
    pd.DataFrame({"tarih": ay, "kur": usd * 1.15}).to_csv(f"{T}/eur_try_aylik.csv", index=False)
    brent = 70 + 10 * np.sin(np.arange(len(ay)) / 9)
    pd.DataFrame({"tarih": ay, "brent_usd": brent, "usd_try": usd}).to_csv(f"{T}/motorin_brent_dolar.csv", index=False)
    s = calistir.calistir(T, os.path.join(T, "agent_sonuclar.json"), verbose=False)
    assert set(s["ajanlar"]) == {"usd", "eur", "motorin", "ptf"}, s["meta"]["hatalar"]
    assert "Brent+USD-Ridge" in s["ajanlar"]["motorin"]["modeller"]
    for a in s["ajanlar"].values():
        assert a["tahmin"] and a["tahmin"] > 0 and a["karar"]
        print(f"  {a['parametre']:<8} {a['en_iyi_model']:<14} test MAPE %{a['test_mape']:.2f}  ay={a['ay_sayisi']}  karar={a['karar']}")
    bos = calistir.calistir(tempfile.mkdtemp(), os.path.join(T, "bos.json"), verbose=False)
    assert not bos["ajanlar"] and len(bos["meta"]["hatalar"]) == 4 and not os.path.exists(os.path.join(T, "bos.json"))


@adim("4. Sunucu uç noktaları")
def _():
    import proxy
    c = proxy.app.test_client()
    for yol in ("/", "/landing.html", "/stok_command_center.html", "/fason_stok_risk_ajan.html", "/talep_tahmini_agent.html"):
        assert c.get(yol).status_code == 200, yol
    for yol in ("/.env", "/proxy.py", "/fason_risk/fason_stok_ai.py", "/stok_risk/moq.xlsx"):
        assert c.get(yol).status_code == 404, f"{yol} dışarı verilmemeli"
    assert c.get("/api/saglik").get_json()["fason_ai_ok"]
    assert c.get("/api/stok-analiz").status_code == 200
    assert c.get("/api/rso/durum").status_code == 200
    assert c.post("/api/rso/tetikle", json={"process": "yok"}).status_code == 400
    t = c.post("/api/fason-tahmin", json={"tedarikci": "Gamma Tiles", "stok_gun": 75, "miktar": 800}).get_json()
    assert t["risk"] == "KRİTİK", t
    print("  sayfalar 200, gizli dosyalar 404, API yanıtları doğru")


@adim("5. LLM gizlilik katmanı (maskeleme)")
def _():
    import gizlilik, proxy
    m = gizlilik.Maskeleyici()
    metin = ("Sen Demo Tiles Co. ajanısın. Beta Ceramics'nun partisi K104455R2210DEMO00001, Delta Surfaces ve Gamma Tiles; "
             "QUILL / 30X60 QUILL WHITE MATT 7.5MM nR satış 194729, stok 392 gün. Random Forest F1 0.32, R10B.")
    sayac = {}
    maskeli = m.maskele(metin, sayac)
    for gizli in ("Demo Tiles", "Beta Ceramics", "Delta Surfaces", "Gamma Tiles", "QUILL", "K104455R2210DEMO00001", "QUILL WHITE MATT"):
        assert gizli not in maskeli, f"{gizli} maskelenmedi: {maskeli}"
    for acik in ("194729", "392 gün", "Random Forest", "0.32", "R10B"):
        assert acik in maskeli, f"{acik} korunmalıydı"
    assert m.geri_cevir(maskeli) == metin, "geri çevirme birebir olmalı"
    govde = m.istek_maskele({"system": "Beta Ceramics", "messages": [{"role": "user", "content": "Beta Ceramics riski?"}]})
    assert "Beta Ceramics" not in json.dumps(govde, ensure_ascii=False) and "TEDARIKCI_" in govde["messages"][0]["content"]
    y = m.yanit_geri_cevir({"content": [{"type": "text", "text": govde["messages"][0]["content"]}]})
    assert y["content"][0]["text"] == "Beta Ceramics riski?"
    c = proxy.app.test_client()
    assert c.get("/api/gizlilik").get_json()["maskeleme_acik"] is True
    # Arayüz maskelemesi: panolara giden veri ve ekrandaki yanıt takma adlarla kalır (ARAYUZ_MASKELEME=0 ile kapanır)
    if gizlilik.arayuz_maskeli():
        ham = json.load(open(os.path.join(KOK, "stok_risk", "ciktilar", "stok_analiz_sonuc.json"), encoding="utf-8"))
        giden = json.dumps(c.get("/api/stok-analiz").get_json(), ensure_ascii=False)
        assert "SERI_" in giden and "URUN_" in giden, "stok çıktısı tarayıcıya takma adla gitmeli"
        for u in ham["kritik_urunler"]:
            assert u["seri"] not in giden and u["urun"] not in giden, f"{u['seri']} arayüze sızdı"
        assert m.veri_geri_cevir({"tedarikci": m.maskele("Gamma Tiles")})["tedarikci"] == "Gamma Tiles"      # anlık tahmin: takma ad → gerçek ad
        kalan = m.yanit_geri_cevir({"content": [{"type": "text", "text": "TEDARIKCI_01"}]}, cevir=False)
        assert kalan["content"][0]["text"] == "TEDARIKCI_01", "arayüz maskeliyken yanıt geri çevrilmemeli"
    print(f"  {maskeli}\n  değiştirilen: {sayac}")


print(f"\n{'='*78}\n  SONUÇ\n{'='*78}")
for ad, tamam, hata in sonuclar:
    print(f"  {'✓' if tamam else '✗'} {ad}{'' if tamam else '  → ' + hata}")
sys.exit(0 if all(t for _, t, _ in sonuclar) else 1)
