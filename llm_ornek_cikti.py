"""
llm_ornek_cikti.py — LLM modülünün örnek çıktıları ve gizlilik kanıtı
======================================================================
    python llm_ornek_cikti.py        (internet ve .env içinde ANTHROPIC_API_KEY gerekir)

Gerçek analiz sonuçlarından iki soru üretir, sunucunun /v1/messages yolundan (maskeleme açık)
gönderir ve llm_ornekler.md dosyasına her örnek için üç şeyi yazar:
  1) kullanıcının sorduğu soru,
  2) şirketten dışarı çıkan (maskeli) metin ve modelin ham (maskeli) yanıtı,
  3) kullanıcıya gösterilen (geri çevrilmiş) yanıt.
"""
import os, sys, json
KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
import proxy, gizlilik

fason = json.load(open(os.path.join(KOK, "fason_risk", "fason_analiz_sonuc.json"), encoding="utf-8"))
stok  = json.load(open(os.path.join(KOK, "stok_risk", "ciktilar", "stok_analiz_sonuc.json"), encoding="utf-8"))

fason_sistem = ("Sen Demo Tiles Co. Fason Stok Risk Ajanısın. Risk sınıfları stok gününe göre: NORMAL ≤15, İZLE 16–30, "
                "RİSKLİ 31–60, KRİTİK 61–180, ACİL >180 gün. Kısa, somut ve Türkçe yanıt ver.\n\nRİSK DAĞILIMI: "
                + ", ".join(f"{k}: {v}" for k, v in fason["risk_dagilim"].items()) + "\n\nTEDARİKÇİLER:\n"
                + "\n".join(f"- {t['ad']}: risk skoru {t['risk_skoru']}, {t['acil']} ACİL, {t['kritik']} KRİTİK, "
                            f"{t['toplam']} kayıt, ort. {t['ort_stok_gun']} gün" for t in fason["tedarikci_ozet"])
                + "\n\nEN KRİTİK KAYITLAR:\n"
                + "\n".join(f"- {k['tedarikci']} — {k['malzeme']}: {k['stok_gun']:.0f} gün, {k['miktar']:.0f} m²"
                            for k in fason["kritik_kayitlar"][:5]))
stok_sistem = ("Sen Demo Tiles Co. Stok Analizi Ajanısın. Risk sınıfları satış/üretim oranına göre belirlenir "
               "(Çok Satan ve oran > 8: Yüksek Risk). Kısa, somut ve Türkçe yanıt ver.\n\nRİSK DAĞILIMI: "
               + json.dumps(stok["risk_dagilim"], ensure_ascii=False) + "\n\nYÜKSEK RİSKLİ ÜRÜNLER:\n"
               + "\n".join(f"- {u['seri']} / {u['urun']}: satış {u['satis']:.0f}, üretim {u['uretim']:.0f}, oran {u['oran']}"
                           for u in stok["kritik_urunler"][:5]))
ornekler = [
    ("Fason Stok Risk Ajanı", fason_sistem, "Beta Ceramics için bu hafta hangi üç aksiyonu almalıyım? Öncelik sırasıyla yaz."),
    ("Stok Analizi Ajanı", stok_sistem, "Yüksek riskli ürünlerden hangisinin üretimi önce artırılmalı ve neden?"),
]

istemci, cikti = proxy.app.test_client(), ["# LLM Modülü — Örnek Çıktılar ve Gizlilik Kanıtı\n",
    f"Maskeleme: {'AÇIK' if gizlilik.acik_mi() else 'KAPALI'} · model: {proxy.ANTHROPIC_MODEL or 'claude-sonnet-5-5'}\n"]
for i, (ajan, sistem, soru) in enumerate(ornekler, 1):
    r = istemci.post("/v1/messages", json={"model": "claude-sonnet-5-5", "max_tokens": 500, "system": sistem,
                                           "messages": [{"role": "user", "content": soru}]})
    d = r.get_json()
    if r.status_code != 200:
        sys.exit(f"Örnek {i} alınamadı: {d}")
    son = gizlilik.MASKE.son
    yanit = "".join(b.get("text", "") for b in d["content"])
    for ad in [t["ad"] for t in fason["tedarikci_ozet"]] + ["Demo Tiles"]:
        assert ad not in son["gonderilen_sistem"] + son["gonderilen_son_soru"], f"{ad} dışarı sızdı"
    cikti += [f"\n## Örnek {i} — {ajan}\n", f"**Kullanıcının sorusu:** {soru}\n",
              f"**Değiştirilen ifade sayısı:** {son['degistirilen']}\n",
              "**Şirketten dışarı çıkan metin (LLM'in gördüğü):**\n", "```\n" + son["gonderilen_sistem"].replace(gizlilik.SISTEM_NOTU, "")
              + "\n\nSORU: " + son["gonderilen_son_soru"] + "\n```\n",
              "**Modelin ham yanıtı (takma adlarla):**\n", "```\n" + son.get("gelen_yanit_maskeli", "") + "\n```\n",
              "**Kullanıcıya gösterilen yanıt (" + ("ekranda da takma adlarla — arayüz maskelemesi açık" if gizlilik.arayuz_maskeli()
                                                    else "yerelde geri çevrilmiş") + "):**\n", yanit + "\n"]
    print(f"Örnek {i} tamam ({son['toplam_degisiklik']} ifade maskelendi)")
with open(os.path.join(KOK, "llm_ornekler.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(cikti))
print("Yazıldı: llm_ornekler.md")
