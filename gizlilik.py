"""
gizlilik.py — LLM'e giden metinlerde takma adlandırma (pseudonymization)
=========================================================================
Harici LLM API'sine (Anthropic) gönderilen her istek, sunucudan çıkmadan önce bu modülden geçer:

    firma adı            → Sanitary Firm   (FIRMA_TAKMA; .env içinde FIRMA_TAKMA_AD ile değiştirilebilir)
    tedarikçi adları     → TEDARIKCI_01, TEDARIKCI_02, ...
    ürün / seri adları   → URUN_0001, ...  /  SERI_001, ...
    malzeme, parti kodu  → KOD_0001, ...

Eşleme tablosu yalnızca bu bilgisayarın belleğinde tutulur, hiçbir yere gönderilmez ve diske
yazılmaz.

Arayüz maskelemesi (varsayılan: açık): takma adlar ekranda da kullanılır. Modelin yanıtı geri
çevrilmez; /api/stok-analiz ve /api/fason-analiz çıktılarındaki tedarikçi, ürün ve seri adları da
tarayıcıya takma adla gider. Böylece ekran görüntülerinde ve sunumlarda gerçek ad görünmez.
.env içinde ARAYUZ_MASKELEME=0 yazılırsa eski davranışa dönülür: yanıt kullanıcıya gösterilmeden
önce takma adlar gerçek adlara geri çevrilir ve panolar gerçek adları gösterir.
Sayısal değerler (stok günü, miktar, skor) analiz için gerekli olduğundan maskelenmez; kime ve
hangi ürüne ait oldukları ise dışarıdan anlaşılamaz.

.env içinde LLM_MASKELEME=0 yazılırsa LLM'e giden metnin maskelenmesi kapanır (varsayılan: açık).
"""

import os
import re
import json
import threading
from datetime import datetime

_KOK = os.path.dirname(os.path.abspath(__file__))
KAYIT_YOLU = os.path.join(_KOK, "gizlilik_kayit.jsonl")       # yalnızca MASKELİ metin ve sayaçlar

# Firma adları ve varsayılan tedarikçiler koda yazılmaz: .env içinden okunur (virgülle ayrılmış).
#   FIRMA_ADLARI=Demo Tiles Co.,Demo Tiles,DEMO TILES
#   TEDARIKCI_ADLARI=Beta Ceramics,Gamma Tiles
# Tanımlı değilse sentetik veri setinin hayali firma adı kullanılır.
def _liste(anahtar: str, varsayilan: list) -> list:
    deger = os.environ.get(anahtar, "").strip()
    return [x.strip() for x in deger.split(",") if x.strip()] if deger else varsayilan

FIRMA_ADLARI = _liste("FIRMA_ADLARI", ["Demo Tiles Co.", "Demo Tiles", "DEMO TILES"])
FIRMA_TAKMA  = os.environ.get("FIRMA_TAKMA_AD", "").strip() or "Sanitary Firm"   # firma adının yerine yazılan ad
VARSAYILAN_TEDARIKCILER = _liste("TEDARIKCI_ADLARI", [])   # veri dosyasından da okunur

# Malzeme / parti kodu: en az 9 karakter, büyük harf + rakam karışık (ör. K104455R2210DEMO0, 140DEMO22X)
_KOD_RE   = re.compile(r"(?<![A-Za-z0-9_])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{9,32}(?![A-Za-z0-9_])")
_TAKMA_RE = re.compile(r"(" + re.escape(FIRMA_TAKMA) + r"|FIRMA_A|TEDARIKCI_\d{2}|URUN_\d{4}|SERI_\d{3}|KOD_\d{4})", re.IGNORECASE)

SISTEM_NOTU = (f"\n\nNOTE: {FIRMA_TAKMA}, TEDARIKCI_nn (supplier), URUN_nnnn (product), SERI_nnn (series) and KOD_nnnn "
               "(material / batch code) are pseudonyms used for confidentiality. Use them exactly as written; "
               "do not try to guess the real names and do not change the format of a pseudonym.")


def acik_mi() -> bool:
    return os.environ.get("LLM_MASKELEME", "1").strip().lower() not in ("0", "false", "hayir", "hayır", "kapali", "kapalı")


def arayuz_maskeli() -> bool:
    """Takma adlar ekranda da gösterilsin mi? (varsayılan: evet; .env içinde ARAYUZ_MASKELEME=0 ile kapanır)"""
    return os.environ.get("ARAYUZ_MASKELEME", "1").strip().lower() not in ("0", "false", "hayir", "hayır", "kapali", "kapalı")


class Maskeleyici:
    def __init__(self):
        self._kilit   = threading.Lock()
        self._ileri   = {}        # gerçek ad → takma ad
        self._geri    = {}        # takma ad (büyük harf) → gerçek ad
        self._sayac   = {"TEDARIKCI": 0, "URUN": 0, "SERI": 0, "KOD": 0}
        self._sozluk_re = None
        self._yuklendi  = False
        self.son        = None    # son gönderilen isteğin maskeli özeti

    # ---- sözlük ---------------------------------------------------------------
    def _takma(self, tur: str, gercek: str) -> str:
        if gercek in self._ileri:
            return self._ileri[gercek]
        self._sayac[tur] += 1
        bicim = {"TEDARIKCI": "{}_{:02d}", "URUN": "{}_{:04d}", "SERI": "{}_{:03d}", "KOD": "{}_{:04d}"}[tur]
        takma = bicim.format(tur, self._sayac[tur])
        self._ileri[gercek], self._geri[takma] = takma, gercek
        return takma

    def _sozluk_yukle(self):
        """Tedarikçi, ürün ve seri adlarını yerel veri dosyalarından okur (dosya yoksa sessizce geçer)."""
        tedarikci, urun, seri = set(VARSAYILAN_TEDARIKCILER), set(), set()
        try:
            import pandas as pd
            yol = os.path.join(_KOK, "fason_risk", "fason_stok_raporu.xlsx")
            if os.path.exists(yol):
                d = pd.read_excel(yol, sheet_name="Sheet1", engine="openpyxl")
                d.columns = d.columns.str.strip()
                tedarikci |= set(d["Tedarikçi"].dropna().astype(str).str.strip())
                urun |= set(d["Malzeme kısa metni"].dropna().astype(str).str.strip())
            yol = os.path.join(_KOK, "stok_risk", "moq.xlsx")
            if os.path.exists(yol):
                d = pd.read_excel(yol, sheet_name="Satış Durumu Listesi", usecols=["Seri", "Malzeme kısa metni"])
                urun |= set(d["Malzeme kısa metni"].dropna().astype(str).str.strip())
                seri |= set(d["Seri"].dropna().astype(str).str.strip())
        except Exception as e:
            print(f"[gizlilik] veri sözlüğü kısmen yüklenemedi: {e}")
        for ad in sorted(t for t in tedarikci if len(t) >= 3):
            self._takma("TEDARIKCI", ad)
        for ad in sorted(u for u in urun if len(u) >= 6):
            self._takma("URUN", ad)
        # Seri adları (müşteri özel markaları dahil): büyük/küçük harfe duyarlı tam sözcük eşleşmesi.
        # Kısa bir seri adı düz metindeki büyük harfli bir sözcükle çakışırsa o sözcük de maskelenir;
        # yanıt geri çevrilirken aynı sözcüğe döndüğü için kullanıcı açısından kayıp olmaz.
        for ad in sorted(s for s in seri if len(s) >= 2 and s == s.upper() and s not in self._ileri):
            self._takma("SERI", ad)
        adlar = sorted(self._ileri, key=len, reverse=True)          # uzun olan önce eşleşsin
        self._sozluk_re = re.compile(r"(?<![A-Za-z0-9ÇĞİÖŞÜçğıöşü_])(" + "|".join(map(re.escape, adlar))
                                     + r")(?![A-Za-z0-9ÇĞİÖŞÜçğıöşü_])") if adlar else None
        self._firma_re = re.compile("|".join(map(re.escape, FIRMA_ADLARI)))
        self._yuklendi = True

    # ---- maskeleme / geri çevirme ----------------------------------------------
    def maskele(self, metin: str, sayac: dict | None = None) -> str:
        if not isinstance(metin, str) or not metin:
            return metin
        with self._kilit:
            if not self._yuklendi:
                self._sozluk_yukle()
            say = sayac if sayac is not None else {}

            def _art(tur):
                say[tur] = say.get(tur, 0) + 1

            def _sozluk(m):
                takma = self._ileri[m.group(1)]
                _art(takma.rsplit("_", 1)[0].lower()); return takma

            def _kod(m):
                _art("kod"); return self._takma("KOD", m.group(0))

            def _firma(m):
                _art("firma"); return FIRMA_TAKMA

            if self._sozluk_re:
                metin = self._sozluk_re.sub(_sozluk, metin)
            metin = self._firma_re.sub(_firma, metin)
            return _KOD_RE.sub(lambda m: m.group(0) if _TAKMA_RE.fullmatch(m.group(0)) else _kod(m), metin)

    def geri_cevir(self, metin: str, firma: str = FIRMA_ADLARI[0]) -> str:
        if not isinstance(metin, str) or not metin:
            return metin
        def _geri(m):
            t = m.group(1).upper()
            return firma if t in ("FIRMA_A", FIRMA_TAKMA.upper()) else self._geri.get(t, m.group(0))
        return _TAKMA_RE.sub(_geri, metin)

    # ---- arayüz verisi (JSON) -------------------------------------------------------
    def _veri(self, veri, fn):
        if isinstance(veri, str):
            return fn(veri)
        if isinstance(veri, list):
            return [self._veri(v, fn) for v in veri]
        if isinstance(veri, dict):
            return {k: self._veri(v, fn) for k, v in veri.items()}      # anahtarlar (alan adları) değişmez
        return veri

    def veri_maskele(self, veri):
        """Tarayıcıya giden analiz çıktısındaki (JSON) bütün metin değerlerini maskeler."""
        return self._veri(veri, self.maskele)

    def veri_geri_cevir(self, veri):
        """Tarayıcıdan gelen istekteki takma adları gerçek adlara çevirir (ör. anlık tahminde tedarikçi)."""
        return self._veri(veri, self.geri_cevir)

    # ---- Anthropic istek / yanıt gövdesi ------------------------------------------
    def _bloklar(self, icerik, fn):
        if isinstance(icerik, str):
            return fn(icerik)
        if isinstance(icerik, list):
            return [dict(b, text=fn(b["text"])) if isinstance(b, dict) and isinstance(b.get("text"), str) else b
                    for b in icerik]
        return icerik

    def istek_maskele(self, govde: dict) -> dict:
        """/v1/messages gövdesinin maskeli kopyasını döndürür ve özetini kaydeder."""
        sayac = {}
        fn = lambda t: self.maskele(t, sayac)
        yeni = dict(govde)
        if "system" in yeni:
            yeni["system"] = self._bloklar(yeni["system"], fn)
            if isinstance(yeni["system"], str):
                yeni["system"] += SISTEM_NOTU
        yeni["messages"] = [dict(m, content=self._bloklar(m.get("content"), fn)) for m in govde.get("messages", [])]
        son_soru = next((m["content"] for m in reversed(yeni["messages"])
                         if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        self.son = {"zaman": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "maskeleme": True,
                    "arayuz_maskeli": arayuz_maskeli(),
                    "degistirilen": sayac, "toplam_degisiklik": sum(sayac.values()),
                    "gonderilen_sistem": yeni.get("system") if isinstance(yeni.get("system"), str) else None,
                    "gonderilen_son_soru": son_soru}
        try:
            with open(KAYIT_YOLU, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: self.son[k] for k in ("zaman", "degistirilen", "toplam_degisiklik",
                                                              "gonderilen_son_soru")}, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return yeni

    def yanit_geri_cevir(self, yanit: dict, cevir: bool = True) -> dict:
        """Modelin (maskeli) yanıtını kaydeder; cevir=True ise takma adları gerçek adlara çevirir.
        Arayüz maskelemesi açıkken proxy cevir=False ile çağırır: yanıt ekranda da takma adlarla kalır."""
        if isinstance(yanit, dict) and isinstance(yanit.get("content"), list):
            if self.son is not None:
                self.son["gelen_yanit_maskeli"] = "".join(b.get("text", "") for b in yanit["content"] if isinstance(b, dict))
            if cevir:
                yanit = dict(yanit, content=self._bloklar(yanit["content"], self.geri_cevir))
        return yanit

    def ozet(self) -> dict:
        with self._kilit:
            if not self._yuklendi:
                self._sozluk_yukle()
        return {"maskeleme_acik": acik_mi(), "arayuz_maskeli": arayuz_maskeli(), "firma_takma_adi": FIRMA_TAKMA, "sozluk": dict(self._sayac), "son_istek": self.son}


MASKE = Maskeleyici()
