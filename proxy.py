"""
AI Tedarik Zinciri  |  Lokal API Proxy Sunucusu (tek sunucu)
ENM457/458 Lisans Tezi

Eski proxy.py (ana ekran + Claude proxy) ile proxy_fason.py (fason analiz + RSO)
bu dosyada birleştirildi.

Kurulum:
  pip install -r requirements.txt

Çalıştır:
  python proxy.py

Tarayıcıdan aç:
  http://localhost:5001                              (ana ekran)
  http://localhost:5001/fason_stok_risk_ajan.html    (fason ajanı)

API anahtarı proje kökündeki .env dosyasından okunur (ANTHROPIC_API_KEY).
"""

import os
import sys
import json
import threading
import requests
from datetime import datetime
import gizlilik
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ortak_env import env_yukle

env_yukle()

# =============================================================================
# SUNUCU AYARLARI
# =============================================================================

app   = Flask(__name__)
CORS(app)

# Claude API anahtarı ve (isteğe bağlı) model adı .env dosyasından gelir
ANTHROPIC_KEY   = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "")   # doluysa HTML'deki modeli ezer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FASON_DIR  = os.path.join(SCRIPT_DIR, "fason_risk")          # fason_stok_ai.py burada
CACHE_PATH = os.path.join(FASON_DIR, "fason_stok_cache.json")

# =============================================================================
# fason_stok_ai.py — IMPORT
# =============================================================================

if FASON_DIR not in sys.path:
    sys.path.insert(0, FASON_DIR)

try:
    import fason_stok_ai
    from fason_stok_ai import run_all, DATA_PATH, SHEET_NAME
    FASON_AI_OK = True
    print("[OK] fason_stok_ai modülü yüklendi.")
except Exception as _e:
    FASON_AI_OK = False
    print(f"[UYARI] fason_stok_ai yüklenemedi: {_e}")

_analiz_calisiyor = False


def _arayuz(veri):
    """Tarayıcıya giden analiz çıktısı: arayüz maskelemesi açıksa tedarikçi, ürün ve seri adları takma adla gider."""
    return gizlilik.MASKE.veri_maskele(veri) if gizlilik.arayuz_maskeli() else veri

# =============================================================================
# ANALİZ — Arka Plan Thread
# =============================================================================

def _run_analiz_thread():
    """Modeli arka planda çalıştırır, sonucu cache'e yazar."""
    global _analiz_calisiyor
    _analiz_calisiyor = True
    try:
        print("[...] Fason stok analizi başladı...")
        sonuc = run_all(DATA_PATH, SHEET_NAME)

        # JSON serialize edilemeyen tipleri düzelt
        def _fix(obj):
            if hasattr(obj, "item"):   return obj.item()   # numpy scalar
            if hasattr(obj, "tolist"): return obj.tolist() # numpy array
            return str(obj)

        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(sonuc, f, ensure_ascii=False, indent=2, default=_fix)

        print(f"[OK] Analiz tamamlandı — {sonuc['meta']['toplam_kayit']} kayıt, cache yazıldı.")

    except Exception as e:
        import traceback
        err = {
            "error": str(e),
            "trace": traceback.format_exc(),
            "meta" : {"analiz_tarihi": datetime.now().strftime("%d.%m.%Y %H:%M"), "is_mock": True}
        }
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(err, f, ensure_ascii=False)
        print(f"[HATA] Analiz thread hatası: {e}")
    finally:
        _analiz_calisiyor = False


# =============================================================================
# API ROTLARI — Fason Analiz
# =============================================================================

@app.route("/api/fason-analiz", methods=["GET"])
def get_fason_analiz():
    """Önbellekteki analiz sonucunu döndür."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            return jsonify(_arayuz(json.load(f)))
    return jsonify({"status": "yok", "msg": "The analysis has not been run yet. Call /api/fason-analiz/run."}), 404


@app.route("/api/fason-analiz/run", methods=["POST"])
def run_fason_analiz():
    """Arka planda yeni analiz başlat."""
    global _analiz_calisiyor
    if not FASON_AI_OK:
        return jsonify({"status": "hata", "msg": "fason_stok_ai.py could not be loaded. Are the libraries installed?"}), 500
    if _analiz_calisiyor:
        return jsonify({"status": "calisiyor", "msg": "Analysis is already running..."})
    t = threading.Thread(target=_run_analiz_thread, daemon=True)
    t.start()
    return jsonify({"status": "baslatildi", "msg": "Analysis started. Results will be ready in ~30-90 s."})


@app.route("/api/fason-analiz/durum", methods=["GET"])
def get_fason_analiz_durum():
    """Analiz durum kontrolü."""
    return jsonify({
        "calisiyor"    : _analiz_calisiyor,
        "cache_var"    : os.path.exists(CACHE_PATH),
        "fason_ai_ok"  : FASON_AI_OK,
        "cache_path"   : CACHE_PATH,
    })


@app.route("/api/fason-analiz/reset", methods=["POST"])
def reset_cache():
    """Cache'i sil, yeniden analiz yapılabilsin."""
    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)
    return jsonify({"status": "ok", "msg": "Cache cleared."})


# =============================================================================
# API ROTLARI — Tek Kayıt Tahmin (Sipariş Formu için)
# =============================================================================

@app.route("/api/fason-tahmin", methods=["POST"])
def fason_tahmin():
    """
    Tek bir fason kaydı için anlık risk tahmini.
    Body: { tedarikci, stok_gun, miktar, satis_adedi?, segment_kodu? }
    Analiz bu oturumda çalıştırıldıysa eğitilmiş model, değilse stok günü eşikleri kullanılır.
    """
    if not FASON_AI_OK:
        return jsonify({"error": "Model yüklenemedi"}), 500
    try:
        girdi = gizlilik.MASKE.veri_geri_cevir(request.get_json() or {})     # ekrandaki TEDARIKCI_nn → gerçek ad
        return jsonify(fason_stok_ai.tek_kayit_tahmin(fason_stok_ai.SON_PAKET, girdi))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================================================================
# API ROTLARI — Stok Analizi ve Eskalasyon Tahmini ajanları
# =============================================================================

STOK_DIR   = os.path.join(SCRIPT_DIR, "stok_risk")
TALEP_DIR  = os.path.join(SCRIPT_DIR, "talep_tahmini")
STOK_JSON  = os.path.join(STOK_DIR, "ciktilar", "stok_analiz_sonuc.json")
ESK_JSON   = os.path.join(TALEP_DIR, "agent_sonuclar.json")
_arka_plan = {"stok": {"calisiyor": False, "hata": None}, "eskalasyon": {"calisiyor": False, "hata": None}}


def _arka_planda(ad, fonksiyon):
    """Uzun süren analizi thread içinde çalıştırır; sonuç dosyaya yazılır."""
    durum = _arka_plan[ad]
    if durum["calisiyor"]:
        return jsonify({"status": "calisiyor", "msg": "Analysis is already running..."})

    def calis():
        durum.update(calisiyor=True, hata=None)
        try:
            fonksiyon()
            print(f"[OK] {ad} analizi tamamlandı.")
        except Exception as e:
            durum["hata"] = str(e)
            print(f"[HATA] {ad} analizi: {e}")
        finally:
            durum["calisiyor"] = False

    threading.Thread(target=calis, daemon=True).start()
    return jsonify({"status": "baslatildi", "msg": "Analysis started."})


def _json_dosya(yol, yok_mesaji, maskele=False):
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            veri = json.load(f)
        return jsonify(_arayuz(veri) if maskele else veri)
    return jsonify({"status": "yok", "msg": yok_mesaji}), 404


def _stok_calistir():
    if STOK_DIR not in sys.path:
        sys.path.insert(0, STOK_DIR)
    import stok_risk_modeller
    stok_risk_modeller.main()


def _eskalasyon_calistir():
    if TALEP_DIR not in sys.path:
        sys.path.insert(0, TALEP_DIR)
    import calistir
    sonuc = calistir.calistir(verbose=False)
    if not sonuc["ajanlar"]:
        raise RuntimeError("No agent could run: the data files are missing. Run opet_motorin_indir.py, "
                           "epias_ptf_indir.py and doviz_indir.py first.")


@app.route("/api/stok-analiz", methods=["GET"])
def get_stok_analiz():
    return _json_dosya(STOK_JSON, "The stock analysis has not been run yet.", maskele=True)

@app.route("/api/stok-analiz/run", methods=["POST"])
def run_stok_analiz():
    return _arka_planda("stok", _stok_calistir)

@app.route("/api/eskalasyon", methods=["GET"])
def get_eskalasyon():
    return _json_dosya(ESK_JSON, "The escalation agents have not been run yet.")

@app.route("/api/eskalasyon/run", methods=["POST"])
def run_eskalasyon():
    return _arka_planda("eskalasyon", _eskalasyon_calistir)

@app.route("/api/analiz-durum/<ad>", methods=["GET"])
def analiz_durum(ad):
    if ad not in _arka_plan:
        return jsonify({"status": "bilinmiyor"}), 404
    yol = STOK_JSON if ad == "stok" else ESK_JSON
    return jsonify({**_arka_plan[ad], "sonuc_var": os.path.exists(yol)})


# =============================================================================
# API ROTLARI — Claude Proxy (/v1/messages)
# =============================================================================

@app.route("/v1/messages", methods=["POST", "OPTIONS"])
def proxy_messages():
    """Anthropic Claude API proxy."""
    if request.method == "OPTIONS":
        return "", 200
    try:
        if not ANTHROPIC_KEY:
            return jsonify({"error": {"message": "ANTHROPIC_API_KEY is not set in .env", "type": "proxy_error"}}), 500
        payload = request.get_json()
        if ANTHROPIC_MODEL:
            payload["model"] = ANTHROPIC_MODEL
        # Gizlilik: firma, tedarikçi, ürün adları ve malzeme kodları sunucudan çıkmadan takma adla değiştirilir
        maskeli = gizlilik.acik_mi()
        if maskeli:
            payload = gizlilik.MASKE.istek_maskele(payload)
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key"        : ANTHROPIC_KEY,
                "anthropic-version": "2023-06-01",
                "content-type"     : "application/json",
            },
            json=payload,
            timeout=60,
        )
        yanit = resp.json()
        if maskeli:
            # Arayüz maskelemesi açıksa yanıt ekranda da takma adlarla kalır; kapalıysa burada, yerelde geri çevrilir
            yanit = gizlilik.MASKE.yanit_geri_cevir(yanit, cevir=not gizlilik.arayuz_maskeli())
        return jsonify(yanit), resp.status_code
    except Exception as e:
        return jsonify({"error": {"message": str(e), "type": "proxy_error"}}), 500


@app.route("/api/gizlilik", methods=["GET"])
def gizlilik_durum():
    """Maskeleme durumu ve LLM'e en son gönderilen (maskeli) metin — dışarıya ne çıktığını denetlemek için."""
    return jsonify(gizlilik.MASKE.ozet())


# =============================================================================
# HTML DOSYA SERVE
# =============================================================================

IZINLI_UZANTILAR = {".html", ".css", ".js", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".gif"}

@app.route("/")
def index():
    return _serve("landing.html")

@app.route("/<path:filename>")
def serve_file(filename):
    return _serve(filename)

def _serve(name: str):
    """Yalnızca sayfa/görsel dosyalarını SCRIPT_DIR'den servis eder (.env, .py, veri dosyaları verilmez)."""
    uzanti = os.path.splitext(name)[1].lower()
    gizli  = any(parca.startswith(".") for parca in name.split("/"))
    if uzanti in IZINLI_UZANTILAR and not gizli and os.path.isfile(os.path.join(SCRIPT_DIR, name)):
        return send_from_directory(SCRIPT_DIR, name)
    return f"<h2 style='font-family:monospace'>{name} not found</h2>", 404


# =============================================================================
# API ROTLARI — UiPath RSO Entegrasyonu
# =============================================================================

import subprocess
import glob as _glob

# UiPath Robot yürütülebilir dosyasının olası konumları
UIPATH_PATHS = [
    r"C:\Program Files\UiPath\Studio\UiRobot.exe",
    r"C:\Program Files (x86)\UiPath\Studio\UiRobot.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\UiPath\app-25.4.0\UiRobot.exe"),
    os.path.expandvars(r"%LOCALAPPDATA%\UiPath\app-24.12.0\UiRobot.exe"),
    os.path.expandvars(r"%LOCALAPPDATA%\UiPath\app-24.10.0\UiRobot.exe"),
]

# RSO process dosyaları — TEZ/rso_processes/ klasöründe olmalı
RSO_PROCESSES_DIR = os.path.join(SCRIPT_DIR, "rso_processes")

RSO_PROCESS_MAP = {
    "fason_cek"     : "FasonStokRaporuCek",
    "tedi_guncelle" : "TedarikciGuncelle",
    "yaslanma_cek"  : "YaslanmaRaporuCek",
    "eskalat"       : "TedarikciEskalayon",
    "rapor"         : "FasonRaporOlustur",
    "mail"          : "UyariMailGonder",
}

_rso_jobs = {}  # { job_id: { "durum", "process", "baslangic", "cikti" } }


def _uipath_exe():
    """Kurulu UiRobot.exe yolunu döndür, bulamazsa None."""
    for p in UIPATH_PATHS:
        if os.path.exists(p):
            return p
    # Wildcard ile ara (sürüm numarası farklı olabilir)
    pattern = os.path.expandvars(r"%LOCALAPPDATA%\UiPath\app-*\UiRobot.exe")
    matches = _glob.glob(pattern)
    if matches:
        return sorted(matches)[-1]  # en yeni sürüm
    return None


def _run_uipath_thread(job_id: str, exe: str, xaml_path: str):
    """UiRobot.exe process'i arka planda çalıştır."""
    _rso_jobs[job_id]["durum"] = "calisiyor"
    try:
        result = subprocess.run(
            [exe, "execute", "--file", xaml_path],
            capture_output=True, text=True, timeout=120
        )
        _rso_jobs[job_id]["durum"]  = "tamamlandi" if result.returncode == 0 else "hata"
        _rso_jobs[job_id]["cikti"]  = result.stdout or result.stderr
        _rso_jobs[job_id]["kod"]    = result.returncode
    except subprocess.TimeoutExpired:
        _rso_jobs[job_id]["durum"] = "zaman_asimi"
        _rso_jobs[job_id]["cikti"] = "The process did not finish within 120 seconds."
    except Exception as e:
        _rso_jobs[job_id]["durum"] = "hata"
        _rso_jobs[job_id]["cikti"] = str(e)
    _rso_jobs[job_id]["bitis"] = datetime.now().strftime("%H:%M:%S")


@app.route("/api/rso/durum", methods=["GET"])
def rso_durum():
    """UiPath kurulum durumu ve process dosyalarını kontrol et."""
    exe = _uipath_exe()
    processes = {}
    if os.path.exists(RSO_PROCESSES_DIR):
        for key, name in RSO_PROCESS_MAP.items():
            xaml = os.path.join(RSO_PROCESSES_DIR, name, "Main.xaml")
            processes[key] = {
                "isim"    : name,
                "xaml_var": os.path.exists(xaml),
                "xaml_yol": xaml,
            }
    return jsonify({
        "uipath_kurulu"  : exe is not None,
        "uipath_yol"     : exe,
        "processes_dir"  : RSO_PROCESSES_DIR,
        "processes"      : processes,
        "aktif_joblar"   : {k: v for k, v in _rso_jobs.items() if v["durum"] == "calisiyor"},
    })


@app.route("/api/rso/tetikle", methods=["POST"])
def rso_tetikle():
    """
    UiPath process tetikle.
    Body: { "process": "fason_cek" }
    """
    data       = request.get_json() or {}
    process_key = data.get("process", "")

    if process_key not in RSO_PROCESS_MAP:
        return jsonify({"durum": "hata", "msg": f"Unknown process: {process_key}"}), 400

    exe = _uipath_exe()
    if not exe:
        return jsonify({
            "durum"    : "uipath_yok",
            "msg"      : "UiPath Robot is not installed. Please install UiPath Studio or Community Edition.",
            "indirme"  : "https://www.uipath.com/developers/community-edition-download",
        }), 503

    process_name = RSO_PROCESS_MAP[process_key]
    xaml_path    = os.path.join(RSO_PROCESSES_DIR, process_name, "Main.xaml")

    if not os.path.exists(xaml_path):
        return jsonify({
            "durum": "process_yok",
            "msg"  : f"Process file not found: {xaml_path}",
            "bilgi": f"Create a project named '{process_name}' in UiPath Studio and save it under {RSO_PROCESSES_DIR}.",
        }), 404

    job_id = f"{process_key}_{datetime.now().strftime('%H%M%S')}"
    _rso_jobs[job_id] = {
        "durum"    : "bekliyor",
        "process"  : process_name,
        "baslangic": datetime.now().strftime("%H:%M:%S"),
        "cikti"    : "",
    }

    t = threading.Thread(
        target=_run_uipath_thread,
        args=(job_id, exe, xaml_path),
        daemon=True
    )
    t.start()

    return jsonify({
        "durum"  : "baslatildi",
        "job_id" : job_id,
        "process": process_name,
        "msg"    : f"{process_name} started.",
    })


@app.route("/api/rso/job/<job_id>", methods=["GET"])
def rso_job_durum(job_id):
    """Belirli bir job'un durumunu döndür."""
    job = _rso_jobs.get(job_id)
    if not job:
        return jsonify({"durum": "bulunamadi"}), 404
    return jsonify(job)


# =============================================================================
# SAĞLIK KONTROLÜ
# =============================================================================

@app.route("/api/saglik", methods=["GET"])
def saglik():
    """Sunucu durumu."""
    return jsonify({
        "durum"        : "çalışıyor",
        "fason_ai_ok"  : FASON_AI_OK,
        "cache_var"    : os.path.exists(CACHE_PATH),
        "calisiyor"    : _analiz_calisiyor,
        "script_dir"   : SCRIPT_DIR,
        "zaman"        : datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
    })


# =============================================================================
# BAŞLAT
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  AI Tedarik Zinciri Sunucusu")
    print("  ENM457/458 Lisans Tezi")
    print("="*55)
    print(f"  Ana sayfa : http://localhost:5001")
    print(f"  Fason     : /api/fason-analiz[/run|/durum]   /api/fason-tahmin")
    print(f"  Stok      : /api/stok-analiz[/run]")
    print(f"  Eskalasyon: /api/eskalasyon[/run]")
    print(f"  RSO       : /api/rso/tetikle   /api/rso/durum")
    print(f"  Sağlık    : http://localhost:5001/api/saglik  [GET]")
    print(f"  Script dir: {SCRIPT_DIR}")
    print(f"  fason_ai  : {'✓ Yüklendi' if FASON_AI_OK else '✗ Yüklenemedi'}")
    print(f"  API key   : {'✓ .env' if ANTHROPIC_KEY else '✗ .env içinde ANTHROPIC_API_KEY yok'}")
    print(f"  Gizlilik  : LLM maskeleme {'açık' if gizlilik.acik_mi() else 'KAPALI'} · arayüzde takma ad {'açık' if gizlilik.arayuz_maskeli() else 'kapalı'} (firma: {gizlilik.FIRMA_TAKMA})")
    print("="*55 + "\n")

    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
