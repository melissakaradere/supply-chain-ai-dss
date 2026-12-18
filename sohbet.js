// sohbet.js — sohbet panellerinin ortak yardımcıları
//   mdRender(metin)  : modelin markdown yanıtını (başlık, liste, tablo, kalın, kod) HTML'e çevirir
//   enLabel(deger)   : sunucudan gelen Türkçe sabit etiketleri (risk sınıfı, karar kodu…) ekranda İngilizce gösterir
// Sunucudaki anahtarlar (ACİL, Yüksek Risk, IZLE…) değişmez; yalnızca ekrandaki karşılıkları buradadır.

const EN_LABEL = {
  // fason risk sınıfları
  'ACİL':'URGENT', 'KRİTİK':'CRITICAL', 'RİSKLİ':'RISKY', 'İZLE':'WATCH', 'NORMAL':'NORMAL',
  // stok risk sınıfları
  'Yüksek Risk':'High Risk', 'Orta Risk':'Medium Risk', 'Düşük Risk':'Low Risk', 'Stok Fazlası':'Excess Stock',
  // eskalasyon ajanları
  'IZLE':'WATCH',
  'NAKLIYE_ESKALASYON_TETIKLE':'TRIGGER FREIGHT ESCALATION', 'NAKLIYE_PAZARLIK_FIRSATI':'FREIGHT NEGOTIATION OPPORTUNITY',
  'KUR_ESKALASYON_TETIKLE':'TRIGGER FX ESCALATION', 'DOVIZLI_ALIM_FIRSATI':'FX PURCHASE OPPORTUNITY',
  'ENERJI_TUKETIMI_AZALT':'REDUCE ENERGY USE', 'ENERJI_YOGUN_URETIM_PLANI':'PLAN ENERGY-INTENSIVE PRODUCTION',
  'yok':'None', 'dikkat':'Caution', 'yapısal kırılma':'Structural break',
  'Motorin':'Diesel', 'TL/lt':'TL/L', 'Sentetik Demo Verisi':'Synthetic demo data',
};
function enLabel(v) { return Object.prototype.hasOwnProperty.call(EN_LABEL, v) ? EN_LABEL[v] : v; }

function mdEsc(v) { return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

// Yanıt içindeki durum sözcükleri rozet olarak gösterilir
const MD_ROZET = { 'URGENT':'b-red', 'HIGH RISK':'b-red', 'CRITICAL':'b-orange', 'RISKY':'b-yellow', 'MEDIUM RISK':'b-yellow',
                   'WATCH':'b-yellow', 'NORMAL':'b-green', 'LOW RISK':'b-green', 'EXCESS STOCK':'b-blue', 'IDLE STOCK':'b-blue' };
const MD_ROZET_RE = new RegExp('\\b(' + Object.keys(MD_ROZET).sort((a,b)=>b.length-a.length).join('|') + ')\\b', 'g');

function mdInline(ham) {
  // `kod` parçaları ayrı tutulur; geri kalanında kalın / italik / rozet uygulanır
  return mdEsc(ham).split(/(`[^`]+`)/).map(p => {
    if(p.length > 2 && p.startsWith('`') && p.endsWith('`')) return '<code>' + p.slice(1, -1) + '</code>';
    return p.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>')
            .replace(MD_ROZET_RE, (m) => `<span class="badge ${MD_ROZET[m]}">${m}</span>`);
  }).join('');
}

function mdRender(metin) {
  const satirlar = String(metin ?? '').replace(/\r/g, '').split('\n');
  const cikti = []; let paragraf = [], i = 0;
  const bosalt = () => { if(paragraf.length) { cikti.push('<p>' + paragraf.map(mdInline).join('<br>') + '</p>'); paragraf = []; } };
  const hucreler = s => { let h = s.trim().split('|').map(x => x.trim()); if(h[0] === '') h.shift(); if(h.length && h[h.length-1] === '') h.pop(); return h; };
  const ayirici = s => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(s);
  const sayisal = s => /^[\s\d.,%x×+\-−±~≈<>≤≥$€₺]*\d[\s\d.,%x×+\-−±~≈<>≤≥$€₺]*(m²|m2|d|days?|pcs)?$/i.test(s.replace(/<[^>]+>/g, ''));
  const madde = /^\s*[-*•]\s+(.*)$/, numara = /^\s*(\d+)[.)]\s+(.*)$/;

  while(i < satirlar.length) {
    const s = satirlar[i];
    if(!s.trim()) { bosalt(); i++; continue; }
    let m;
    if((m = s.match(/^\s*(#{1,6})\s+(.*?)\s*#*\s*$/))) {            // başlık
      bosalt(); const d = Math.min(m[1].length, 3) + 2;
      cikti.push(`<h${d}>${mdInline(m[2])}</h${d}>`); i++; continue;
    }
    if(/^\s*([-*_])\s*(\1\s*){2,}$/.test(s)) { bosalt(); cikti.push('<hr>'); i++; continue; }      // ---
    if(s.includes('|') && i + 1 < satirlar.length && ayirici(satirlar[i+1]) && satirlar[i+1].includes('-')) {   // tablo
      bosalt();
      const baslik = hucreler(s), govde = []; i += 2;
      while(i < satirlar.length && satirlar[i].includes('|') && satirlar[i].trim()) { govde.push(hucreler(satirlar[i])); i++; }
      const sag = baslik.map((_, k) => govde.length > 0 && govde.every(r => r[k] === undefined || r[k] === '' || sayisal(r[k])) && govde.some(r => r[k]));
      cikti.push('<div class="md-tablo"><table><thead><tr>' + baslik.map((h, k) => `<th${sag[k] ? ' class="num"' : ''}>${mdInline(h)}</th>`).join('')
        + '</tr></thead><tbody>' + govde.map(r => '<tr>' + baslik.map((_, k) => `<td${sag[k] ? ' class="num"' : ''}>${mdInline(r[k] ?? '')}</td>`).join('') + '</tr>').join('')
        + '</tbody></table></div>');
      continue;
    }
    if(madde.test(s) || numara.test(s)) {                            // liste
      bosalt();
      const sirali = numara.test(s), kalem = [];
      while(i < satirlar.length && satirlar[i].trim() && (sirali ? numara : madde).test(satirlar[i])) {
        const k = satirlar[i].match(sirali ? numara : madde);
        kalem.push(sirali ? `<li value="${k[1]}">${mdInline(k[2])}</li>` : `<li>${mdInline(k[1])}</li>`); i++;
      }
      cikti.push((sirali ? '<ol>' : '<ul>') + kalem.join('') + (sirali ? '</ol>' : '</ul>'));
      continue;
    }
    paragraf.push(s.trim()); i++;
  }
  bosalt();
  return '<div class="md">' + cikti.join('') + '</div>';
}
