// Account value chart on the hub overview. Data: GET /api/equity_history (UI/account_history.py).
// Intraday ranges are Alpaca's intraday marks; daily ranges are its end-of-day equity. The two
// bases differ, so the page never joins them and the caption names the one on screen.
// Chart times arrive as New York wall clock written as UTC seconds, so every label formats in UTC.
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const panel = $('equity-panel');
  if (!panel) return;
  const L = window.LightweightCharts;
  const RANGES = ['1D', '1W', '1M', '3M', 'YTD', 'ALL'];
  const REFRESH_MS = {intraday: 60000, daily: 600000};
  const UP = '#91ddc5', DOWN = '#f49b9b', MUTED = '#81959b', GRID = 'rgba(148,164,169,.07)';
  const read = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (_) { return fallback; } };
  const save = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* optional */ } };

  // #equity=1W links straight to a range; otherwise the last range chosen in this browser.
  const linked = (location.hash.match(/equity=(\w+)/) || [])[1]?.toUpperCase();
  const stored = read('cyno-hub-equity-range', '1D');
  let range = RANGES.includes(linked) ? linked : RANGES.includes(stored) ? stored : '1D';
  let data = null, chart = null, series = null, baseLine = null, seq = 0, timer = null;

  const num = Number.isFinite;
  const money = (n, digits = 0) => !num(n) ? '—' : (n < 0 ? '−$' : '$') + Math.abs(n).toLocaleString('en-US', {minimumFractionDigits: digits, maximumFractionDigits: digits});
  const signed = (n, digits = 2) => !num(n) ? '—' : (n > 0 ? '+' : n < 0 ? '−' : '') + '$' + Math.abs(n).toLocaleString('en-US', {minimumFractionDigits: digits, maximumFractionDigits: digits});
  const pct = (p, digits = 2) => !num(p) ? '' : (p > 0 ? '+' : p < 0 ? '−' : '') + Math.abs(p * 100).toFixed(digits) + '%';
  const tone = n => !num(n) || n === 0 ? '' : n > 0 ? 'positive' : 'negative';
  const fmt = (opts) => new Intl.DateTimeFormat('en-US', {timeZone: 'UTC', ...opts});
  const F = {
    time: fmt({hour: '2-digit', minute: '2-digit', hourCycle: 'h23'}),
    day: fmt({month: 'short', day: 'numeric'}),
    date: fmt({month: 'short', day: 'numeric', year: 'numeric'}),
    weekday: fmt({weekday: 'short', month: 'short', day: 'numeric'}),
    full: fmt({weekday: 'short', month: 'short', day: 'numeric', year: 'numeric'}),
    dayTime: fmt({weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'})
  };
  const when = (t, intraday, style) => {
    const d = new Date(t * 1000);
    if (!intraday) return style === 'short' ? F.day.format(d) : F.full.format(d);
    if (style === 'short') return (data?.range || range) === '1D' ? F.time.format(d) : F.day.format(d) + ' ' + F.time.format(d);
    return F.dayTime.format(d);
  };
  // "Now" on the same clock as the chart times: New York wall clock as UTC seconds.
  const etNow = () => {
    const p = Object.fromEntries(new Intl.DateTimeFormat('en-US', {timeZone: 'America/New_York', hourCycle: 'h23', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit'})
      .formatToParts(new Date()).map(x => [x.type, x.value]));
    return Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute, +p.second) / 1000;
  };

  function ensureChart() {
    if (chart || !L) return;
    chart = L.createChart($('equity-chart'), {
      autoSize: true,
      // Attribution is the caption's TradingView link, so the logo does not sit on the line.
      layout: {background: {type: 'solid', color: 'transparent'}, textColor: MUTED, fontFamily: 'Mono, ui-monospace, monospace', fontSize: 10, attributionLogo: false},
      grid: {vertLines: {visible: false}, horzLines: {color: GRID}},
      rightPriceScale: {borderVisible: false, scaleMargins: {top: 0.14, bottom: 0.08}},
      timeScale: {borderVisible: false, fixLeftEdge: true, fixRightEdge: true, lockVisibleTimeRangeOnResize: true},
      crosshair: {
        mode: L.CrosshairMode.Magnet,
        vertLine: {color: 'rgba(148,164,169,.35)', width: 1, style: L.LineStyle.Solid, labelVisible: false},
        horzLine: {color: 'rgba(148,164,169,.25)', width: 1, style: L.LineStyle.Dotted, labelBackgroundColor: '#172127'}
      },
      localization: {priceFormatter: v => money(v), timeFormatter: t => when(t, data?.basis === 'intraday')},
      // An overview chart: the page scrolls, the chart does not zoom under the wheel.
      handleScroll: false, handleScale: false
    });
    series = chart.addSeries(L.BaselineSeries, {
      lineWidth: 2,
      topLineColor: UP, topFillColor1: 'rgba(145,221,197,.26)', topFillColor2: 'rgba(145,221,197,.02)',
      bottomLineColor: DOWN, bottomFillColor1: 'rgba(244,155,155,.02)', bottomFillColor2: 'rgba(244,155,155,.26)',
      priceLineVisible: false, lastValueVisible: true,
      crosshairMarkerRadius: 4, crosshairMarkerBorderColor: '#0b1014', crosshairMarkerBorderWidth: 2,
      // Keep the baseline (prior close / start) on screen so its dashed line is always visible.
      autoscaleInfoProvider: original => {
        const info = original(), base = data?.baseline?.value;
        if (!info || !num(base)) return info;
        return {...info, priceRange: {minValue: Math.min(info.priceRange.minValue, base), maxValue: Math.max(info.priceRange.maxValue, base)}};
      }
    });
    chart.subscribeCrosshairMove(showTooltip);
  }

  function showTooltip(param) {
    const tip = $('equity-tooltip');
    const point = param.point && param.time !== undefined ? param.seriesData.get(series) : null;
    if (!point || !data?.baseline) { tip.hidden = true; return; }
    const diff = point.value - data.baseline.value;
    const strong = document.createElement('strong'); strong.textContent = money(point.value, 2);
    const change = document.createElement('span'); change.className = 'tt-change ' + tone(diff);
    change.textContent = signed(diff) + ' ' + pct(data.baseline.value > 0 ? diff / data.baseline.value : NaN);
    const at = document.createElement('span'); at.textContent = when(param.time, data.basis === 'intraday') + (data.basis === 'intraday' ? ' ET' : ' · end of day');
    tip.replaceChildren(strong, change, at);
    tip.hidden = false;
    const wrap = $('equity-chart').getBoundingClientRect(), width = tip.offsetWidth;
    const x = param.point.x + 16 + width > wrap.width ? param.point.x - width - 16 : param.point.x + 16;
    tip.style.left = Math.max(0, x) + 'px';
  }

  function setState(text, isError) {
    const el = $('equity-state');
    el.textContent = text || ''; el.hidden = !text; el.classList.toggle('error', !!isError);
  }

  function renderStats(d) {
    const intraday = d.basis === 'intraday';
    const stat = (id, value, note, title) => {
      const dd = $(id); dd.textContent = value; dd.title = title || '';
      if (note) { const s = document.createElement('small'); s.textContent = note; dd.append(s); }
    };
    if (!d.last) { ['equity-high', 'equity-low', 'equity-dd', 'equity-baseline'].forEach(id => stat(id, '—')); return; }
    stat('equity-high', money(d.high.value), when(d.high.t, intraday, 'short'));
    stat('equity-low', money(d.low.value), when(d.low.t, intraday, 'short'));
    const dd = d.drawdown;
    if (dd && dd.abs < 0) stat('equity-dd', signed(dd.abs, 0), pct(dd.pct, 1), 'Peak ' + when(dd.peak_t, intraday) + ' → trough ' + when(dd.trough_t, intraday) + ', on the points drawn');
    else stat('equity-dd', 'None', '', 'No fall from a prior high on the points drawn');
    $('equity-baseline-label').textContent = d.baseline.label;
    stat('equity-baseline', money(d.baseline.value));
  }

  function renderHeader(d) {
    const intraday = d.basis === 'intraday';
    $('equity-account').textContent = (d.account || '—').toUpperCase();
    $('equity-value').textContent = d.last ? money(d.last.value, 2) : '—';
    const change = $('equity-change');
    if (d.change) {
      const arrow = d.change.abs > 0 ? '▲ ' : d.change.abs < 0 ? '▼ ' : '';
      change.textContent = arrow + signed(d.change.abs) + (d.change.pct == null ? '' : ' (' + pct(d.change.pct) + ')');
      change.className = 'equity-change ' + tone(d.change.abs);
    } else { change.textContent = '—'; change.className = 'equity-change'; }
    panel.classList.toggle('down', !!d.change && d.change.abs < 0);
    let sub = 'No account history in this range';
    if (d.last) {
      const first = d.points[0][0];
      if (d.range === '1D') sub = F.weekday.format(new Date(d.last.t * 1000)) + ' · as of ' + F.time.format(new Date(d.last.t * 1000)) + ' ET · vs ' + d.baseline.label.charAt(0).toLowerCase() + d.baseline.label.slice(1);
      else if (intraday) sub = when(first, true) + ' – ' + when(d.last.t, true) + ' ET · 15-minute marks';
      else sub = F.date.format(new Date(first * 1000)) + ' – ' + F.date.format(new Date(d.last.t * 1000)) + ' · end-of-day equity';
    }
    $('equity-sub').textContent = sub;
    $('equity-live').hidden = !(intraday && d.last && etNow() - d.last.t < 20 * 60);
  }

  function renderBasis(d) {
    const parts = [];
    if (d.basis === 'intraday') {
      parts.push('Intraday marks from Alpaca, regular hours, ' + (d.timeframe === '5Min' ? '5' : '15') + '-minute points. Same basis as the account equity card.');
    } else {
      parts.push('Alpaca end-of-day equity, one point per session; a session appears after Alpaca’s nightly run.');
      const g = d.basis_gap;
      if (g && Math.abs(g.diff) > Math.max(1, 0.001 * Math.abs(g.intraday))) {
        const day = F.day.format(new Date(g.session + 'T00:00:00Z'));
        parts.push('It is a different valuation from the intraday marks: on ' + day + ' end-of-day equity was ' + money(g.daily) + ' against ' + money(g.intraday) + ' at the last intraday mark (' + signed(g.diff, 0) + ').');
      } else if (g) parts.push('Matches the last intraday mark of ' + F.day.format(new Date(g.session + 'T00:00:00Z')) + '.');
    }
    if (d.dropped?.null) parts.push(d.dropped.null + ' empty point' + (d.dropped.null === 1 ? '' : 's') + ' omitted.');
    const credit = document.createElement('a');
    credit.href = 'https://www.tradingview.com/'; credit.target = '_blank'; credit.rel = 'noopener'; credit.textContent = 'Chart by TradingView';
    $('equity-basis').replaceChildren(parts.join(' ') + ' ', credit);
  }

  function renderTable(d) {
    if (!$('equity-table-toggle').open) return;
    const intraday = d.basis === 'intraday', base = d.baseline?.value;
    const rows = d.points.slice().reverse().map(([t, v]) => {
      const tr = document.createElement('tr');
      [when(t, intraday), money(v, 2), num(base) ? signed(v - base) : '—'].forEach(text => { const td = document.createElement('td'); td.textContent = text; tr.append(td); });
      return tr;
    });
    $('equity-table').replaceChildren(...rows);
  }

  function render(d) {
    data = d;
    renderHeader(d); renderStats(d); renderBasis(d); renderTable(d);
    if (!L) { setState('Chart library unavailable; figures above are current.', true); return; }
    ensureChart();
    const intraday = d.basis === 'intraday';
    chart.applyOptions({timeScale: {timeVisible: intraday, secondsVisible: false}});
    const seen = new Map(d.points.map(([t, v]) => [t, v]));  // times must be unique and ascending
    series.setData([...seen].sort((a, b) => a[0] - b[0]).map(([time, value]) => ({time, value})));
    if (baseLine) { series.removePriceLine(baseLine); baseLine = null; }
    if (d.baseline) {
      series.applyOptions({baseValue: {type: 'price', price: d.baseline.value}});
      baseLine = series.createPriceLine({price: d.baseline.value, color: 'rgba(148,164,169,.55)', lineWidth: 1, lineStyle: L.LineStyle.Dashed, axisLabelVisible: true, title: d.range === '1D' ? 'Prior close' : 'Start'});
    }
    chart.timeScale().fitContent();
    setState(d.points.length ? '' : 'No account history in this range yet.');
  }

  async function load(next) {
    const id = ++seq; range = next;
    document.querySelectorAll('[data-range]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.range === range)));
    panel.classList.add('loading');
    if (!data) setState('Loading account history…');
    try {
      const response = await fetch('/api/equity_history?range=' + encodeURIComponent(range), {cache: 'no-store'});
      const body = await response.json().catch(() => ({}));
      if (id !== seq) return;  // a newer range was chosen while this one loaded
      if (!response.ok || !body.ok) throw new Error(body.error || 'HTTP ' + response.status);
      render(body);
    } catch (error) {
      if (id !== seq) return;
      if (data && data.range === range) {  // keep the last good render; retry on the next cycle
        renderBasis(data);
        $('equity-basis').prepend('Last refresh failed (' + error.message + '); showing data fetched ' + new Date(data.fetched_at).toLocaleTimeString('en-US', {timeZone: 'America/New_York'}) + ' ET. ');
      } else {
        data = null; series?.setData([]); $('equity-tooltip').hidden = true; $('equity-live').hidden = true;
        $('equity-value').textContent = '—'; $('equity-change').textContent = '—'; $('equity-change').className = 'equity-change';
        $('equity-sub').textContent = 'Account history unavailable'; $('equity-basis').textContent = ''; renderStats({});
        $('equity-table').replaceChildren();
        setState(error.message + ' · retrying automatically', true);
      }
    } finally {
      if (id === seq) { panel.classList.remove('loading'); schedule(); }
    }
  }

  function schedule() {
    clearTimeout(timer);
    const basis = ['1D', '1W'].includes(range) ? 'intraday' : 'daily';
    timer = setTimeout(() => { if (document.hidden) schedule(); else load(range); }, REFRESH_MS[basis]);
  }

  document.querySelectorAll('[data-range]').forEach(button => button.addEventListener('click', () => {
    if (button.dataset.range === range && data) return;
    save('cyno-hub-equity-range', button.dataset.range); load(button.dataset.range);
  }));
  $('equity-chart').addEventListener('mouseleave', () => { $('equity-tooltip').hidden = true; });
  $('equity-table-toggle').addEventListener('toggle', () => { if (data) renderTable(data); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && data) load(range); });
  load(range);
})();
