"""Shared UI chrome for the Cynolycus dashboards.

Single source of truth for the look-and-feel that every combined-server
dashboard shares: the palette, base typography, the common component classes
(.pill / button variants / .card / .controls), and the collapsible side navigation.

Usage:
  * Static HTML pages: add ``THEME_LINK`` in ``<head>`` (after removing the
    page's inline ``:root``) and paste ``<!--CYNO_NAV-->`` at the top of
    ``<body>`` (handlers replace it with ``NAV_HTML``).
  * Python-rendered pages: embed ``THEME_LINK`` / ``NAV_HTML`` in the markup.
  * Every handler answers ``GET /static/cynolycus_theme.css`` via
    ``serve_theme_css(handler)``.
  * Pages that draw TradingView Lightweight Charts load ``CHART_LIB_SCRIPT`` (the
    vendored v5 build in UI/vendor/, no CDN) and their handler answers
    ``GET CHART_LIB_URL`` via ``serve_chart_lib(handler)``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

# Navigation groups describe modules with an order execution path in the
# combined system, including scheduled runners whose dashboards are read-only.
NAV_SECTIONS: list[tuple[str, list[tuple[str, int, str, str]]]] = [
    ("Trading", [
        ("SPY Intraday", 8765, "SP", "spy"),
        ("Swing", 8766, "SW", "swing"),
        ("HTF Swing", 8771, "HT", "htf"),
        ("Momentum", 8770, "MO", "momentum"),
        ("Dealer Positioning", 8768, "DP", "dealer"),
        ("Dealer Ranker", 8773, "DR", "dealer_ranker"),
        ("Meta Ranker", 8769, "MR", "meta"),
    ]),
    ("Research & data", [
        ("Amethyst", 8772, "AM", "amethyst"),
        ("Options Flow", 8781, "OF", "options_flow"),
        ("Intraday Structure", 8774, "IS", "intraday_structure"),
        ("Library", 8775, "LI", "library"),
        ("Trade Library", 8776, "TR", "trades"),
        ("Tradable Universe", 8777, "UN", "universe"),
        ("Swing Watchlist", 8782, "WL", "watchlist"),
        ("Personal Portfolio", 8778, "PF", "personal"),
        ("Decision Replay", 8779, "RP", "replay"),
        ("Level Replay", 8780, "LV", "levels"),
    ]),
]
NAV_PORTS: list[tuple[str, int]] = [("Hub", 8764)] + [
    (name, port) for _, items in NAV_SECTIONS for name, port, _, _ in items
]

THEME_CSS = """:root{
  color-scheme: dark;
  --bg:#0b1014; --panel:#11191e; --panel2:#172127; --panel-2:#172127;
  --text:#edf3f1; --muted:#94a4a9;
  --green:#91ddc5; --good:#91ddc5;
  --red:#f49b9b;   --bad:#f49b9b;
  --yellow:#e7c38c; --warn:#e7c38c; --gold:#e7c38c;
  --blue:#91ddc5;  --accent:#91ddc5;
  --border:#263238; --line:#263238;
  --radius:9px;
}

*{box-sizing:border-box}
body{
  margin:0; background:var(--bg); color:var(--text);
  font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  font-size:15px; line-height:1.5;
}
a{color:var(--blue);text-decoration:none}
a:hover{text-decoration:underline}

/* Shared collapsible navigation and the content offset it reserves. */
body.cyno-has-sidebar{padding-left:252px!important;font-size:15px!important;line-height:1.5!important}
body.cyno-sidebar-collapsed{padding-left:72px!important;font-size:15px!important;line-height:1.5!important}
body.cyno-has-sidebar h1{font-size:clamp(1.7rem,1.2rem + .55vw,2.25rem)!important;line-height:1.2}
body.cyno-has-sidebar h2{font-size:20px!important;line-height:1.25}
body.cyno-has-sidebar h3{font-size:17px!important;line-height:1.3}
body.cyno-has-sidebar :where(small,label,.small,.hint,.status,.sub,th,td){font-size:max(12px,1em)!important}
body.cyno-has-sidebar th,body.cyno-has-sidebar td{font-size:max(13px,1em)!important}
.cyno-nav{
  position:fixed;inset:0 auto 0 0;z-index:1000;
  display:flex;flex-direction:column;gap:8px;width:252px;
  padding:16px 12px 14px;overflow-x:hidden;overflow-y:auto;
  background:#0e1519;border-right:1px solid var(--border);
  font-size:14px;transition:width .18s ease;
}
.cyno-nav-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px}
.cyno-nav .brand{display:flex;align-items:center;gap:8px;min-width:0;color:var(--text);font-weight:700;letter-spacing:1px;font-size:16px}
.cyno-nav .brand-copy{display:block;min-width:0}
.cyno-nav .brand-label{display:block;white-space:nowrap}
.cyno-nav .brand small{display:block;margin-top:3px;color:var(--muted);font-size:10px;letter-spacing:.6px;font-weight:400}
.cyno-nav-toggle{flex:0 0 32px;width:32px;height:32px;padding:0;font-size:18px;line-height:1}
.cyno-nav-group{display:grid;gap:3px}
.cyno-nav-label{padding:10px 9px 4px;color:#7e9095;font-size:11px;font-weight:700;letter-spacing:.8px;text-transform:uppercase}
.cyno-nav a{
  display:flex;align-items:center;gap:10px;min-height:37px;
  color:var(--muted);padding:6px 9px;border-radius:6px;border:1px solid transparent;
  white-space:nowrap;
}
.cyno-nav a:hover{color:var(--text);background:var(--panel);text-decoration:none}
.cyno-nav a.active{color:var(--text);background:var(--panel2);border-color:var(--border)}
.cyno-nav .nav-symbol{display:grid;place-items:center;flex:0 0 27px;height:27px;border:1px solid #34454c;border-radius:6px;color:var(--green);font-size:10px;font-weight:700;letter-spacing:.2px}
.cyno-nav .nav-text{overflow:hidden;text-overflow:ellipsis}
.cyno-nav .nav-home .nav-symbol,.cyno-nav .nav-atlas .nav-symbol{font-size:15px}
.cyno-nav-footer{display:grid;gap:8px;margin-top:auto;padding:12px 8px 2px;border-top:1px solid var(--border);color:var(--muted)}
.cyno-nav .page-state{font-size:12px;line-height:1.35}
.cyno-nav .status-time{color:#71848a;font-size:11px;font-variant-numeric:tabular-nums}
.cyno-nav .performance-badge{color:var(--muted);font-variant-numeric:tabular-nums;font-size:12px}
.cyno-nav .live-badge{
  display:inline-flex;width:max-content;padding:3px 9px;border-radius:10px;font-weight:700;font-size:11px;
  text-transform:uppercase; letter-spacing:.4px;
  background:#0f3a1f; color:var(--green); border:1px solid #1f5a33;
}
.cyno-nav .live-badge.live{background:#3a1010; color:var(--red); border-color:#5a1f1f}
.cyno-nav .live-badge.readonly{background:#202a2f;color:var(--muted);border-color:#35434a}
body.cyno-sidebar-collapsed .cyno-nav{width:72px;padding:12px 8px}
body.cyno-sidebar-collapsed .cyno-nav .brand small,
body.cyno-sidebar-collapsed .cyno-nav .brand-copy,
body.cyno-sidebar-collapsed .cyno-nav .cyno-nav-label,
body.cyno-sidebar-collapsed .cyno-nav .nav-text,
body.cyno-sidebar-collapsed .cyno-nav .page-state,
body.cyno-sidebar-collapsed .cyno-nav .status-time,
body.cyno-sidebar-collapsed .cyno-nav .performance-badge{display:none}
body.cyno-sidebar-collapsed .cyno-nav-head{flex-direction:column}
body.cyno-sidebar-collapsed .cyno-nav a{justify-content:center;padding:5px 2px}
body.cyno-sidebar-collapsed .cyno-nav .nav-symbol{flex-basis:34px;height:34px;font-size:11px}
body.cyno-sidebar-collapsed .cyno-nav .live-badge{align-self:center;padding:3px 5px;font-size:9px}
@media(max-width:760px){
  .cyno-nav{width:72px;padding:12px 8px}
  body.cyno-has-sidebar{padding-left:72px!important;font-size:15px!important;line-height:1.5!important}
  .cyno-nav .brand-copy,.cyno-nav .cyno-nav-label,
  .cyno-nav .nav-text,.cyno-nav .page-state,.cyno-nav .status-time,
  .cyno-nav .performance-badge{display:none}
  .cyno-nav-head{flex-direction:column}
  .cyno-nav a{justify-content:center;padding:5px 2px}
  .cyno-nav .nav-symbol{flex-basis:34px;height:34px}
  .cyno-nav .live-badge{align-self:center;padding:3px 5px;font-size:9px}
  body:not(.cyno-sidebar-collapsed) .cyno-nav{width:min(252px,85vw);padding:16px 12px 14px;box-shadow:12px 0 30px #0008}
  body:not(.cyno-sidebar-collapsed) .cyno-nav-head{flex-direction:row}
  body:not(.cyno-sidebar-collapsed) .cyno-nav .brand-copy,
  body:not(.cyno-sidebar-collapsed) .cyno-nav .cyno-nav-label,
  body:not(.cyno-sidebar-collapsed) .cyno-nav .nav-text,
  body:not(.cyno-sidebar-collapsed) .cyno-nav .page-state,
  body:not(.cyno-sidebar-collapsed) .cyno-nav .status-time,
  body:not(.cyno-sidebar-collapsed) .cyno-nav .performance-badge{display:block}
  body:not(.cyno-sidebar-collapsed) .cyno-nav a{justify-content:flex-start;padding:6px 9px}
  body:not(.cyno-sidebar-collapsed) .cyno-nav .nav-symbol{flex-basis:27px;height:27px}
  body:not(.cyno-sidebar-collapsed) .cyno-nav .live-badge{align-self:flex-start;padding:3px 9px;font-size:11px}
}

/* shared components (already the swing/dealer vocabulary) */
.pill{padding:2px 8px;border-radius:10px;background:#30363d;color:var(--muted);
  font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.3px}
.pill.idle,.pill.stopped{background:#2d1010;color:var(--red)}
.pill.warming,.pill.stopping{background:#3a2d10;color:var(--yellow)}
.pill.running,.pill.ready{background:#0f3a1f;color:var(--green)}
.pill.error{background:#2d1010;color:var(--red)}
.pill.paper{background:#1f3a4a;color:var(--blue)}
.pill.live{background:#3a1010;color:var(--red)}

button,select,input[type="number"],input[type="text"]{
  background:var(--panel2);color:var(--text);border:1px solid var(--border);
  border-radius:5px;padding:6px 10px;font:inherit}
button:hover{background:#2c3340;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#102a24}
button.primary:hover{filter:brightness(1.1)}
button.danger{background:#6e1f1f;border-color:#6e1f1f}
button.danger:hover{background:#8a2929}
button:disabled{opacity:.45;cursor:not-allowed}

.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.card{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden}
.card-head{padding:8px 12px;background:var(--panel2);border-bottom:1px solid var(--border);
  color:var(--muted);font-weight:700;font-size:11px;text-transform:uppercase;letter-spacing:.4px}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.muted{color:var(--muted)}
.pos,.good{color:var(--green)} .neg,.bad{color:var(--red)}
"""

# Page URLs are relative (no leading slash) so a page works both at its own
# port's root and under a gateway prefix such as /amethyst/ (UI/gateway.py).
THEME_LINK = '<link rel="stylesheet" href="static/cynolycus_theme.css">'

# JS-driven nav. The cookie preference is shared across ports; browser
# localStorage is not, because each dashboard uses a different port origin.
# Opened on a dashboard port the links point at the other ports; served through
# the gateway (any other port, e.g. 8800 or the tunnel's 443) they are /<key>/.
_PORTS_JS = ",".join(f'["{n}",{p}]' for n, p in NAV_PORTS)
_GROUPS_JS = ",".join(
    '["' + section + '",[' + ",".join(
        '["' + name + '",' + str(port) + ',"' + symbol + '","' + key + '"]'
        for name, port, symbol, key in items
    ) + ']]'
    for section, items in NAV_SECTIONS
)
NAV_HTML = """<aside class="cyno-nav" id="cyno-nav" aria-label="Cynolycus workspace navigation"></aside>
<script>
(function(){
  var GROUPS=[__GROUPS__], PORTS=[__PORTS__], here=location.port, host=location.hostname;
  var direct=PORTS.some(function(p){return String(p[1])===here;}), seg=location.pathname.split('/')[1]||'';
  function moduleHref(key,port,rest){return (direct?'http://'+host+':'+port+'/':'/'+key+'/')+(rest||'');}
  window.cynoModuleHref=moduleHref;
  var root=direct?'http://'+host+':8764/':'/', html='<div class="cyno-nav-head">'
      +'<a class="brand" href="'+root+'" aria-label="Cynolycus overview"><span class="nav-symbol">C</span><span class="brand-copy"><span class="brand-label">CYNOLYCUS</span><small>COMBINED SERVER</small></span></a>'
      +'<button class="cyno-nav-toggle" id="cyno-nav-toggle" type="button" aria-label="Collapse navigation" aria-expanded="true" title="Collapse navigation">‹</button></div>'
      +'<a class="nav-home" href="'+root+'"><span class="nav-symbol">⌂</span><span class="nav-text">Overview</span></a>'
      +'<a class="nav-atlas" href="'+root+'architecture/"><span class="nav-symbol">◇</span><span class="nav-text">System Atlas</span></a>';
  GROUPS.forEach(function(group){
    html+='<div class="cyno-nav-label">'+group[0]+'</div><nav class="cyno-nav-group" aria-label="'+group[0]+' modules">';
    group[1].forEach(function(item){
      var active=direct?String(item[1])===here:item[3]===seg, href=moduleHref(item[3],item[1]);
      html+='<a href="'+href+'"'+(active?' class="active" aria-current="page"':'')+' title="'+item[0]+'"><span class="nav-symbol">'+item[2]+'</span><span class="nav-text">'+item[0]+'</span></a>';
    });
    html+='</nav>';
  });
  html+='<div class="cyno-nav-footer"><span class="page-state" id="cyno-page-state">Checking this page…</span>'
      +'<span class="status-time" id="cyno-status-time">Status check pending</span>'
      +'<span class="performance-badge" id="cyno-performance">P/L: checking</span>'
      +'<span class="live-badge readonly" id="cyno-live-badge">STATUS</span></div>';
  var el=document.getElementById('cyno-nav');
  if(el){el.innerHTML=html;document.body.classList.add('cyno-has-sidebar');}
  function readPreference(){var m=document.cookie.match(/(?:^|; )cyno-sidebar-collapsed=([01])/);return m?m[1]:null;}
  function applyCollapsed(value,save){
    document.body.classList.toggle('cyno-sidebar-collapsed',value);
    var button=document.getElementById('cyno-nav-toggle');
    if(button){button.textContent=value?'›':'‹';button.setAttribute('aria-expanded',String(!value));button.setAttribute('aria-label',value?'Expand navigation':'Collapse navigation');button.title=value?'Expand navigation':'Collapse navigation';}
    if(save)document.cookie='cyno-sidebar-collapsed='+(value?'1':'0')+'; Max-Age=31536000; Path=/; SameSite=Lax';
  }
  var preference=readPreference();
  applyCollapsed(preference===null?window.matchMedia('(max-width: 760px)').matches:preference==='1',false);
  document.getElementById('cyno-nav-toggle').addEventListener('click',function(){applyCollapsed(!document.body.classList.contains('cyno-sidebar-collapsed'),true);});
  // Every dashboard exposes /api/state. Keep page-scoped P/L only; this check
  // reports API reachability, not freshness of market inputs.
  function setPageState(s){
    var st=(s&&s.status&&s.status.state)||(s&&s.state)||(s&&s.loop_running?'running':(s&&s.session_alive?'running':(s&&s.running?'running':'available')));
    var page=document.getElementById('cyno-page-state'),time=document.getElementById('cyno-status-time');
    if(page)page.textContent='Page status · '+String(st||'available').replace(/_/g,' ');
    if(time)time.textContent='API checked '+new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});
    var config=(s&&s.config)||{},status=(s&&s.status)||{},badge=document.getElementById('cyno-live-badge');
    if(badge){
      var real=config.live===true||status.real_account_policy===true;
      var paper=typeof config.live==='boolean'||typeof status.real_account_policy==='boolean';
      var readOnly=config.read_only===true||config.tradeable===false;
      badge.textContent=real?'REAL MONEY':(paper?'PAPER':(readOnly?'READ ONLY':'STATUS'));
      badge.className='live-badge'+(real?' live':(readOnly?' readonly':''));
    }
    var out=(s&&s.performance)||{},account=(s&&s.account)||{},upl=out.open_unrealized_pnl;
    if(upl==null&&Array.isArray(account.positions))upl=account.positions.reduce(function(n,p){return n+(Number(p.upl)||Number(p.unrealized_pl)||0);},0);
    var perf=document.getElementById('cyno-performance');
    if(out.closed_trades){perf.textContent='P/L: $'+Number(out.tracked_pnl||0).toLocaleString(undefined,{maximumFractionDigits:0})+' · '+out.closed_trades+' closed';}
    else if(upl!=null){perf.textContent='Open P/L: $'+Number(upl).toLocaleString(undefined,{maximumFractionDigits:0});}
    else{perf.textContent='P/L: no module ledger';}
  }
  function refreshPageState(){fetch('api/state',{cache:'no-store'}).then(function(r){if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}).then(setPageState).catch(function(){var p=document.getElementById('cyno-page-state'),t=document.getElementById('cyno-status-time'),b=document.getElementById('cyno-live-badge');if(p)p.textContent='Page status · unavailable';if(t)t.textContent='Status check failed';if(b){b.textContent='API OFFLINE';b.className='live-badge live';}});}
  refreshPageState();setInterval(refreshPageState,15000);
})();
</script>""".replace("__PORTS__", _PORTS_JS).replace("__GROUPS__", _GROUPS_JS)

# TradingView Lightweight Charts v5.3.0 (Apache-2.0), the standalone browser build copied
# unchanged from the npm tarball (registry sha512 w16fu2/FteUk...; file sha256 338a625e...).
# Served locally so no page depends on a CDN at runtime. License: UI/vendor/LICENSE-lightweight-charts.txt
CHART_LIB_FILE = Path(__file__).resolve().parent / "vendor" / "lightweight-charts.standalone.production.js"
CHART_LIB_URL = "/static/lightweight-charts.js"  # the route each handler answers
CHART_LIB_SCRIPT = f'<script src="{CHART_LIB_URL.lstrip("/")}"></script>'  # relative, like THEME_LINK


@lru_cache(maxsize=1)
def _chart_lib_bytes() -> bytes:
    return CHART_LIB_FILE.read_bytes()


def serve_chart_lib(handler) -> None:
    """Answer ``GET CHART_LIB_URL`` from any BaseHTTPRequestHandler (same disconnect rule as the CSS)."""
    body = _chart_lib_bytes()
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/javascript; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "public, max-age=86400")
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True


def serve_theme_css(handler) -> None:
    """Answer ``GET /static/cynolycus_theme.css`` from any BaseHTTPRequestHandler.

    Swallows a mid-write client disconnect for the same reason every
    dashboard's own ``_send`` does: a closed tab is not a server fault, and an
    escaping traceback here would be attributed to whichever dashboard happened
    to serve the stylesheet.
    """
    body = THEME_CSS.encode("utf-8")
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/css; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        handler.close_connection = True
