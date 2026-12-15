"""Probe: Alpaca market-wide news (no symbol filter) volume, sources, symbols per item."""
import sys, datetime as dt, collections
sys.path.insert(0, '/home/luket/repos/CynolycusBot')
from core.API.Alpaca_API.market_data.fetch_intraday import AlpacaConfig
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest
c = AlpacaConfig.from_env(); cli = NewsClient(api_key=c.key_id, secret_key=c.secret_key)
ET = dt.timezone(dt.timedelta(hours=-5))
start = dt.datetime(2026,12,9,4,0,tzinfo=ET); end = dt.datetime(2026,12,9,20,0,tzinfo=ET)
items, token, pages = [], None, 0
while True:
    r = cli.get_news(NewsRequest(start=start, end=end, limit=None, include_content=False))
    data = r.data.get('news', []) if hasattr(r, 'data') else r.news
    items += data; pages += 1
    break
print('items', len(items), 'pages', pages)
print('sources', collections.Counter(n.source for n in items).most_common(8))
print('no-symbol items', sum(1 for n in items if not n.symbols), 'median symbols/item', sorted(len(n.symbols) for n in items)[len(items)//2] if items else None)
lag = sorted(((n.updated_at - n.created_at).total_seconds()/60) for n in items if n.updated_at)
print('updated-created minutes p50/p90', lag[len(lag)//2] if lag else None, lag[int(len(lag)*0.9)] if lag else None)
by_hour = collections.Counter(n.created_at.astimezone(ET).hour for n in items); print('by hour ET', sorted(by_hour.items()))
for n in items[:5]: print(n.created_at.astimezone(ET).strftime('%H:%M'), n.source, n.symbols[:5], n.headline[:90])
