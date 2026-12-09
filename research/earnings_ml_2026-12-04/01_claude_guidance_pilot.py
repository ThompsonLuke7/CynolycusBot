"""Reproduce the four-release Claude pilot. Uses the configured API and incurs usage charges."""

import gzip, json, os
from pathlib import Path
from html import unescape
import anthropic
from dotenv import load_dotenv
from signals.events.forward_guidance.features.guidance_language import classify_guidance
from themes.dynamic_theme.config import CLAUDE_MODEL

load_dotenv(dotenv_path=".env")
cases=[
 ('VITL','0000950170-25-104561','raised'),
 ('HON','0000773840-25-000062','mixed'),
 ('PVH','0000078239-25-000084','raised'),
 ('SMG','0001546380-18-000003','mixed'),
]
out=[]
client=anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'],timeout=90,max_retries=1)
for ticker,acc,gold in cases:
 with gzip.open(Path('Data/raw/sec_earnings_releases')/ticker/(acc+'.txt.gz'),'rt') as f:
  raw=unescape(f.read())
 raw=raw[:100000]
 prompt='''Read the earnings release. Extract full-year guidance changes per metric. Compare current to prior guidance for SAME fiscal period. Return JSON only: {"items":[{"metric":string,"direction":"raised|lowered|unchanged|unknown","old":string|null,"new":string|null,"reason":string|null,"quote":string}],"overall":"raised|lowered|mixed|unchanged|unknown"}. Quote a verbatim substring from the supplied text as evidence; choose null for unstated reasons. If some metrics increase and others decrease choose mixed. Treat narrowing to high end as raised. Ignore past actual results.\n\nRELEASE:\n'''+raw
 try:
  msg=client.messages.create(model=CLAUDE_MODEL,max_tokens=2500,messages=[{'role':'user','content':prompt}])
  text=''.join(c.text for c in msg.content if c.type=='text').strip()
  if text.startswith('```'):
   text=text.split('\n',1)[1].rsplit('```',1)[0]
  result=json.loads(text)
  for item in result['items']:
   item['quote_present']=item.get('quote','') in raw and bool(item.get('quote'))
  out.append({'ticker':ticker,'accession':acc,'reference':gold,'rule':classify_guidance(raw)[0],
              'model':msg.model,'usage':{'input_tokens':msg.usage.input_tokens,'output_tokens':msg.usage.output_tokens},
              'result':result})
  print(ticker,'reference',gold,'rule',out[-1]['rule'],'claude',result.get('overall'),'quotes',
        sum(i['quote_present'] for i in result['items']),'/',len(result['items']),flush=True)
 except Exception as exc:
  print(ticker,'API failure',type(exc).__name__,str(exc)[:180],flush=True)
  break
p=Path('research/earnings_ml_2026-12-04/claude_pilot_results_rerun.json')
with p.open('x') as f: json.dump(out,f,indent=2)
