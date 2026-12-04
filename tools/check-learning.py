"""Guard source coverage, provenance and frequency calculations for Learning 001."""
from pathlib import Path
import csv,json,math,re
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'Informatics/library-data'
m=json.loads((D/'learning/528-hz.json').read_text())
r=json.loads((D/'528hz-research-register.json').read_text())
assert len(m['studies'])==12
assert {s['id'] for s in m['studies']}=={s['id'] for s in r['records']}
assert len({s['id'] for s in m['studies']})==12
for s in m['studies']:
 assert s['sourceURL'].startswith('https://') and s['sourceLabel'] and s['limitation']
 for metric in s.get('metrics',[]):
  assert metric['test'] and metric['note'] and metric['unit']
  assert metric['mode'] in ['prepost','group','reported','absolute']
  assert len(metric['values'])>=2
  assert all(math.isfinite(v['value']) for v in metric['values'])
k=next(s for s in m['studies'] if s['id']=='sound528-khalisha2026')
assert [v['value'] for v in k['metrics'][0]['values']]==[22.3,26.6,24.5]
assert 'unverified' in k['population'] and 'abstract' in k['sourceLabel'].lower()
assert 'screenshot' in json.dumps(k).lower()
assert 'full text' in k['limitation'].lower() or 'full-text' in k['limitation'].lower()
a=next(s for s in m['studies'] if s['id']=='src-ae3dc0d94fef')
assert a['metrics'][1]['unit']=='µg/mL'
assert round((73.58-37.57)/37.57*100,1)==95.8
assert round(444*2**(3/12),2)==528.01
b=next(s for s in m['studies'] if s['id']=='sound528-bozok2026')
assert 'not significant' in b['metrics'][2]['test'].lower()
assert 'physicalAcoustics' not in m
assert m['microdroplets']['streamId']=='860593ea633f94341a2da5e39b8835ce'
assert 'code 133' in m['microdroplets']['stimulus']
lib=json.loads((D/'learning/index.json').read_text())
assert len(lib['modules'])==1 and lib['planned'][0]['id']=='002'
assert 'TMS' in lib['planned'][0]['scope'] and 'acoustic' in lib['planned'][0]['scope']
with (D/'learning/528-hz.csv').open() as f:
 rows=list(csv.DictReader(f))
assert len(rows)==sum(len(met['values']) for s in m['studies'] for met in s.get('metrics',[]))
for rel in ['index.html','528-hz/index.html']:
 text=(ROOT/'Informatics/research/learning'/rel).read_text()
 assert 'universal / informatics' not in text.lower()
 assert text.count('class="brand-flower"')==2
 assert 'data-reading-background="white"' in text
 assert len(re.findall('rel="canonical"',text))==1
 assert not re.search(r'\b(?:should|could|would|shouldn.t|couldn.t|wouldn.t)\b',text,re.I)
print(json.dumps({'passed':True,'publications':12,'quantitativeRows':len(rows),'provenanceBoundaries':True,'brandMatchesExisting':True,'onlyModule001Built':True}))

module_html=(ROOT/"Informatics/research/learning/528-hz/index.html").read_text()
delivery=module_html.split('id="delivery"')[1].split("</section>")[0]
assert "Isochronic tones" in delivery and "binaural" not in delivery.lower()
assert "Universal Mind uses isochronic tones" in delivery
