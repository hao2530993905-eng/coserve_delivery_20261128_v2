import sys,json,pathlib,re,csv,statistics
sys.path.insert(0,'../sft_length_report_20261211/_support')
from analyze_sft_lengths import NativeTokenizer
t=NativeTokenizer()
rows=[]
for p in sorted(pathlib.Path('tasks').rglob('sample.jsonl')):
 d=json.loads(p.read_bytes())
 ms=d['messages']
 blocks=[]
 for m in ms:
  if m['role']=='assistant':
   a,b=m['content'].split('</think>',1)
   assert a.startswith('<think>')
   blocks.append(a[7:].strip())
   m['content']=b.lstrip('\n')
   m['reasoning_content']=blocks[-1]
 def length():
  return t.measure(ms,d['tools'])
 f=length()
 for m in ms:m.pop('reasoning_content',None)
 o=length()
 c=sum(t.count(x) for x in blocks)
 assert c==f['cot_tokens'],(c,f)
 rows.append([d['id'],p.parent.parent.name,len(blocks),o['full_tokens'],f['full_tokens'],c,f['full_tokens']-o['full_tokens']])
print(len(rows),len(set(r[0] for r in rows)))
for x in list(zip(*rows))[2:]:
 print(sum(x),statistics.mean(x),min(x),statistics.median(x),statistics.quantiles(x,n=100,method='inclusive')[94],max(x),[sum(v>k*1024 for v in x) for k in [32,64,128]])
with open('qwen4_lengths.csv','w',encoding='utf-8-sig',newline='') as h:
 w=csv.writer(h);w.writerow('task_id folder blocks without_thinking full_tokens thinking_body net_increase'.split());w.writerows(rows)
