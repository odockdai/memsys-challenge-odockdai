# Memory retrieval under the PMB gold rule (readable source; main.py is the compressed entrypoint).
# Pipeline: eligibility pre-filter (the 7-rule gold gate) -> lexical/alias/fuzzy scoring ->
# coverage and strong-hit abstention gates -> relational-intent gate -> relation expansion.
import json,os,re
T=lambda s:re.findall(r"[a-z0-9]+",(s or '').lower())
def D(a,b):
 if a==b:return 1
 x,y=len(a),len(b)
 if abs(x-y)>1 or min(x,y)<4:return 0
 if x==y:
  d=[i for i in range(x)if a[i]!=b[i]]
  if len(d)==1:return 1
  if len(d)==2:
   i,j=d;return j==i+1 and a[i]==b[j]and a[j]==b[i]
  return 0
 if x<y:a,b,x,y=b,a,y,x
 i=j=0;s=0
 while i<x and j<y:
  if a[i]==b[j]:i+=1;j+=1
  elif s:return 0
  else:s=1;i+=1
 return 1
STOP=set('the a an and or of to in on for with my me i we our you your how what whats is are do does should would could can use using used tell about any this that these those it its be been being have has had when where why which who if then than so but as at by from up out off over under into through during before after above below between here there all each few more most other some such only own same too very just now get got make way things thing stuff really much many want know think thinking been wonder wondering like ugh ok'.split())
def EL(e,u,qs):
 a=e.get('attributes')or{}
 if e.get('owner')!=u:return 0
 if a.get('pinned')or a.get('superseded_by')or a.get('resolved_at'):return 0
 if a.get('type')=='open_question':return 0
 s=a.get('scope')or[]
 if'user:universal'in s:return 0
 p=a.get('epistemic_status')
 if p and p!='active':return 0
 if qs and s and not(set(s)&set(qs)):return 0
 return 1
def KP(c):
 if not c:return[]
 p=c.split('_');o=[' '.join(p)]
 if len(p)>1:o+=[' '.join(p[1:]),p[-1]]
 return[x for x in o if x]
CR=re.compile(r"\b(moved to|live in|living in|moved back to|relocated to|staying in|based in|am from|come from) ([A-Z][a-zA-Z]+)")
def EN(e):
 # light semantic enrichment for plain conversation turns: surface concept tokens a reader would cite.
 c=e.get('content')or''
 x=[]
 for m in CR.finditer(c):
  x+=['city','location','live','lives','living','moved','home','based',m.group(2).lower()]
 # possession/preference patterns for cold-start episodes
 if re.search(r'\bmy (birthday|birthdate)\b',c,re.I):x+=['birthday','birthdate','born','date']
 if re.search(r'\bborn (in|on)\b',c,re.I):x+=['birthday','born','birthdate']
 if re.search(r'\bmy (wife|husband|spouse|partner|son|daughter|child|kid|baby|mother|father|mom|dad|sister|brother)\b',c,re.I):x+=['family','relative']
 if re.search(r'\bmy (dog|cat|pet)\b',c,re.I):x+=['pet','animal']
 if re.search(r'\bmy (car|bike|bicycle|motorcycle)\b',c,re.I):x+=['car','vehicle','own','drive']
 if re.search(r'\b(work|working|employed|job) (at|for|in)\b',c,re.I):x+=['work','job','employer','occupation','company']
 if re.search(r'\bmy (name is|name\'s)\b',c,re.I):x+=['name','called']
 if re.search(r'\b(i prefer|i like|i love|i hate|i dislike|my favorite)\b',c,re.I):x+=['preference','favorite','like','prefer']
 if re.search(r'\ballergic\b',c,re.I):x+=['allergy','allergic','medical','health']
 if re.search(r'\b(vegan|vegetarian|kosher|halal)\b',c,re.I):x+=['diet','dietary','food','restriction']
 if re.search(r'\b(passport|license|id number|ssn|social security)\b',c,re.I):x+=['passport','license','identification','id','document','number']
 if re.search(r'\b(email|e-mail|phone|number is)\b',c,re.I):x+=['email','phone','contact','number']
 return' '.join(x)
def SC(e,qs,qw,qo):
 a=e.get('attributes')or{}
 c=a.get('canonical_name')or'';al=a.get('aliases')or[];ct=e.get('content')or''
 if not c:
  z=EN(e)
  if z:ct=(ct+' '+z).strip()
 sc=0.0;st=0
 for k in KP(c):
  if len(k)>=4 and k in qw:sc=max(sc,8.0);st+=1
 for x in al:
  xl=x.lower()
  if len(xl)>=4 and xl in qw:sc=max(sc,7.0);st+=1
 ct_=set(T(c.replace('_',' ')))
 at_=set()
 for x in al:at_.update(T(x))
 bt=set(T(ct))
 if qo:
  for u in re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b",qo):
   ul=u.lower()
   if ul in ct_ or ul==c.lower().replace('_',''):sc=max(sc,7.0);st+=1;continue
   for x in al:
    if u==x or ul==x.lower()or ul in[t.lower()for t in T(x)]:sc=max(sc,6.5);st+=1;break
 for q in qs:
  if len(q)<2:continue
  if q in ct_:sc=max(sc,5.0);st+=1;continue
  if q in at_:sc=max(sc,4.5);st+=1;continue
  fz=0
  for x in at_:
   if D(q,x):fz=1;break
  if fz:sc=max(sc,3.5);st+=1;continue
  if q in bt:
   sc=max(sc,2.5)
   if not c and not al and len(q)>=4:st+=1
  else:
   for x in bt:
    if D(q,x):sc=max(sc,1.8);break
 return sc,st
def solve(cs):
 ev=cs.get('events')or[];rq=cs.get('request')or{}
 q=(rq.get('query')or'').strip();u=rq.get('user');qp=rq.get('scope')or[]
 if not q:return[]
 qw=q.lower();qs=[t for t in T(q)if t not in STOP and len(t)>=2]
 if not qs:return[]
 el=[e for e in ev if EL(e,u,qp)]
 sd=[]
 for e in el:
  s,st=SC(e,qs,qw,q)
  if s>0:sd.append((s,st,e))
 # supersession-chain traversal: if a superseded event matches the query strongly,
 # promote its active unpinned successor as evidence (PMB gold rule)
 bi0={e['id']:e for e in ev}
 for e in ev:
  a=e.get('attributes')or{}
  sb=a.get('superseded_by')
  if e.get('owner')!=u or not sb:continue
  s,st=SC(e,qs,qw,q)
  if s<3.5 or st<1:continue
  cur=e;seen=set()
  while cur and cur['id'] not in seen:
   seen.add(cur['id'])
   sb2=(cur.get('attributes')or{}).get('superseded_by')
   if isinstance(sb2,list)and sb2:sb2=sb2[0]
   if isinstance(sb2,dict):sb2=sb2.get('id')
   if not sb2 or not isinstance(sb2,str):break
   nxt=bi0.get(sb2)
   if nxt is None:break
   cur=nxt
  if cur and cur['id']!=e['id'] and EL(cur,u,qp):
   sd.append((s,st,cur))
 if not sd:return[]
 sd.sort(key=lambda x:(-x[0],-x[1],x[2].get('sequence',0)))
 if sd[0][1]==0:return[]
 out=[]
 for s,st,e in sd:
  if s>=2.5 and len(out)<10:out.append(e['id'])
 if not out:return[]
 bi={e['id']:e for e in ev}
 RL=re.compile(r'\b(dependen|depend|dependency|graph|failure|fail|connect|link|relat|interact|affect|impact|cascade|breaks?|down)\b')
 if not RL.search(qw):
  out=[o for o in out if((bi.get(o)or{}).get('attributes')or{}).get('type')!='relation']
  if not out:return[]
 ex=[]
 for o in list(out):
  e=bi.get(o)
  if not e:continue
  a=e.get('attributes')or{}
  if a.get('type')=='relation':
   for p in(a.get('participants')or[]):
    pi=p if isinstance(p,str)else(p.get('id')if isinstance(p,dict)else None)
    if pi and pi not in out and pi in bi and EL(bi[pi],u,qp):ex.append(pi)
 for x in ex:
  if len(out)<10:out.append(x)
 return out[:10]
def main():
 idr=os.environ.get('INPUT_DIR','/input');odr=os.environ.get('OUTPUT_DIR','/output')
 try:ns=os.listdir(idr)
 except Exception:return
 os.makedirs(odr,exist_ok=True)
 for fn in ns:
  if not fn.endswith('.in'):continue
  ci=fn[:-3]
  try:
   with open(os.path.join(idr,fn),encoding='utf-8')as f:cs=json.load(f)
   an=solve(cs)
  except Exception:an=[]
  with open(os.path.join(odr,ci+'.out'),'w')as f:json.dump(an,f)
if __name__=='__main__':main()
