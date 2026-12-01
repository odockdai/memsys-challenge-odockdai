import json, os, re, sys

def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())

def dl(a, b, cap=3):
    # damerau-levenshtein with early cap
    if abs(len(a)-len(b)) > cap: return cap+1
    if a==b: return 0
    m,n=len(a),len(b)
    if m>n: a,b,m,n=b,a,n,m
    INF=cap+1
    prev=list(range(n+1))
    for i in range(1,m+1):
        cur=[i]+[INF]*n
        ca=a[i-1]
        rowmin=INF
        for j in range(1,n+1):
            cost=0 if ca==b[j-1] else 1
            v=min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
            if i>1 and j>1 and ca==b[j-2] and a[i-2]==b[j-1]:
                v=min(v, (pp[j-2] if j>=2 else INF)+1)
            cur[j]=v
            if v<rowmin: rowmin=v
        pp=prev
        prev=cur
        if rowmin>cap: return cap+1
    return prev[n]

def fuzzy_match(q, target, cap=2):
    # is q a fuzzy match of target (or substring)?
    if not q or not target: return 0
    if q==target: return 3  # exact
    if q in target or target in q:
        # substring/prefix
        return 2
    d=dl(q,target,cap)
    if d==0: return 3
    if d==1: return 2
    if d==2 and len(target)>=6: return 1
    return 0

def eligibility(ev, user, qscope_set):
    a=ev.get('attributes') or {}
    if ev.get('owner')!=user: return False
    if a.get('pinned'): return False
    if a.get('superseded_by'): return False
    if a.get('resolved_at'): return False
    if a.get('type')=='open_question': return False
    sc=a.get('scope') or []
    if 'user:universal' in sc: return False
    ep=a.get('epistemic_status')
    if ep and ep not in ('active', None): return False
    # scope compatibility: event with no scope = every scope. Otherwise must intersect query scope.
    if qscope_set and sc:
        if not (set(sc) & qscope_set): return False
    elif qscope_set and not sc:
        pass  # no-scope event, in every scope
    elif not qscope_set:
        pass  # no scope query: no filter
    return True

def build_index(events):
    # build token doc freq over eligible corpus later; here index content/canonical/aliases tokens per event
    idx={}
    for e in events:
        a=e.get('attributes') or {}
        cn=a.get('canonical_name') or ''
        als=a.get('aliases') or []
        content=e.get('content') or ''
        # bag of terms for scoring
        terms=set(tokens(content))
        for t in tokens(cn.replace('_',' ')):
            terms.add(t)
        for al in als:
            for t in tokens(al):
                terms.add(t)
        idx[e['id']]={'e':e,'cn':cn,'aliases':als,'content':content,'terms':terms}
    return idx

def score_event(rec, qtokens, qraw_lower, counter_mode):
    e=rec['e']; a=e.get('attributes') or {}
    cn=rec['cn']; als=rec['aliases']; content=rec['content']
    cn_toks=tokens(cn.replace('_',' '))
    cl=content.lower()
    cnl=cn.lower()
    best=0.0
    hits=[]
    for qt in qtokens:
        if len(qt)<3: continue
        # canonical-name match
        if qt in cn_toks or qt==cnl.replace('_',''):
            best=max(best,5.0); hits.append(('cn',qt)); continue
        # alias exact/fuzzy
        ali_hit=0
        for al in als:
            al_toks=tokens(al)
            if qt in al_toks:
                ali_hit=max(ali_hit,3); break
            for at in al_toks:
                fm=fuzzy_match(qt,at)
                if fm>=2: ali_hit=max(ali_hit,fm); break
            if ali_hit>=3: break
        if ali_hit:
            best=max(best,float(ali_hit)+1.0); hits.append(('alias',qt)); continue
        # content token fuzzy/exact
        ct_hit=0
        for ct in rec['terms']:
            if qt==ct:
                ct_hit=max(ct_hit,3); break
            fm=fuzzy_match(qt,ct)
            if fm>=2: ct_hit=max(ct_hit,fm); 
        if ct_hit:
            best=max(best,float(ct_hit)); hits.append(('content',qt))
    # multi-token phrase boost: exact canonical or alias substring in query
    if cnl and len(cnl)>3 and cnl.replace('_',' ') in qraw_lower:
        best=max(best,6.0); hits.append(('cn_phrase',cnl))
    for al in als:
        al_l=al.lower()
        if len(al_l)>3 and al_l in qraw_lower:
            best=max(best,5.0); hits.append(('alias_phrase',al_l))
    # counter-signal: query has negation; boost events whose content mentions rejected item but is not it
    return best,hits

NEG_PAT=re.compile(r"\b(do not|don't|not|no|instead of|rather than|instead|versus|vs|without|avoid|not want)\b")

def is_counter_query(q):
    return bool(NEG_PAT.search(q.lower()))

def solve(case):
    events=case.get('events') or []
    req=case.get('request') or {}
    q=(req.get('query') or '').strip()
    user=req.get('user')
    qscope=req.get('scope') or []
    qscope_set=set(qscope)
    if not q:
        return []
    qraw_lower=q.lower()
    qtokens=tokens(q)
    # filter stop words lightly
    stop={'the','a','an','and','or','of','to','in','on','for','with','my','me','i','we','our','you','your','how','what','whats','is','are','do','does','should','would','could','can','use','using','used','tell','about','any','this','that','these','those','it','its','be','been','being','have','has','had','when','where','why','which','who','if','then','than','so','but','as','at','by','from','up','out','off','over','under','into','through','during','before','after','above','below','between','here','there','all','each','few','more','most','other','some','such','only','own','same','too','very','just','now','get','got','make','way','things','thing','stuff','really','much','many'}
    qsig=[t for t in qtokens if t not in stop and len(t)>=2]
    if not qsig:
        return []
    idx=build_index(events)
    eligible=[e for e in events if eligibility(e,user,qscope_set)]
    counter=is_counter_query(q)
    scored=[]
    for e in eligible:
        rec=idx[e['id']]
        s,hits=score_event(rec,qsig,qraw_lower,counter)
        if s>0:
            scored.append((s,e,hits))
    if not scored:
        return []
    scored.sort(key=lambda x:(-x[0], x[1].get('sequence',0)))
    # abstention: require a minimum threshold
    top=scored[0][0]
    # multi-evidence: include several if they are close to top
    out=[]
    THRESH=3.0  # minimum score to consider citation-worthy
    for s,e,h in scored:
        if s>=THRESH and len(out)<10:
            out.append(e['id'])
    # if nothing passes threshold but we have something strong-ish, still abstain
    if not out:
        return []
    # relation expansion: for any gold relation event, also include endpoint entity if present and eligible
    # detect relation events in output and pull their participants endpoints
    byid={e['id']:e for e in events}
    extra=[]
    for oid in out:
        e=byid.get(oid)
        if not e: continue
        a=e.get('attributes') or {}
        if a.get('type')=='relation':
            parts=a.get('participants') or []
            for p in parts:
                pid=p if isinstance(p,str) else (p.get('id') if isinstance(p,dict) else None)
                if pid and pid in idx and pid not in out:
                    pe=byid.get(pid)
                    if pe and eligibility(pe,user,qscope_set):
                        extra.append(pid)
    out.extend(extra[:max(0,10-len(out))])
    return out[:10]

def main():
    indir='/input'
    outdir='/output'
    try:
        names=os.listdir(indir)
    except Exception:
        return
    for fn in names:
        if not fn.endswith('.in'): continue
        case_id=fn[:-3]
        try:
            with open(os.path.join(indir,fn),'r',encoding='utf-8') as f:
                case=json.load(f)
            ans=solve(case)
        except Exception:
            ans=[]
        os.makedirs(outdir,exist_ok=True)
        with open(os.path.join(outdir,case_id+'.out'),'w',encoding='utf-8') as f:
            json.dump(ans,f)

if __name__=='__main__':
    main()
