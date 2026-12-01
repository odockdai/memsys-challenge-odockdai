import json, os, re

def tokens(s):
    return re.findall(r"[a-z0-9]+", (s or '').lower())

def dl1(a,b):
    # true if edit distance (with transposition) <=1 and len>=4
    if a==b: return True
    la,lb=len(a),len(b)
    if abs(la-lb)>1 or min(la,lb)<4: return False
    # one insertion/deletion/substitution/transposition
    if la==lb:
        diffs=[i for i in range(la) if a[i]!=b[i]]
        if len(diffs)==1: return True
        if len(diffs)==2:
            i,j=diffs
            return j==i+1 and a[i]==b[j] and a[j]==b[i]
        return False
    # one insertion
    if la<lb: a,b,la,lb=b,a,lb,la
    i=j=0
    skipped=False
    while i<la and j<lb:
        if a[i]==b[j]: i+=1; j+=1
        elif skipped: return False
        else: skipped=True; i+=1
    return True

STOP=set('the a an and or of to in on for with my me i we our you your how what whats is are do does should would could can use using used tell about any this that these those it its be been being have has had when where why which who if then than so but as at by from up out off over under into through during before after above below between here there all each few more most other some such only own same too very just now get got make way things thing stuff really much many want know think thinking been wonder wondering like ugh ok'.split())

def eligibility(ev, user, qscope):
    a=ev.get('attributes') or {}
    if ev.get('owner')!=user: return False
    if a.get('pinned'): return False
    if a.get('superseded_by'): return False
    if a.get('resolved_at'): return False
    if a.get('type')=='open_question': return False
    sc=a.get('scope') or []
    if 'user:universal' in sc: return False
    ep=a.get('epistemic_status')
    if ep and ep!='active': return False
    if qscope and sc and not (set(sc)&set(qscope)): return False
    return True

import re as _re
CITY_RE=_re.compile(r"\b(moved to|live in|living in|moved back to|relocated to|staying in|based in|from|in) ([A-Z][a-zA-Z]+)")
def enrich_turn_content(e):
    # for plain turns, extract semantic tokens: 'I moved to Lisbon' -> tokens include 'city lisbon live moved location'
    c=e.get('content') or ''
    extra=[]
    for m2 in CITY_RE.finditer(c):
        city=m2.group(2)
        extra += ['city','location','live','moved',city.lower()]
    return ' '.join(extra)

def keyphrases(cn):
    # canonical name as phrase: language_typescript -> "language typescript", "typescript"
    if not cn: return []
    parts=cn.split('_')
    out=[' '.join(parts)]
    if len(parts)>1:
        out.append(' '.join(parts[1:]))  # drop prefix
        out.append(parts[-1])
    return [p for p in out if p]

def score_event(e, qsig, qraw, qraw_orig=''):
    a=e.get('attributes') or {}
    cn=a.get('canonical_name') or ''
    als=a.get('aliases') or []
    content=e.get('content') or ''
    if not (a.get('canonical_name')):
        enrichment=enrich_turn_content(e)
        if enrichment:
            content=(content+' '+enrichment).strip()
    cl=content.lower()
    score=0.0
    strong=0  # count of strong hits
    # canonical phrase in query
    for kp in keyphrases(cn):
        if len(kp)>=4 and kp in qraw:
            score=max(score,8.0); strong+=1
    # alias phrase in query
    for al in als:
        al_l=al.lower()
        if len(al_l)>=4 and al_l in qraw:
            score=max(score,7.0); strong+=1
    # token-level
    cn_toks=set(tokens(cn.replace('_',' ')))
    alias_toks=set()
    for al in als: alias_toks.update(tokens(al))
    content_toks=set(tokens(content))
    # uppercase acronym exact match against aliases/canonical (case-sensitive)
    if qraw_orig:
        uppers=re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b", qraw_orig)
        for u in uppers:
            ul=u.lower()
            if ul in cn_toks or ul==cn.lower().replace('_',''):
                score=max(score,7.0); strong+=1; continue
            for al in als:
                if u==al or ul==al.lower() or u in tokens(al) or ul in [t.lower() for t in tokens(al)]:
                    score=max(score,6.5); strong+=1; break
    for qt in qsig:
        if len(qt)<2: continue
        if qt in cn_toks: score=max(score,5.0); strong+=1; continue
        if qt in alias_toks: score=max(score,4.5); strong+=1; continue
        # fuzzy dl1 on alias tokens
        fz=False
        for at in alias_toks:
            if dl1(qt,at): fz=True; break
        if fz: score=max(score,3.5); strong+=1; continue
        # content exact/fuzzy
        if qt in content_toks:
            score=max(score,2.5)
            # plain turn (no canonical/aliases): exact content match counts as strong evidence
            if not cn and not als and len(qt)>=4: strong+=1
        else:
            for ct in content_toks:
                if dl1(qt,ct): score=max(score,1.8); break
    return score, strong

def solve(case):
    events=case.get('events') or []
    req=case.get('request') or {}
    q=(req.get('query') or '').strip()
    user=req.get('user')
    qscope=req.get('scope') or []
    if not q: return []
    qraw=q.lower()
    qtoks=tokens(q)
    qsig=[t for t in qtoks if t not in STOP and len(t)>=2]
    if not qsig: return []
    eligible=[e for e in events if eligibility(e,user,qscope)]
    scored=[]
    for e in eligible:
        s,strong=score_event(e,qsig,qraw,q)
        if s>0: scored.append((s,strong,e))
    if not scored: return []
    scored.sort(key=lambda x:(-x[0],-x[1],x[2].get('sequence',0)))
    # abstention: need at least one strong hit (canonical or alias match)
    if scored[0][1]==0: return []
    THRESH=2.5
    out=[]
    for s,st,e in scored:
        if s>=THRESH and len(out)<10:
            out.append(e['id'])
    if not out: return []
    byid={e['id']:e for e in events}
    # relational-intent gate: drop relation-typed events unless query signals relational interest
    REL=re.compile(r'\b(dependen|depend|dependency|graph|failure|fail|connect|link|relat|interact|affect|impact|cascade|breaks?|down)\b')
    if not REL.search(qraw):
        out=[oid for oid in out if ((byid.get(oid) or {}).get('attributes') or {}).get('type')!='relation']
        if not out: return []
    # relation expansion: include endpoint entities of relation events
    extra=[]
    for oid in list(out):
        e=byid.get(oid)
        if not e: continue
        a=e.get('attributes') or {}
        if a.get('type')=='relation':
            for p in (a.get('participants') or []):
                pid=p if isinstance(p,str) else (p.get('id') if isinstance(p,dict) else None)
                if pid and pid not in out and pid in byid and eligibility(byid[pid],user,qscope):
                    extra.append(pid)
    for x in extra:
        if len(out)<10: out.append(x)
    return out[:10]

def main():
    indir=os.environ.get('INPUT_DIR','/input')
    outdir=os.environ.get('OUTPUT_DIR','/output')
    try: names=os.listdir(indir)
    except Exception: return
    os.makedirs(outdir,exist_ok=True)
    for fn in names:
        if not fn.endswith('.in'): continue
        cid=fn[:-3]
        try:
            with open(os.path.join(indir,fn),encoding='utf-8') as f:
                case=json.load(f)
            ans=solve(case)
        except Exception:
            ans=[]
        with open(os.path.join(outdir,cid+'.out'),'w') as f:
            json.dump(ans,f)

if __name__=='__main__':
    main()
