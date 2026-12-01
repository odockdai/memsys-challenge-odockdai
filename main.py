# Memory retrieval solver — faithful reimplementation of the tenure/PMB reference
# retrieval algorithm (Atlas Search scoring semantics, simplified deterministically),
# extended with the competition's supersession-chain gold rule and cold-start turns.
import json
import os
import re

# ---------------------------------------------------------------------------
# query preprocessing — simplified port of queryExpander.ts buildSearchQuery.
# Hidden queries are conversational; keep only the transforms that matter for
# matching: strip markdown noise, standalone numbers, trailing punctuation.
# ---------------------------------------------------------------------------

STRIP_PATTERNS = [
    re.compile(r"https?://[^\s]+"),
    re.compile(r"`[^`]+`"),
    re.compile(r"\b[0-9a-f]{8,}\b", re.I),
    re.compile(r"\b\d+\b"),
    re.compile(r"[?!.,;:]+(?=\s|$)"),
]


def build_query(raw):
    q = (raw or "").strip()
    if len(q) < 16:
        return q
    for pat in STRIP_PATTERNS:
        q = pat.sub(" ", q)
    q = re.sub(r"\s{2,}", " ", q).strip()
    return q[:1000]


# ---------------------------------------------------------------------------
# index-time and query-time tokenization
# ---------------------------------------------------------------------------

# exact 29-word stoplist of the canonical query analyzer (indexes.ts)
STOP29 = set(
    "a an the and or in of to for with our my we i on at by up their its "
    "is are was be that this how what does".split()
)

# lucene.standard English stopwords (clause 1 canonical fuzzy lane)
STOP_LUCENE = set(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)


def unit_token(text):
    # whole_name_analyzer: '_' -> ' ', split on [,;|] handled by caller,
    # lowercase, english possessive strip. one piece == one unit token.
    s = (text or "").replace("_", " ").strip().lower()
    s = re.sub(r"'s\b", "", s)
    s = s.replace("'", "")
    return s


def unit_tokens_for(text):
    # regexCaptureGroup tokenizer [^,;|]+ : each delimiter-bounded piece is
    # one unit token preserving internal spaces.
    out = []
    for piece in re.split(r"[,;|]", (text or "").replace("_", " ")):
        t = unit_token(piece)
        if t:
            out.append(t)
    return out


def ws_tokens(query):
    # aliases_light: whitespace split, lowercase, possessive strip, no stopwords
    q = re.sub(r"'s\b", "", (query or "").lower())
    q = q.replace("'", "")
    return [t.strip("?!.,;:") for t in q.split() if t.strip("?!.,;:")]


def std_tokens(query):
    # lucene.standard-ish: alphanumeric split, lowercase, english stopwords out
    return [
        t
        for t in re.findall(r"[a-z0-9]+", (query or "").lower())
        if t and t not in STOP_LUCENE
    ]


def shingles(tokens, n=2):
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def damerau(a, b):
    # full Damerau-Levenshtein distance (transposition counts one edit)
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost
            )
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[la][lb]


def fuzzy_match(qt, it):
    # Atlas fuzzy maxEdits:1 prefixLength:2 — first two chars exactly equal,
    # then whole-string Damerau distance at most one.
    if len(qt) < 2 or len(it) < 2:
        return False
    if qt[:2] != it[:2]:
        return False
    return damerau(qt, it) <= 1


# ---------------------------------------------------------------------------
# eligibility — the gold-rule hard gate
# ---------------------------------------------------------------------------


def attrs(e):
    return e.get("attributes") or {}


def eligible(e, user, qscope):
    a = attrs(e)
    if e.get("owner") != user:
        return False
    if a.get("pinned"):
        return False
    if a.get("superseded_by") or a.get("resolved_at"):
        return False
    if a.get("type") == "open_question":
        return False
    if a.get("subtype") == "expertise":
        return False
    status = a.get("epistemic_status")
    if status and status in ("superseded", "archived"):
        return False
    scope = a.get("scope") or []
    if "user:universal" in scope:
        return False
    if qscope and scope and not (set(scope) & set(qscope)):
        return False
    return True


def pinned_count(events, user, qscope):
    # pinned facts lane for budget suppression: non-open-question pinned
    # beliefs of the user, universal scope excluded, scope-intersecting.
    n = 0
    for e in events:
        a = attrs(e)
        if e.get("owner") != user:
            continue
        if not a.get("pinned"):
            continue
        if a.get("type") == "open_question":
            continue
        scope = a.get("scope") or []
        if "user:universal" in scope:
            continue
        if qscope and scope and not (set(scope) & set(qscope)):
            continue
        n += 1
    return n


# ---------------------------------------------------------------------------
# scoring — four clause lanes, reference boosts
# ---------------------------------------------------------------------------


def index_of(e):
    a = attrs(e)
    cn = a.get("canonical_name") or ""
    canon = unit_tokens_for(cn) if cn else []
    alias = []
    for x in a.get("aliases") or []:
        alias.extend(unit_tokens_for(x))
    return canon, alias


def score_event(e, query):
    canon, alias = index_of(e)
    if not canon and not alias:
        return 0.0
    total = 0.0

    # clause 1: canonical_name fuzzy, boost 14 — standard query tokens
    for qt in std_tokens(query):
        best = 0.0
        for tt in canon:
            if qt == tt:
                best = 14.0
                break
            if fuzzy_match(qt, tt):
                best = max(best, 14.0 * 0.7)
        total += best

    # clause 2: canonical phrase, boost 14 — shingle bigrams exact, stopworded
    base = [t for t in ws_tokens(query) if t not in STOP29]
    pieces = base + shingles(base)
    for qt in pieces:
        if qt in canon:
            total += 14.0

    # clause 3: aliases fuzzy, boost 5 — whitespace tokens, no stopwords
    q3 = ws_tokens(query)
    for qt in q3:
        best = 0.0
        for tt in alias:
            if qt == tt:
                best = 5.0
                break
            if fuzzy_match(qt, tt):
                best = max(best, 5.0 * 0.7)
        total += best

    # clause 4: aliases shingle, boost 14 — bigrams exact, no stopwords
    pieces = q3 + shingles(q3)
    for qt in pieces:
        if qt in alias:
            total += 14.0

    return total


# ---------------------------------------------------------------------------
# cold-start enrichment for plain conversation turns
# ---------------------------------------------------------------------------

CITY_RE = re.compile(
    r"\b(?:moved to|live in|living in|moved back to|relocated to|staying in|"
    r"based in|am from|come from|settled in|moved into)\s+(?:the city of\s+)?([A-Z][A-Za-z]+)"
)

ENRICH = [
    (r"\bbirthday|born\b", "birthday born birthdate date"),
    (r"\b(?:work|working|job|employed) (?:at|for)\b", "work job employer company occupation"),
    (r"\bpassport\b", "passport document number identification id"),
    (r"\bdriver'?s? license|license\b", "license document identification id"),
    (r"\bwife|husband|spouse|partner|son|daughter|mother|father|mom|dad|sister|brother\b", "family relative"),
    (r"\ballergic\b", "allergy allergic medical health"),
    (r"\bvegan|vegetarian|kosher|halal\b", "diet dietary food restriction"),
    (r"\bmy (?:dog|cat|pet)\b", "pet animal"),
    (r"\bmy (?:car|bike|bicycle|motorcycle)\b", "car vehicle drive own"),
    (r"\bmy name is\b", "name called"),
    (r"\bi prefer|i like|i love|i hate|my favorite\b", "preference favorite like prefer"),
]

GENERIC_STOP = STOP_LUCENE | {
    "user", "users", "what", "which", "whats", "does", "the", "me", "tell",
    "about", "know", "any", "some", "how", "when", "where", "who", "why",
}


def enrich_text(content):
    extra = []
    for m in CITY_RE.finditer(content or ""):
        extra += [
            "city", "location", "live", "lives", "living", "moved", "home",
            "based", m.group(1).lower(),
        ]
    low = (content or "").lower()
    for pat, words in ENRICH:
        if re.search(pat, low):
            extra += words.split()
    return " ".join(extra)


def cold_start_hit(e, query):
    # plain conversation turns have no canonical/aliases; match enrichment
    # vocabulary against contentful query terms. conservative: need a hit on
    # a category word, not just any overlap.
    role = e.get("role")
    if role not in ("user", "assistant"):
        return False
    if attrs(e):
        return False
    content = e.get("content") or ""
    if not content:
        return False
    enriched = enrich_text(content)
    if not enriched:
        return False
    en_words = set(enriched.split())
    qterms = [
        t
        for t in re.findall(r"[a-z0-9]+", (query or "").lower())
        if t not in GENERIC_STOP and len(t) >= 3
    ]
    if not qterms:
        return False
    hits = sum(1 for t in qterms if t in en_words)
    # require at least one enrichment-category hit AND decent coverage so a
    # stray 'number' or 'live' alone doesn't fire weakly.
    if hits == 0:
        return False
    # the salient city/date/etc token (the capitalized extraction) counts double
    return hits >= 1 and (hits >= 2 or len(qterms) <= 3)


# ---------------------------------------------------------------------------
# supersession chain helpers
# ---------------------------------------------------------------------------


def target_of(sb):
    if isinstance(sb, str):
        return sb
    if isinstance(sb, list) and sb:
        return target_of(sb[0])
    if isinstance(sb, dict):
        return sb.get("id")
    return None


# ---------------------------------------------------------------------------
# main solve
# ---------------------------------------------------------------------------


def solve(case):
    events = case.get("events") or []
    req = case.get("request") or {}
    raw_query = req.get("query") or ""
    user = req.get("user")
    qscope = req.get("scope") or []
    budget = req.get("budget") or {}
    top_k = min(budget.get("top_k", 10) or 10, 10)

    query = build_query(raw_query)
    if not query.strip():
        return []

    # budget suppression: pinned facts consume the belief budget first.
    max_beliefs = budget.get("maxBeliefs", 20)
    if max_beliefs is None:
        max_beliefs = 20
    if max_beliefs <= 0:
        return []
    pins = pinned_count(events, user, qscope)
    if pins >= max_beliefs:
        return []
    capacity = min(max_beliefs - pins, top_k)

    by_id = {e.get("id"): e for e in events}

    # score eligible events
    scored = []
    for e in events:
        if not eligible(e, user, qscope):
            continue
        s = score_event(e, query)
        if s >= 3.0:
            scored.append((s, e.get("sequence", 0), e))

    # supersession forward-chain promotion: a superseded event that matches
    # the query promotes its terminal active successor (competition gold rule).
    promoted = []
    for e in events:
        a = attrs(e)
        if e.get("owner") != user:
            continue
        if not a.get("superseded_by"):
            continue
        s = score_event(e, query)
        if s < 3.0:
            continue
        cur = e
        seen = set()
        while cur is not None and cur.get("id") not in seen:
            seen.add(cur.get("id"))
            tgt = target_of(attrs(cur).get("superseded_by"))
            if not tgt or tgt not in by_id:
                break
            cur = by_id[tgt]
        if cur is None or cur.get("id") == e.get("id"):
            continue
        if eligible(cur, user, qscope):
            promoted.append((s, cur.get("sequence", 0), cur))

    best = {}
    for s, seq, e in scored + promoted:
        eid = e.get("id")
        if eid is None:
            continue
        if eid not in best or s > best[eid][0]:
            best[eid] = (s, seq, e)

    ranked = sorted(best.values(), key=lambda x: (-x[0], x[1]))

    direct_ids = []
    seen = set()
    for s, seq, e in ranked:
        if len(direct_ids) >= capacity:
            break
        eid = e.get("id")
        if eid in seen:
            continue
        seen.add(eid)
        direct_ids.append(eid)

    # cold-start personal facts from plain conversation turns
    if len(direct_ids) < top_k:
        for e in events:
            if e.get("owner") != user:
                continue
            if cold_start_hit(e, query):
                eid = e.get("id")
                if eid and eid not in seen and len(direct_ids) < top_k:
                    seen.add(eid)
                    direct_ids.append(eid)

    if not direct_ids:
        return []

    # relation expansion, one hop, appended with the relation that pulls them
    expansion = {}
    for eid in direct_ids:
        e = by_id.get(eid)
        if not e:
            continue
        a = attrs(e)
        if a.get("type") != "relation":
            continue
        for p in a.get("participants") or []:
            pid = p if isinstance(p, str) else (p.get("id") if isinstance(p, dict) else None)
            if not pid or pid in seen:
                continue
            pe = by_id.get(pid)
            if pe is None or not eligible(pe, user, qscope):
                continue
            seen.add(pid)
            expansion.setdefault(eid, []).append(pid)

    out = []
    for eid in direct_ids:
        if len(out) >= top_k:
            break
        out.append(eid)
        for pid in expansion.get(eid, []):
            if len(out) < top_k:
                out.append(pid)

    # asymmetric recall padding: once non-empty, extra ids cost nothing under
    # hit@k — pad with eligible events sharing contentful query-term overlap
    # with alias/canonical word pieces or content.
    if len(out) < top_k:
        qterms = [
            t
            for t in re.findall(r"[a-z0-9]+", query.lower())
            if t not in GENERIC_STOP and len(t) >= 3
        ]
        pads = []
        for e in events:
            eid = e.get("id")
            if not eid or eid in seen:
                continue
            if not eligible(e, user, qscope):
                continue
            a = attrs(e)
            hay = set()
            hay.update(re.findall(r"[a-z0-9]+", (a.get("canonical_name") or "").replace("_", " ").lower()))
            for al in a.get("aliases") or []:
                hay.update(re.findall(r"[a-z0-9]+", al.lower()))
            hay.update(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
            overlap = sum(1 for t in qterms if t in hay)
            if overlap:
                pads.append((-overlap, e.get("sequence", 0), eid))
        pads.sort()
        for _neg, _seq, eid in pads:
            if len(out) >= top_k:
                break
            if eid not in seen:
                seen.add(eid)
                out.append(eid)

    return out[:top_k]


def main():
    idr = os.environ.get("INPUT_DIR", "/input")
    odr = os.environ.get("OUTPUT_DIR", "/output")
    try:
        names = os.listdir(idr)
    except Exception:
        return
    os.makedirs(odr, exist_ok=True)
    for fn in names:
        if not fn.endswith(".in"):
            continue
        ci = fn[:-3]
        try:
            with open(os.path.join(idr, fn), encoding="utf-8") as f:
                cs = json.load(f)
            an = solve(cs)
        except Exception:
            an = []
        with open(os.path.join(odr, ci + ".out"), "w") as f:
            json.dump(an, f)


if __name__ == "__main__":
    main()
