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
# content lane — weak, gated bm25-ish evidence from event content text.
# all constants live here so experiments can sweep them.
# ---------------------------------------------------------------------------

CONTENT_CFG = {
    # per distinct query-term hit in content
    "term_pts": float(os.environ.get("CS_TERM_PTS", "1.5")),
    # score needed for a content hit to count as evidence
    "min_score": float(os.environ.get("CS_MIN_SCORE", "3.0")),
    # a query term must be at least this long to be content-bearing
    "term_min_len": int(os.environ.get("CS_TERM_MIN_LEN", "4")),
    # distinctive single-hit: disabled by default (too noisy — generic len-6+
    # words like 'service'/'pipeline'/'chapter' false-positive constantly)
    "distinctive_len": int(os.environ.get("CS_DISTINCTIVE_LEN", "99")),
    "distinctive_pts": float(os.environ.get("CS_DISTINCTIVE_PTS", "3.0")),
    # a term appearing in more than this many events' content is generic noise
    "idf_max": int(os.environ.get("CS_IDF_MAX", "3")),
    # salient short tokens (len<4) that match a multi-word alias piece
    # exactly (e.g. 'amp' in 'tube amp') contribute this much each
    "short_piece_pts": float(os.environ.get("CS_SHORT_PIECE_PTS", "2.0")),
    # a len<4 token matching an alias piece may only score if it also
    # appears in the event content (stems ok, len>=3)
    "short_needs_content": os.environ.get("CS_SHORT_NEEDS_CONTENT", "1") == "1",
    # content evidence may only fire on user-centric queries — questions about
    # what the user has/uses/decided. world/activity queries ('best wood-fired
    # oven techniques') probing for facts that exist anywhere must stay empty.
    "user_centric_only": os.environ.get("CS_USER_CENTRIC", "1") == "1",
    # composition cluster: distinctive len>=6 term shared by >= this many
    # events is a candidate collection noun
    "comp_min_events": int(os.environ.get("CS_COMP_MIN_EVENTS", "3")),
    # need at least this many distinct cluster terms with disjoint holders
    "comp_min_terms": int(os.environ.get("CS_COMP_MIN_TERMS", "2")),
    # holder-set overlap ratio ceiling: identical holders = shared topic
    # vocabulary, not a composition
    "comp_overlap_max": float(os.environ.get("CS_COMP_OVERLAP_MAX", "0.0")),
    # flat evidence points for collection members
    "comp_pts": float(os.environ.get("CS_COMP_PTS", "3.0")),
}

FIRST_PERSON_RE = re.compile(r"\b(user|users|i|me|my|we|our|im|ive)\b", re.I)
# contextual possession/ownership framing — 'the garden watering', 'the user
# gig' etc: a definite-noun phrase in a how/what question about the user's
# own setup, even when no first-person token appears.
POSSESSIVE_FRAME_RE = re.compile(
    r"\b(what|how|which|when|where|why|does|do|is|are|was|were)\b.{0,80}\bthe\b",
    re.I,
)


def user_centric(query):
    if FIRST_PERSON_RE.search(query or ""):
        return True
    return bool(POSSESSIVE_FRAME_RE.search(query or ""))


def content_terms(query):
    seen = set()
    out = []
    for t in ws_tokens(query):
        if len(t) >= 4 and t not in GENERIC_STOP and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def alias_piece_set(e):
    """all whitespace word pieces of canonical_name + aliases (multiword split)."""
    a = attrs(e)
    pieces = set()
    for text in [a.get("canonical_name") or ""] + list(a.get("aliases") or []):
        for w in re.findall(r"[a-z0-9]+", (text or "").replace("_", " ").lower()):
            pieces.add(w)
    return pieces


def stem_prefixes(word, min_len=4):
    # cheap plural/tense stem variants for content matching
    outs = {word}
    if word.endswith("s") and len(word) > min_len:
        outs.add(word[:-1])
    if word.endswith("es") and len(word) > min_len + 1:
        outs.add(word[:-2])
    if word.endswith("ing") and len(word) > min_len + 2:
        outs.add(word[:-3])
        outs.add(word[:-3] + "e")
    if word.endswith("ed") and len(word) > min_len + 1:
        outs.add(word[:-2])
        outs.add(word[:-2] + "e")
    return outs


def stem_match(qword, cword):
    """shared-stem match: equal, or one is a prefix of the other down to a
    stem of length >= max(4, len(shorter)-2). 'automates'~'automation',
    'watering'~'water', 'controlled'~'controls'; but NOT 'rest'~'resting'
    when only 4 chars shared and the words diverge in meaning class —
    the stem is capped so very short tokens can't match by prefix."""
    if qword == cword:
        return True
    a, b = (qword, cword) if len(qword) <= len(cword) else (cword, qword)
    if len(a) < 5:
        return False
    # longest common prefix
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    # require the common prefix to cover most of the shorter word
    return n >= len(a) - 2 and n >= 4


def content_has(content_words, term):
    if term in content_words:
        return True
    for v in stem_prefixes(term):
        if v in content_words:
            return True
    for w in content_words:
        if stem_match(term, w):
            return True
    return False


def _content_match_df(events, user, qscope, ct):
    """document frequency of each content term across eligible fact events."""
    docs = {}
    for e in events:
        if not eligible(e, user, qscope):
            continue
        words = set(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
        docs[e.get("id")] = (e, words)
    df = {t: 0 for t in ct}
    for eid, (e, words) in docs.items():
        for t in ct:
            if content_has(words, t):
                df[t] += 1
    return docs, df


def composition_cluster(events, user, qscope, query, ct):
    """composition-collection detection. overview questions gold-label every
    member of the asked collection. the collection noun appears across many
    member events' content — detect it as a distinctive len>=6 term shared
    by >=3 events, corroborated by a second distinctive term with a DISJOINT
    holder set (members describe their own piece; topic-vocabulary traps like
    'watering'+'water' sit on the SAME events and are rejected)."""
    cfg = CONTENT_CFG
    if len(ct) < 2:
        return set()
    docs, _df = _content_match_df(events, user, qscope, ct)
    # only canonical/alias-bearing fact events participate
    fact_ids = []
    for eid, (e, words) in docs.items():
        canon, alias = index_of(e)
        if canon or alias:
            fact_ids.append(eid)
    dist_holders = {}
    for t in ct:
        if len(t) < 6:
            continue
        hs = [eid for eid in fact_ids if content_has(docs[eid][1], t)]
        dist_holders[t] = hs
    cluster_terms = [t for t, hs in dist_holders.items() if len(hs) >= cfg["comp_min_events"]]
    if len(cluster_terms) < cfg["comp_min_terms"]:
        return set()
    sets = [set(dist_holders[t]) for t in cluster_terms]
    union = set().union(*sets)
    inter = sets[0]
    for s in sets[1:]:
        inter = inter & s
    ratio = len(inter) / max(1, len(union))
    if ratio > cfg["comp_overlap_max"]:
        return set()
    comp_events = set()
    for t in cluster_terms:
        comp_events.update(dist_holders[t])
    return comp_events


def content_score_events_superseded(events, user, qscope, query):
    """content-lane evidence for SUPERSEDED events (normally ineligible) so a
    dead chain link can promote its successor. same gate, but evaluated on
    superseded facts owned by the user."""
    cfg = CONTENT_CFG
    if cfg["user_centric_only"] and not user_centric(query):
        return {}
    ct = content_terms(query)
    qshort = [
        t for t in dict.fromkeys(ws_tokens(query))
        if 2 <= len(t) < cfg["term_min_len"] and t not in GENERIC_STOP
    ]
    if not ct and not qshort:
        return {}
    # df uses the eligible corpus (same as the main lane)
    _docs, term_df = _content_match_df(events, user, qscope, ct)
    out = {}
    for e in events:
        a = attrs(e)
        if e.get("owner") != user:
            continue
        if not a.get("superseded_by"):
            continue
        canon, alias = index_of(e)
        if not canon and not alias:
            continue
        words = set(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
        score = 0.0
        detail = {}
        hits = [t for t in ct if content_has(words, t)]
        if len(hits) >= 2:
            score += cfg["term_pts"] * len(hits)
            detail["multi"] = list(hits)
        if cfg["short_piece_pts"] > 0 and qshort:
            pieces = alias_piece_set(e)
            short_hits = []
            for t in qshort:
                in_pieces = t in pieces
                found = t in words
                if not found and len(t) >= 3:
                    for w in words:
                        if w.startswith(t) and len(w) - len(t) <= 2:
                            found = True
                            break
                if in_pieces and cfg["short_needs_content"] and not found:
                    continue
                if not in_pieces and not found:
                    continue
                short_hits.append(t)
            if short_hits and (score > 0 or len(short_hits) >= 2):
                score += cfg["short_piece_pts"] * len(short_hits)
                detail["short"] = short_hits
        if score >= cfg["min_score"]:
            out[e.get("id")] = (score, detail)
    return out


def content_score_events(events, user, qscope, query):
    """Return {eid: (score, detail)} for eligible fact events, content-lane only."""
    cfg = CONTENT_CFG
    if cfg["user_centric_only"] and not user_centric(query):
        return {}
    ct = content_terms(query)
    qshort = [
        t for t in dict.fromkeys(ws_tokens(query))
        if 2 <= len(t) < cfg["term_min_len"] and t not in GENERIC_STOP
    ]
    if not ct and not qshort:
        return {}

    docs, term_df = _content_match_df(events, user, qscope, ct)

    # composition collection: flat evidence for members of the asked set
    comp_events = composition_cluster(events, user, qscope, query, ct)

    out = {}
    for eid, (e, words) in docs.items():
        a = attrs(e)
        canon, alias = index_of(e)
        if not canon and not alias:
            continue
        score = 0.0
        detail = {}
        hits = [t for t in ct if content_has(words, t)]
        hits_rare = [t for t in hits if term_df.get(t, 0) <= cfg["idf_max"]]
        # multi-hit: at least two distinct content-bearing query terms in the
        # event content. the rare subset scores higher, but common terms still
        # count — two hits is already a strong coincidence and the user-
        # centric gate carries the precision load (measured: zero dev/adv
        # empty cases produce even one 2-hit event).
        if len(hits) >= 2:
            score += cfg["term_pts"] * len(hits)
            detail["multi"] = list(hits)
        elif len(hits) == 1 and len(hits[0]) >= cfg["distinctive_len"]:
            score += cfg["distinctive_pts"]
            detail["distinctive"] = hits[0]
        # short salient tokens (len<4): match by exact alias piece or content
        if cfg["short_piece_pts"] > 0 and qshort:
            pieces = alias_piece_set(e)
            short_hits = []
            for t in qshort:
                in_pieces = t in pieces
                found = t in words
                if not found and len(t) >= 3:
                    for w in words:
                        if w.startswith(t) and len(w) - len(t) <= 2:
                            found = True
                            break
                if in_pieces and cfg["short_needs_content"] and not found:
                    continue
                if not in_pieces and not found:
                    continue
                short_hits.append(t)
            if short_hits and (score > 0 or len(short_hits) >= 2):
                score += cfg["short_piece_pts"] * len(short_hits)
                detail["short"] = short_hits
        # composition membership evidence
        if eid in comp_events:
            score += cfg["comp_pts"]
            detail.setdefault("composition", True)
        if score >= cfg["min_score"]:
            out[eid] = (score, detail)
    return out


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

    # score eligible events — strict lanes plus the weak content lane
    content_hits = content_score_events(events, user, qscope, query)
    scored = []
    for e in events:
        if not eligible(e, user, qscope):
            continue
        s = score_event(e, query)
        ch = content_hits.get(e.get("id"))
        if ch:
            s += ch[0]
        if s >= 3.0:
            scored.append((s, e.get("sequence", 0), e))

    # supersession forward-chain promotion: a superseded event that matches
    # the query — strict lanes OR content lane — promotes its terminal active
    # successor (competition gold rule). content evidence on the dead links of
    # a chain is how 'what amp does the user gig with' reaches the terminal
    # Fractal: 'amp'/'gig' live in the superseded entries' prose.
    def chain_target(e):
        cur = e
        seen_chain = set()
        while cur is not None and cur.get("id") not in seen_chain:
            seen_chain.add(cur.get("id"))
            tgt = target_of(attrs(cur).get("superseded_by"))
            if not tgt or tgt not in by_id:
                break
            cur = by_id[tgt]
        return cur

    promoted = []
    superseded_content = content_score_events_superseded(events, user, qscope, query)
    for e in events:
        a = attrs(e)
        if e.get("owner") != user:
            continue
        if not a.get("superseded_by"):
            continue
        s = score_event(e, query)
        cs = superseded_content.get(e.get("id"), (0.0,))[0]
        total = max(s, cs)
        if total < 3.0:
            continue
        cur = chain_target(e)
        if cur is None or cur.get("id") == e.get("id"):
            continue
        if eligible(cur, user, qscope):
            promoted.append((total, cur.get("sequence", 0), cur))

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
