import json
import os
import re

STOP_LUCENE = set(
	"a an and are as at be but by for if in into is it no not of on or such "
	"that the their then there these they this to was will with".split()
)


STOP29 = set(
	"a an the and or in of to for with our my we i on at by up their its "
	"is are was be that this how what does".split()
)

STRIP = re.compile(r"https?://[^\s]+|`[^`]+`|\b[0-9a-f]{8,}\b|\b\d+\b|[?!.,;:]+(?=\s|$)", re.I)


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

FIRST_PERSON_RE = re.compile(r"\b(user|users|i|me|my|we|our|im|ive)\b", re.I)
POSSESSIVE_FRAME_RE = re.compile(
	r"\b(what|how|which|when|where|why|does|do|is|are|was|were)\b.{0,80}\bthe\b",
	re.I,
)



GENERIC_STOP = STOP_LUCENE | {
	"user", "users", "what", "which", "whats", "does", "me", "tell",
	"about", "know", "any", "some", "how", "when", "where", "who", "why",
}


def main():
	idr = os.environ.get("INPUT_DIR", "/input")
	odr = os.environ.get("OUTPUT_DIR", "/output")
	os.makedirs(odr, exist_ok=True)
	for fn in os.listdir(idr):
		if not fn.endswith(".in"):
			continue
		try:
			with open(os.path.join(idr, fn), encoding="utf-8") as f:
				an = solve(json.load(f))
		except Exception:
			an = []
		with open(os.path.join(odr, fn[:-3] + ".out"), "w") as f:
			json.dump(an, f)


def shingles(tokens):
	return [" ".join(tokens[i : i + 2]) for i in range(len(tokens) - 1)]


def damerau(a, b):
	if a == b:
		return 0
	la, lb = len(a), len(b)
	if abs(la - lb) > 1:
		return 3
	if la == lb:
		diff = [i for i in range(la) if a[i] != b[i]]
		if len(diff) == 1:
			return 1
		if len(diff) == 2:
			i, j = diff
			if j == i + 1 and a[i] == b[j] and a[j] == b[i]:
				return 1
		return 3
	if la > lb:
		a, b = b, a
		la, lb = lb, la
	i = 0
	while i < la and a[i] == b[i]:
		i += 1
	if i == la:
		return 1
	if a[i:] == b[i + 1:]:
		return 1
	return 3


def target_of(sb):
	if isinstance(sb, str):
		return sb
	if isinstance(sb, list) and sb:
		return target_of(sb[0])
	if isinstance(sb, dict):
		return sb.get("id")
	return None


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


def unit_tokens_for(text):
	out = []
	for piece in re.split(r"[,;|]", (text or "").replace("_", " ")):
		t = re.sub(r"'s\b", "", piece.strip().lower()).replace("'", "")
		if t:
			out.append(t)
	return out


def eligible(e, user, qs):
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
	if a.get("epistemic_status") in ("superseded", "archived"):
		return False
	scope = a.get("scope") or []
	if "user:universal" in scope:
		return False
	if qs and scope and not (set(scope) & set(qs)):
		return False
	return True


def pinned_count(es, user, qs):
	n = 0
	for e in es:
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
		if qs and scope and not (set(scope) & set(qs)):
			continue
		n += 1
	return n


def alias_piece_set(e):
	a = attrs(e)
	pieces = set()
	for text in [a.get("canonical_name") or ""] + list(a.get("aliases") or []):
		for w in re.findall(r"[a-z0-9]+", (text or "").replace("_", " ").lower()):
			pieces.add(w)
	return pieces


def score_event(e, query):
	canon, alias = index_of(e)
	if not canon and not alias:
		return 0
	total = 0
	for qt in [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP_LUCENE]:
		total += max([14 if qt == tt else 9.8 if fuzzy_match(qt, tt) else 0 for tt in canon] or [0])
	q3 = ws_tokens(query)
	for qt in [t for t in q3 if t not in STOP29] + shingles([t for t in q3 if t not in STOP29]):
		if qt in canon:
			total += 14
	for qt in q3:
		total += max([5 if qt == tt else 3.5 if fuzzy_match(qt, tt) else 0 for tt in alias] or [0])
	for qt in q3 + shingles(q3):
		if qt in alias:
			total += 14
	return total


def fuzzy_match(qt, it):
	if len(qt) < 2 or len(it) < 2 or qt[:2] != it[:2]:
		return False
	if damerau(qt, it) > 1:
		return False
	if len(qt) != len(it):
		return True
	diffs = [i for i in range(len(qt)) if qt[i] != it[i]]
	if len(diffs) == 1:
		return False
	return True


def query_lanes(query):
	ct = content_terms(query)
	seen = set()
	qt = []
	for t in ws_tokens(query):
		if 2 <= len(t) < 4 and t not in GENERIC_STOP and t not in seen:
			seen.add(t)
			qt.append(t)
	return ct, qt


def build_query(raw):
	q = raw.strip()
	if len(q) < 16:
		return q
	q = STRIP.sub(" ", q)
	q = re.sub(r"\s{2,}", " ", q).strip()
	return q[:1000]


def user_centric(query):
	return bool(FIRST_PERSON_RE.search(query) or POSSESSIVE_FRAME_RE.search(query))


def stem_match(a, b):
	if a == b:
		return True
	a, b = (a, b) if len(a) <= len(b) else (b, a)
	if len(a) < 5:
		return False
	n = len(os.path.commonprefix([a, b]))
	return n >= len(a) - 2 and n >= 4


def ws_tokens(query):
	q = re.sub(r"'s\b", "", query.lower()).replace("'", "")
	return [t.strip("?!.,;:") for t in q.split() if t.strip("?!.,;:")]


def content_score_superseded(es, user, qs, query):
	if not user_centric(query):
		return {}
	ct, qt = query_lanes(query)
	if not ct and not qt:
		return {}
	out = {}
	for e in es:
		a = attrs(e)
		if e.get("owner") != user:
			continue
		if not a.get("superseded_by"):
			continue
		canon, alias = index_of(e)
		if not canon and not alias:
			continue
		words = set(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
		s = 0
		hs = [t for t in ct if content_has(words, t)]
		if len(hs) >= 2:
			s += 1.5 * len(hs)
		if qt:
			s = short_lane_score(e, words, qt, s)
		if s >= 3:
			out[e.get("id")] = s
	return out


def content_score_events(es, user, qs, query):
	if not user_centric(query):
		return {}
	ct, qt = query_lanes(query)
	if not ct and not qt:
		return {}
	docs = content_docs(es, user, qs)
	comp_events = composition_cluster(docs, ct)
	out = {}
	for eid, (e, words) in docs.items():
		canon, alias = index_of(e)
		if not canon and not alias:
			continue
		s = 0
		hs = [t for t in ct if content_has(words, t)]
		if len(hs) >= 2:
			s += 1.5 * len(hs)
		if qt:
			s = short_lane_score(e, words, qt, s)
		if eid in comp_events:
			s += 3
		if s >= 3:
			out[eid] = s
	return out


def content_terms(query):
	seen = set()
	out = []
	for t in ws_tokens(query):
		if len(t) >= 4 and t not in GENERIC_STOP and t not in seen:
			seen.add(t)
			out.append(t)
	return out


def content_docs(es, user, qs):
	docs = {}
	for e in es:
		if not eligible(e, user, qs):
			continue
		words = set(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
		docs[e.get("id")] = (e, words)
	return docs


def index_of(e):
	a = attrs(e)
	cn = a.get("canonical_name") or ""
	canon = unit_tokens_for(cn) if cn else []
	alias = []
	for x in a.get("aliases") or []:
		alias.extend(unit_tokens_for(x))
	return canon, alias


def attrs(e):
	return e.get("attributes") or {}


def content_has(words, term):
	outs = {term}
	if term.endswith("s") and len(term) > 4:
		outs.add(term[:-1])
	if term.endswith("es") and len(term) > 5:
		outs.add(term[:-2])
	if term.endswith("ing") and len(term) > 6:
		outs.add(term[:-3])
		outs.add(term[:-3] + "e")
	if term.endswith("ed") and len(term) > 5:
		outs.add(term[:-2])
		outs.add(term[:-2] + "e")
	for v in outs:
		if v in words:
			return True
	for w in words:
		if stem_match(term, w):
			return True
	return False


def short_lane_score(e, words, qt, s):
	pieces = alias_piece_set(e)
	short_hits = []
	for t in qt:
		in_pieces = t in pieces
		found = t in words
		if not found and len(t) >= 3:
			for w in words:
				if w.startswith(t) and len(w) - len(t) <= 2:
					found = True
					break
		if not found:
			continue
		short_hits.append(t)
	if short_hits and (s > 0 or len(short_hits) >= 2):
		s += 2 * len(short_hits)
	return s


def cold_start_hit(e, query):
	if e.get("role") not in ("user", "assistant"):
		return False
	if attrs(e):
		return False
	enriched = enrich_text(e.get("content") or "")
	if not enriched:
		return False
	ct = [
		t
		for t in re.findall(r"[a-z0-9]+", query.lower())
		if t not in GENERIC_STOP and len(t) >= 3
	]
	if not ct:
		return False
	hs = sum(1 for t in ct if t in set(enriched.split()))
	return hs >= 2 or hs == 1 and len(ct) <= 3


def composition_cluster(docs, ct):
	if len(ct) < 2:
		return set()
	fact_ids = []
	for eid, (e, words) in docs.items():
		canon, alias = index_of(e)
		if canon or alias:
			fact_ids.append(eid)
	hs = {}
	for t in ct:
		if len(t) < 6:
			continue
		hs[t] = [eid for eid in fact_ids if content_has(docs[eid][1], t)]
	cluster_terms = [t for t, hs in hs.items() if len(hs) >= 3]
	if len(cluster_terms) < 2:
		return set()
	sets = [set(hs[t]) for t in cluster_terms]
	inter = sets[0]
	for s in sets[1:]:
		inter = inter & s
	if inter:
		return set()
	return set().union(*sets)


def solve(case):
	es = case.get("events") or []
	req = case.get("request") or {}
	user = req.get("user")
	qs = req.get("scope") or []
	budget = req.get("budget") or {}
	top_k = 10
	query = build_query(req.get("query") or "")
	if not query.strip():
		return []
	max_beliefs = budget.get("maxBeliefs", 20)
	if max_beliefs is None:
		max_beliefs = 20
	if max_beliefs <= 0:
		return []
	pins = pinned_count(es, user, qs)
	if pins >= max_beliefs:
		return []
	capacity = min(max_beliefs - pins, top_k)
	by_id = {e.get("id"): e for e in es}
	content_hits = content_score_events(es, user, qs, query)
	scored = []
	for e in es:
		if not eligible(e, user, qs):
			continue
		s = score_event(e, query)
		s += content_hits.get(e.get("id"), 0)
		if s >= 3:
			scored.append((s, e.get("sequence", 0), e))
	promoted = []
	superseded_content = content_score_superseded(es, user, qs, query)
	for e in es:
		a = attrs(e)
		if e.get("owner") != user:
			continue
		if not a.get("superseded_by"):
			continue
		s = score_event(e, query)
		total = max(s, superseded_content.get(e.get("id"), 0))
		if total < 3:
			continue
		cur = e
		seen_chain = set()
		while cur.get("id") not in seen_chain:
			seen_chain.add(cur.get("id"))
			tgt = target_of(attrs(cur).get("superseded_by"))
			if tgt not in by_id:
				break
			cur = by_id[tgt]
		if cur.get("id") == e.get("id"):
			continue
		if eligible(cur, user, qs):
			promoted.append((total, cur.get("sequence", 0), cur))
	best = {}
	for s, seq, e in reversed(scored + promoted):
		eid = e.get("id")
		if eid is not None:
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
	if len(direct_ids) < top_k:
		for e in es:
			if e.get("owner") != user:
				continue
			if cold_start_hit(e, query):
				eid = e.get("id")
				if eid not in seen and len(direct_ids) < top_k:
					seen.add(eid)
					direct_ids.append(eid)
	if not direct_ids:
		return []
	expansion = {}
	for eid in direct_ids:
		e = by_id.get(eid)
		a = attrs(e)
		if a.get("type") != "relation":
			continue
		for p in a.get("participants") or []:
			pid = p if isinstance(p, str) else (p.get("id") if isinstance(p, dict) else None)
			if pid in seen:
				continue
			pe = by_id.get(pid)
			if pe is None or not eligible(pe, user, qs):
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
	if len(out) < top_k:
		ct = [
			t
			for t in re.findall(r"[a-z0-9]+", query.lower())
			if t not in GENERIC_STOP and len(t) >= 3
		]
		pads = []
		for e in es:
			eid = e.get("id")
			if eid in seen:
				continue
			if not eligible(e, user, qs):
				continue
			a = attrs(e)
			hay = set()
			hay.update(re.findall(r"[a-z0-9]+", (a.get("canonical_name") or "").replace("_", " ").lower()))
			for al in a.get("aliases") or []:
				hay.update(re.findall(r"[a-z0-9]+", al.lower()))
			hay.update(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
			overlap = sum(1 for t in ct if t in hay)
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


if __name__ == "__main__":
	main()



