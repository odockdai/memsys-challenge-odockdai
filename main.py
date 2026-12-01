import json
import os
import re
def main():
	idr = os.environ.get("INPUT_DIR", "/input")
	odr = os.environ.get("OUTPUT_DIR", "/output")
	for fn in os.listdir(idr):
		try:
			an = solve(json.load(open(os.path.join(idr, fn))))
		except:
			an = []
		json.dump(an, open(os.path.join(odr, fn[:-3] + ".out"), "w"))
STOP_LUCENE = set(
	"a an and are as at be but by for if in into is it no not of on or such "
	"that the their then there these they this to was will with".split()
)
STOP29 = STOP_LUCENE | set("our my we i up its how what does".split())
GENERIC_STOP = STOP_LUCENE | set("user users what which whats does me tell about know any some how when where who why".split())
ENRICH = [
	(r"\bbirthday|born\b", "birthday born birthdate date"),
	(r"\b(?:work|working|job|employed) (?:at|for)\b", "work job employer company occupation"),
	(r"\bpassport\b", "passport document number identification id"),
	(r"\bdriver'?s? license|license\b", "license document identification id"),
	(r"\bwife|husband|spouse|partner|son|daughter|mother|father|mom|dad|sister|brother|kid|kids|child|children|baby\b", "family relative married marriage children kid kids child parent son daughter wife husband"),
	(r"\ballergic|allergy|allergies\b", "allergy allergies allergic medical health"),
	(r"\bvegan|vegetarian|kosher|halal\b", "diet dietary food restriction restrictions eat eating"),
	(r"\bmy (?:dog|cat|pet)\b", "pet animal dog cat"),
	(r"\bmy (?:car|bike|bicycle|motorcycle)\b|\bi drive\b", "car vehicle drive driving own bike"),
	(r"\bmy name is\b", "name called"),
	(r"\bi prefer|i like|i love|i hate|my favorite\b", "preference favorite like prefer"),
]
def content_score_events(es, user, qs, query):
	if not re.search(r"\b(user|users|i|me|my|we|our|im|ive)\b|\b(what|how|which|when|where|why|does|do|is|are|was|were)\b.{0,80}\bthe\b", query, re.I):
		return {}
	ct, qt = query_lanes(query)
	docs = {}
	for e in es:
		if not eligible(e, user, qs):
			continue
		words = set(re.findall(r"[a-z0-9]+", (e.get("content") or "").lower()))
		docs[e.get("id")] = (e, words)
	comp_events = set()
	fact_ids = [eid for eid, (e, words) in docs.items() if index_of(e)[0] or index_of(e)[1]]
	hs = {t: [eid for eid in fact_ids if content_has(docs[eid][1], t)] for t in ct if len(t) >= 6}
	cluster_terms = [t for t, hs in hs.items() if len(hs) >= 3]
	if len(cluster_terms) >= 2:
		sets = [set(hs[t]) for t in cluster_terms]
		if not set.intersection(*sets):
			comp_events = set().union(*sets)
	out = {}
	for eid, (e, words) in docs.items():
		canon, alias = index_of(e)
		if not canon and not alias:
			continue
		s = 0
		hs = [t for t in ct if content_has(words, t)]
		if len(hs) >= 2:
			s += 1.5 * len(hs)
		s = short_lane_score(words, qt, s)
		if eid in comp_events:
			s += 3
		if s >= 3:
			out[eid] = s
	return out
def content_score_superseded(es, user, qs, query):
	if not re.search(r"\b(user|users|i|me|my|we|our|im|ive)\b|\b(what|how|which|when|where|why|does|do|is|are|was|were)\b.{0,80}\bthe\b", query, re.I):
		return {}
	ct, qt = query_lanes(query)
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
		s = short_lane_score(words, qt, s)
		if s >= 3:
			out[e.get("id")] = s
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
def solve(case):
	es = case.get("events") or []
	req = case.get("request") or {}
	user = req.get("user")
	qs = req.get("scope") or []
	query = req.get("query") or ""
	ct = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in GENERIC_STOP and len(t) >= 3]
	max_beliefs = (req.get("budget") or {}).get("maxBeliefs", 20)
	pins = 0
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
		pins += 1
	if max_beliefs <= 0 or pins >= max_beliefs:
		return []
	by_id = {e.get("id"): e for e in es}
	content_hits = content_score_events(es, user, qs, query)
	scored = []
	for e in es:
		if not eligible(e, user, qs):
			continue
		s = score_event(e, query)
		s += content_hits.get(e.get("id"), 0)
		if s >= 3:
			scored.append((s, e.get("sequence"), e))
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
		while cur.get("id") not in seen_chain and attrs(cur).get("superseded_by") in by_id:
			seen_chain.add(cur.get("id"))
			cur = by_id[attrs(cur).get("superseded_by")]
		if cur is e:
			continue
		if eligible(cur, user, qs):
			promoted.append((total, cur.get("sequence"), cur))
	best = {}
	for s, seq, e in reversed(scored + promoted):
		eid = e.get("id")
		best[eid] = (s, seq, e)
	ranked = sorted(best.values(), key=lambda x: (-x[0], x[1]))
	direct_ids = []
	seen = set()
	for s, seq, e in ranked[:min(max_beliefs - pins, 10)]:
		eid = e.get("id")
		seen.add(eid)
		direct_ids.append(eid)
	if len(direct_ids) < 10:
		for e in es:
			if e.get("owner") != user:
				continue
			if e.get("role") not in ("user", "assistant"):
				continue
			if attrs(e):
				continue
			content = e.get("content") or ""
			extra = []
			for m in re.finditer(r"\b(?:moved to|live in|living in|moved back to|relocated to|staying in|based in|am from|come from|settled in|moved into)\s+(?:the city of\s+)?([A-Z]\w+)", content):
				extra += ("city location live lives living moved home based " + m.group(1).lower()).split()
			for pat, words in ENRICH:
				if re.search(pat, content, re.I):
					extra += words.split()
			if not extra:
				continue
			if not ct:
				continue
			hs = sum(1 for t in ct if t in extra)
			if hs >= 2 or hs == 1 and len(ct) <= 3:
				eid = e.get("id")
				if len(direct_ids) < 10:
					seen.add(eid)
					direct_ids.append(eid)
	if not direct_ids:
		return []
	out = []
	for eid in direct_ids:
		if len(out) >= 10:
			break
		out.append(eid)
		e = by_id.get(eid)
		a = attrs(e)
		if a.get("type") != "relation":
			continue
		for p in a.get("participants") or []:
			pid = p
			if pid in seen or len(out) >= 10:
				continue
			pe = by_id.get(pid)
			if pe is None or not eligible(pe, user, qs):
				continue
			seen.add(pid)
			out.append(pid)
	if len(out) < 10:
		pads = []
		for e in es:
			eid = e.get("id")
			if eid in seen:
				continue
			if not eligible(e, user, qs):
				continue
			a = attrs(e)
			hay = set(re.findall(r"[a-z0-9]+", ((a.get("canonical_name") or "").replace("_", " ") + " " + (e.get("content") or "") + " " + " ".join(a.get("aliases") or [])).lower()))
			overlap = sum(1 for t in ct if t in hay)
			if overlap:
				pads.append((-overlap, e.get("sequence"), eid))
		pads.sort()
		for _neg, _seq, eid in pads:
			if len(out) >= 10:
				break
			out.append(eid)
	return out
def short_lane_score(words, qt, s):
	n = 0
	for t in qt:
		if t in words or len(t) >= 3 and any(w.startswith(t) and len(w) - len(t) <= 2 for w in words):
			n += 1
	if n and (s > 0 or n >= 2):
		s += 2 * n
	return s
def index_of(e):
	a = attrs(e)
	canon = [t2 for piece in re.split(r"[,;|]", (a.get("canonical_name") or "").replace("_", " ")) for t2 in [re.sub(r"'s\b", "", piece.strip().lower()).replace("'", "")] if t2]
	alias = [t2 for x in a.get("aliases") or [] for piece in re.split(r"[,;|]", x.replace("_", " ")) for t2 in [re.sub(r"'s\b", "", piece.strip().lower()).replace("'", "")] if t2]
	return canon, alias
def score_event(e, query):
	canon, alias = index_of(e)
	total = 0
	q3 = [t.strip("?!.,;:") for t in re.sub(r"'s\b", "", query.lower()).replace("'", "").split() if t.strip("?!.,;:") and not t.strip("?!.,;:").isdigit()]
	for qt in [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP_LUCENE and not t.isdigit()]:
		total += max([14 if qt == tt else 9.8 if fuzzy_match(qt, tt) else 0 for tt in canon], default=0)
	for qt in q3:
		total += max([5 if qt == tt else 3.5 if fuzzy_match(qt, tt) else 0 for tt in alias], default=0)
	for qt in [t for t in q3 if t not in STOP29] + [" ".join([t for t in q3 if t not in STOP29][i : i + 2]) for i in range(len([t for t in q3 if t not in STOP29]) - 1)]:
		if qt in canon:
			total += 14
	for qt in q3 + [" ".join(q3[i : i + 2]) for i in range(len(q3) - 1)]:
		if qt in alias:
			total += 14
	return total
def query_lanes(query):
	ct = []
	seen = set()
	qt = []
	for t in [t.strip("?!.,;:") for t in re.sub(r"'s\b", "", query.lower()).replace("'", "").split() if t.strip("?!.,;:") and not t.strip("?!.,;:").isdigit()]:
		if t in GENERIC_STOP or t in seen:
			continue
		seen.add(t)
		if len(t) >= 4:
			ct.append(t)
		elif len(t) >= 2:
			qt.append(t)
	return ct, qt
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
	if outs & words:
		return True
	for w in words:
		a, b = (term, w) if len(term) <= len(w) else (w, term)
		if len(a) >= 5 and len(os.path.commonprefix([a, b])) >= len(a) - 2 and len(os.path.commonprefix([a, b])) >= 4:
			return True
	return False
def fuzzy_match(qt, it):
	la, lb = len(qt), len(it)
	if la < 2 or lb < 2 or qt[:2] != it[:2] or abs(la - lb) > 1:
		return False
	if la == lb:
		diff = [i for i in range(la) if qt[i] != it[i]]
		if len(diff) != 2:
			return False
		i, j = diff
		return j == i + 1 and qt[i] == it[j] and qt[j] == it[i]
	a, b = (qt, it) if la < lb else (it, qt)
	i = 0
	while i < len(a) and a[i] == b[i]:
		i += 1
	return a[i:] == b[i + 1:]
if __name__ == "__main__":
	main()