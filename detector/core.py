"""Layered plagiarism detection: exact -> fingerprint -> similarity."""
import hashlib, random, re, unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def normalize(text):
    """Return (normalized_text, index_map); index_map[i] is the original position."""
    out, idx = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isalnum():
                out.append(c); idx.append(i)
            elif out and out[-1] != " ":
                out.append(" "); idx.append(i)
    if out and out[-1] == " ":
        out.pop(); idx.pop()
    return "".join(out), idx

def kmp_search(text, pat):
    if not pat: return []
    lps, j = [0] * len(pat), 0
    for i in range(1, len(pat)):
        while j and pat[i] != pat[j]: j = lps[j - 1]
        if pat[i] == pat[j]: j += 1
        lps[i] = j
    res, j = [], 0
    for i, ch in enumerate(text):
        while j and ch != pat[j]: j = lps[j - 1]
        if ch == pat[j]: j += 1
        if j == len(pat):
            res.append(i - j + 1); j = lps[j - 1]
    return res

def exact_spans(sub, ref, w=30, base=257, mod=10**9 + 7):
    """Rabin-Karp: merged [start, end) spans of sub copied from ref."""
    if len(sub) < w or len(ref) < w: return []
    top = pow(base, w - 1, mod)
    def rolling(s):
        h = 0
        for c in s[:w]: h = (h * base + ord(c)) % mod
        yield 0, h
        for i in range(w, len(s)):
            h = ((h - ord(s[i - w]) * top) * base + ord(s[i])) % mod
            yield i - w + 1, h
    table = {}
    for j, h in rolling(ref): table.setdefault(h, []).append(j)
    spans = []
    for i, h in rolling(sub):
        if any(sub[i:i + w] == ref[j:j + w] for j in table.get(h, [])):
            if spans and i <= spans[-1][1]: spans[-1][1] = i + w
            else: spans.append([i, i + w])
    return spans

def _hash(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")

def shingles(text, k):
    t = text.split()
    return [" ".join(t[i:i + k]) for i in range(len(t) - k + 1)]

def winnow(text, k=4, w=4):
    h = [_hash(s) for s in shingles(text, k)]
    if not h: return set()
    return {min(h[i:i + w]) for i in range(max(1, len(h) - w + 1))}

class MinHashLSH:
    P = (1 << 61) - 1
    def __init__(self, bands=50, rows=2, seed=42):
        r = random.Random(seed)
        self.bands, self.rows = bands, rows
        self.params = [(r.randrange(1, self.P), r.randrange(self.P)) for _ in range(bands * rows)]
        self.tables = {}
    def _keys(self, text):
        hs = [_hash(s) for s in set(shingles(text, 2))]
        if not hs: return []
        sig = [min((a * x + b) % self.P for x in hs) for a, b in self.params]
        return [(n, tuple(sig[n * self.rows:(n + 1) * self.rows])) for n in range(self.bands)]
    def add(self, doc_id, text):
        for key in self._keys(text): self.tables.setdefault(key, set()).add(doc_id)
    def query(self, text):
        return set().union(*(self.tables.get(k, set()) for k in self._keys(text)))

class Detector:
    def __init__(self):
        self.docs, self.lsh = {}, MinHashLSH()
    def add(self, doc_id, text):
        if doc_id in self.docs: raise ValueError(f"'{doc_id}' is already indexed")
        norm = normalize(text)[0]
        self.docs[doc_id] = norm
        self.lsh.add(doc_id, norm)

    def analyze(self, text, top_k=5):
        sub, idx = normalize(text)
        if not sub or not self.docs:
            return {"overall": 0, "verdict": "clean", "sources": [], "spans": []}
        fp, grams = winnow(sub), set(shingles(sub, 3))
        covered, sources = set(), []
        for did in self.lsh.query(sub):
            ref = self.docs[did]
            spans = exact_spans(sub, ref)
            chars = {i for a, b in spans for i in range(a, b)}
            exact = len(chars) / len(sub)
            win = len(fp & winnow(ref)) / max(1, len(fp))
            other = set(shingles(ref, 3))
            jac = len(grams & other) / max(1, len(grams | other))
            try:
                m = TfidfVectorizer(stop_words="english").fit_transform([sub, ref])
                tf = float(cosine_similarity(m[0], m[1])[0, 0])
            except ValueError:
                tf = 0.0
            # A verbatim copy must score high even if the source is much longer.
            score = max(exact, 0.4 * exact + 0.3 * win + 0.2 * tf + 0.1 * jac)
            covered |= chars
            sources.append({"doc_id": did, "score": round(100 * score), "exact": round(exact, 3),
                            "winnow": round(win, 3), "tfidf": round(tf, 3), "jaccard": round(jac, 3)})
        sources.sort(key=lambda s: -s["score"])
        total = len(covered) / len(sub)
        overall = max([round(100 * total)] + [s["score"] for s in sources])
        spans = []
        for i in sorted(covered):
            a, b = idx[i], idx[i] + 1
            if spans and a <= spans[-1][1] + 2: spans[-1][1] = max(spans[-1][1], b)
            else: spans.append([a, b])
        verdict = "severe" if overall >= 70 else "review" if overall >= 25 else "clean"
        return {"overall": overall, "verdict": verdict, "sources": sources[:top_k], "spans": spans}
