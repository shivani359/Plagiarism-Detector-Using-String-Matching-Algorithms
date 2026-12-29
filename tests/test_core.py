from detector.core import Detector, kmp_search, normalize, exact_spans

def test_kmp(): assert kmp_search("abababa", "aba") == [0, 2, 4]
def test_index_map():
    s, m = normalize("Hi,  There!")
    assert s == "hi there" and len(m) == len(s) and m[3] == 5
def test_spans():
    a = "x" * 5 + " the quick brown fox jumps over the lazy dog"
    assert exact_spans(a, "the quick brown fox jumps over the lazy dog")
def test_copy_and_original():
    d = Detector(); t = "the quick brown fox jumps over the lazy dog near the river bank"
    d.add("a", t)
    assert d.analyze(t)["overall"] == 100
    assert d.analyze("completely unrelated words about cooking rice")["overall"] == 0
