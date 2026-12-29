import html
from pathlib import Path
from detector.core import Detector

det = Detector()
for f in sorted(Path("data/corpus").glob("*.txt")): det.add(f.stem, f.read_text())
cards = []
for f in sorted(Path("data/submissions").glob("*.txt")):
    text = f.read_text(); r = det.analyze(text)
    top = r["sources"][0]["doc_id"] if r["sources"] else "none"
    print(f"{f.stem:16} {r['overall']:3}/100  {r['verdict']:7} source: {top}")
    body, p = "", 0
    for a, b in r["spans"]:
        body += html.escape(text[p:a]) + "<mark>" + html.escape(text[a:b]) + "</mark>"; p = b
    body += html.escape(text[p:])
    name = f.stem[2:].replace("_", " ").capitalize()
    cards.append(f"<section><h2>{name}: {r['overall']}/100 ({r['verdict']})</h2><p>Closest source: {top}</p><blockquote>{body}</blockquote></section>")
Path("demo/report.html").write_text("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Plagiarism Detector results</title>
<style>body{font:16px/1.6 Georgia,serif;max-width:760px;margin:2rem auto;padding:0 1rem;background:#fff;color:#1d2733}section{border-top:1px solid #ccd;margin-top:1.5rem}blockquote{margin:0}mark{background:#ffe066}</style>
<h1>Plagiarism Detector: five test submissions</h1><p>Each was checked against three short reference texts (synthetic sample data). Highlights mark text copied word for word.</p>""" + "".join(cards), encoding="utf-8")
