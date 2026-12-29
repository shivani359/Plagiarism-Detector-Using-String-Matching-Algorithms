# Plagiarism Detector Using String Matching Algorithms

Flags copied and lightly edited text and highlights the evidence.

## How it works
1. Normalize text, keeping a map back to the original for highlighting.
2. MinHash + LSH picks candidate sources.
3. Rabin-Karp finds verbatim spans of 30+ characters. KMP is included for single-pattern search.
4. Winnowing, TF-IDF cosine and n-gram Jaccard catch light edits.
5. Score: the higher of exact coverage and a weighted blend. 25+ review, 70+ severe.

## Results (synthetic sample data)
| Submission | Score | Verdict |
|---|---|---|
| Copied | 100 | severe |
| One copied sentence | 36 | review |
| Lightly edited | 63 | review |
| Fully paraphrased | 0 | clean (missed) |
| Original | 0 | clean |

## Run
    pip install -r requirements.txt
    python demo.py          # writes demo/report.html
    pytest -q
    uvicorn app:app --reload   # http://127.0.0.1:8000

## Limitations and next steps
- Misses heavy paraphrasing; sentence embeddings would help.
- Thresholds are not validated on a labeled dataset.
- Text input only, held in memory.
- A high score means "a person should look", not proof of plagiarism. Quotes and citations are not excluded.
- The UI is a plain HTML page; a React version is a possible extension.
