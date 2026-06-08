"""
Upstream stakeholder extraction for Book-Crossing using Open Library dumps.

Pass 1 — editions dump: ISBN → work key  (+ edition-level subjects as fallback)
Pass 2 — works dump:    work key → subjects  (primary source)

For each book the first three subjects are stored as-is (order preserved,
no alphabetical reordering).  Output columns:
  isbn, subject_1, subject_2, subject_3, upstream_source

upstream_source ∈ { work_subjects, edition_subjects, none }
"""

import gzip
import json
import os
from collections import Counter

import pandas as pd

DATA_DIR       = os.path.dirname(os.path.abspath(__file__))
BOOKS_CSV      = os.path.join(DATA_DIR, "filtered_books.csv")
OUTPUT_CSV     = os.path.join(DATA_DIR, "upstream_entities.csv")
EDITIONS_DUMP  = os.path.join(DATA_DIR, "ol_dump_editions_latest.txt.gz")
WORKS_DUMP     = os.path.join(DATA_DIR, "ol_dump_works_latest.txt.gz")


# ── helpers ───────────────────────────────────────────────────────────────────

def extract_subjects(doc: dict, n: int = 3) -> list:
    """Return up to n subjects from an OL record, in original order."""
    raw = doc.get("subjects", []) or []
    subjects = []
    for s in raw:
        if isinstance(s, str):
            subjects.append(s.strip())
        elif isinstance(s, dict):
            # Works occasionally store subjects as {"key": "/subjects/..."} refs
            name = s.get("name") or s.get("key", "").split("/")[-1].replace("_", " ")
            if name:
                subjects.append(name.strip())
        if len(subjects) == n:
            break
    return subjects


def isbn_list(doc: dict) -> list:
    out = []
    for field in ("isbn_10", "isbn_13"):
        val = doc.get(field)
        if isinstance(val, list):
            out.extend(str(v).strip() for v in val)
        elif isinstance(val, str):
            out.append(val.strip())
    return out


def work_key(doc: dict) -> str | None:
    works = doc.get("works")
    if isinstance(works, list) and works:
        k = works[0].get("key", "")
        return k if k else None
    return None


def scan_dump(path: str, label: str, handler):
    """Stream a gzipped OL dump, calling handler(doc) per /type/edition or /type/work line."""
    print(f"Scanning {label} …", flush=True)
    line_count = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line_count += 1
            if line_count % 1_000_000 == 0:
                print(f"  {line_count / 1e6:.0f}M lines …", flush=True)
            parts = line.split("\t", 4)
            if len(parts) < 5:
                continue
            try:
                doc = json.loads(parts[4])
            except json.JSONDecodeError:
                continue
            done = handler(doc)
            if done:
                print(f"  All targets matched — stopping early.")
                break
    print(f"  Done. {line_count:,} lines read.")


# ── load books ────────────────────────────────────────────────────────────────

books = pd.read_csv(BOOKS_CSV)
books["ISBN"] = books["ISBN"].astype(str).str.strip()
target_isbns = set(books["ISBN"])
print(f"Target ISBNs: {len(target_isbns):,}")

isbn_to_work    = {}   
isbn_to_edsub   = {}   
needed_works    = set()

def handle_edition(doc):
    isbns = isbn_list(doc)
    hits  = target_isbns.intersection(isbns)
    if not hits:
        return False

    wk   = work_key(doc)
    subs = extract_subjects(doc)

    for isbn in hits:
        if isbn not in isbn_to_work:
            if wk:
                isbn_to_work[isbn] = wk
                needed_works.add(wk)
            if subs and isbn not in isbn_to_edsub:
                isbn_to_edsub[isbn] = subs

    remaining = target_isbns - set(isbn_to_work) - set(isbn_to_edsub)
    return len(remaining) == 0

scan_dump(EDITIONS_DUMP, "editions dump", handle_edition)
print(f"  ISBNs with work key      : {len(isbn_to_work):,}")
print(f"  ISBNs with edition subs  : {len(isbn_to_edsub):,}")
print(f"  Unique work keys needed  : {len(needed_works):,}")


work_to_subs  = {} 
found_works   = set()

def handle_work(doc):
    k = doc.get("key", "")
    if k not in needed_works:
        return False
    subs = extract_subjects(doc)
    if subs:
        work_to_subs[k] = subs
    found_works.add(k)
    return found_works >= needed_works

scan_dump(WORKS_DUMP, "works dump", handle_work)
print(f"  Work keys matched        : {len(found_works):,}")
print(f"  Work keys with subjects  : {len(work_to_subs):,}")

#output results
records = []
for isbn in books["ISBN"]:
    subs   = None
    source = "none"

    wk = isbn_to_work.get(isbn)
    if wk and wk in work_to_subs:
        subs   = work_to_subs[wk]
        source = "work_subjects"
    elif isbn in isbn_to_edsub:
        subs   = isbn_to_edsub[isbn]
        source = "edition_subjects"

    s1, s2, s3 = (subs + [None, None, None])[:3] if subs else (None, None, None)
    records.append({
        "isbn": isbn,
        "subject_1": s1,
        "subject_2": s2,
        "subject_3": s3,
        "upstream_source": source,
    })

results = pd.DataFrame(records)
results.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved: {OUTPUT_CSV}")

# diagnostics
total   = len(results)
covered = results["subject_1"].notna().sum()


print(f"Coverage : {covered:,} / {total:,}  ({covered/total*100:.1f}%)")
print(f"  via work subjects    : {(results['upstream_source']=='work_subjects').sum():,}")
print(f"  via edition subjects : {(results['upstream_source']=='edition_subjects').sum():,}")
print(f"  none                 : {(results['upstream_source']=='none').sum():,}")

all_subjects = (
    list(results["subject_1"].dropna())
    + list(results["subject_2"].dropna())
    + list(results["subject_3"].dropna())
)
print(f"\nTop 20 most frequent subjects (across all three slots):")
for rank, (subj, count) in enumerate(Counter(all_subjects).most_common(20), 1):
    print(f"  {rank:>2}. {subj:<50} {count:>4}")
print("=" * 60)
