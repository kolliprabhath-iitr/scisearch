import csv
import json
from pathlib import Path

DATA = Path("data/scifact")


def load_corpus():
    """doc_id -> 'title. text'"""
    corpus = {}
    with open(DATA / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = (d.get("title", "") + ". " + d.get("text", "")).strip()
    return corpus


def load_queries():
    """query_id -> query text"""
    queries = {}
    with open(DATA / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    return queries


def load_qrels(split="test"):
    """query_id -> set of relevant doc ids"""
    qrels = {}
    with open(DATA / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header row
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, set()).add(did)
    return qrels