"""Offline BM25 retrieval and evaluation using only the Python standard library."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


DATA = Path(__file__).resolve().parent


def tokenize(text):
    """English words + overlapping Chinese bigrams (a teaching tokenizer)."""
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            tokens.append(run)
    return tokens


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def retrieve(query, documents, top_k=3):
    terms = sorted(set(tokenize(query)))
    counts = [Counter(tokenize(doc["title"] + " " + doc["text"]))
              for doc in documents]
    lengths = [sum(count.values()) for count in counts]
    if not counts or not sum(lengths):
        return []
    average_length = sum(lengths) / len(counts)
    frequency = Counter(term for count in counts for term in count)
    hits = []
    for doc, count, length in zip(documents, counts, lengths):
        score = 0.0
        for term in terms:
            tf = count[term]
            if not tf:
                continue
            df = frequency[term]
            idf = math.log(1 + (len(counts) - df + 0.5) / (df + 0.5))
            score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / average_length))
        if score > 0:
            hits.append({**doc, "score": score})
    return sorted(hits, key=lambda hit: (-hit["score"], hit["id"]))[:top_k]


def evaluate(cases, documents, top_k):
    recalls, reciprocal_ranks, empty_results = [], [], []
    for case in cases:
        ids = [hit["id"] for hit in retrieve(case["query"], documents, top_k)]
        relevant = set(case["relevant_ids"])
        if relevant:
            recalls.append(len(relevant.intersection(ids)) / len(relevant))
            reciprocal_ranks.append(next((1 / rank for rank, doc_id in enumerate(ids, 1)
                                          if doc_id in relevant), 0))
        else:
            empty_results.append(not ids)
        print(json.dumps({"query": case["query"], "expected": sorted(relevant),
                          "retrieved": ids}, ensure_ascii=False))
    return {
        "top_k": top_k,
        "answerable_cases": len(recalls),
        "unanswerable_cases": len(empty_results),
        "macro_recall_at_k": sum(recalls) / len(recalls) if recalls else None,
        "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks) if recalls else None,
        "unanswerable_empty_rate": sum(empty_results) / len(empty_results) if empty_results else None,
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="RAG 如何评估召回？")
    parser.add_argument("--top-k", type=positive_int, default=3)
    parser.add_argument("--eval", action="store_true", help="evaluate the bundled queries")
    args = parser.parse_args()
    documents = load_jsonl(DATA / "documents.jsonl")
    if args.eval:
        report = evaluate(load_jsonl(DATA / "queries.jsonl"), documents, args.top_k)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        hits = retrieve(args.query, documents, args.top_k)
        if not hits:
            print("没有词项匹配；请改写查询或检查知识库覆盖范围。")
        for hit in hits:
            print(f"[{hit['id']}] {hit['title']} | BM25={hit['score']:.4f}")
            print(f"  {hit['text']}\n  来源：{hit['source']}")


if __name__ == "__main__":
    main()
