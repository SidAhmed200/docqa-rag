"""Retrieval evaluation: hit rate @k and MRR on a small labelled question set."""

import json
from pathlib import Path

from rag.generator import ExtractiveGenerator
from rag.loaders import load_directory
from rag.pipeline import RAGPipeline


def main(k: int = 3) -> dict:
    pipeline = RAGPipeline(generator=ExtractiveGenerator(), top_k=k)
    for name, text in load_directory("data/sample"):
        pipeline.ingest_text(name, text)

    questions = json.loads(Path("data/eval_questions.json").read_text(encoding="utf-8"))
    hits, reciprocal_ranks = 0, []
    for item in questions:
        sources = [p.chunk.source for p in pipeline.retriever.search(item["question"], k=k)]
        rank = sources.index(item["source"]) + 1 if item["source"] in sources else None
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        print(f"{'OK ' if rank else 'MISS'} {item['question']}  ->  {sources}")

    report = {
        "questions": len(questions),
        f"hit_rate@{k}": hits / len(questions),
        "mrr": sum(reciprocal_ranks) / len(questions),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
