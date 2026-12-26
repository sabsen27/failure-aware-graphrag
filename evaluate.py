"""Score the results of a run against the reference answers."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import yaml
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall,
                                       Faithfulness, SemanticSimilarity)

from graphrag.metrics import EntityF1, answer_correctness

ROOT = Path(__file__).resolve().parent
CONTEXT_METRICS = ("faithfulness", "context_precision", "context_recall")


def make_metrics(settings):
    judge = settings["judge"]
    client = AsyncOpenAI(base_url=judge["base_url"], api_key=os.environ.get("JUDGE_API_KEY") or "ollama",
                         timeout=judge["timeout_s"])
    llm = llm_factory(judge["model"], client=client, max_tokens=judge["max_tokens"],
                      reasoning_effort=judge["reasoning_effort"])
    local = AsyncOpenAI(base_url=settings["embeddings"]["base_url"] + "/v1", api_key="ollama")
    embeddings = embedding_factory("openai", model=settings["embeddings"]["model"], client=local)
    ragas = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }
    return ragas, AnswerCorrectness(llm=llm, weights=[1.0, 0.0]), SemanticSimilarity(embeddings=embeddings)


async def score(record, reference, ragas, correctness, similarity, entity_f1):
    question, context = record["question"], record["context"]
    inputs = {
        "faithfulness": dict(user_input=question, response=record["answer"], retrieved_contexts=context),
        "answer_relevancy": dict(user_input=question, response=record["answer"]),
        "context_precision": dict(user_input=question, retrieved_contexts=context, reference=reference),
        "context_recall": dict(user_input=question, retrieved_contexts=context, reference=reference),
    }
    scores = {"id": record["id"]}
    for name, metric in ragas.items():
        if name in CONTEXT_METRICS and not context:
            scores[name] = 0.0
            continue
        try:
            scores[name] = float((await metric.ascore(**inputs[name])).value)
        except Exception as e:
            print(record["id"], name, type(e).__name__)
            scores[name] = None
    scores["entity_f1"] = entity_f1.score(question, record["answer"], reference)
    try:
        scores["answer_correctness"], scores["factual_recall"] = await answer_correctness(
            correctness, similarity, question, record["answer"], reference)
    except Exception as e:
        print(record["id"], "answer_correctness", type(e).__name__)
        scores["answer_correctness"] = scores["factual_recall"] = None
    return scores


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results/<benchmark>_<configuration>.jsonl")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    benchmark = args.results.name.split("_")[0]
    items = {q["id"]: q for q in json.loads((ROOT / f"data/benchmark_{benchmark}.json").read_text(encoding="utf-8"))}
    records = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()]
    records = [r for r in records if items[r["id"]].get("answerable", True)]

    metrics = *make_metrics(settings), EntityF1(ROOT / "data/knowledge_graph.ttl")
    rows = []
    with open(args.results.with_suffix(".scores.jsonl"), "w", encoding="utf-8") as f:
        for record in records:
            rows.append(await score(record, items[record["id"]]["expected_answer"], *metrics))
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
    print(f"coverage: {sum(bool(r['context']) for r in records)}/{len(records)}")
    for name in [key for key in (rows[0] if rows else {}) if key != "id"]:
        values = [row[name] for row in rows if row[name] is not None]
        if values:
            print(f"{name}: {mean(values):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
