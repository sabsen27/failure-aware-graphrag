"""Run a retrieval configuration on a benchmark."""

import argparse
import json
import logging
from pathlib import Path

import yaml
from dotenv import load_dotenv

from graphrag.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent


def main():
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=settings["configurations"])
    parser.add_argument("--benchmark", required=True, choices=["original", "extended"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

    questions = json.loads((ROOT / f"data/benchmark_{args.benchmark}.json").read_text(encoding="utf-8"))
    output = ROOT / "results" / f"{args.benchmark}_{args.config}.jsonl"
    output.parent.mkdir(exist_ok=True)
    pipeline = Pipeline(settings, args.config)
    try:
        with open(output, "x", encoding="utf-8") as f:
            for item in questions[:args.limit]:
                record = {"id": item["id"], "question": item["question"], **pipeline.run(item["question"])}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(record["id"], record["source"], len(record["context"]), flush=True)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
