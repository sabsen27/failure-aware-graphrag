# Failure-Aware Hybrid Graph Retrieval for Cybersecurity Question Answering

## Requirements

- Python 3.10+
- Neo4j 4.4 with the neosemantics (n10s) plugin
- Ollama with `llama3`, `nomic-embed-text` and, for the evaluation, `qwen3.6:35b-a3b`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

Set the Neo4j credentials in `.env`, then import the knowledge graph:

```cypher
CALL n10s.graphconfig.init();
CREATE CONSTRAINT n10s_unique_uri FOR (r:Resource) REQUIRE r.uri IS UNIQUE;
CALL n10s.rdf.import.fetch('file:///path/to/data/knowledge_graph.ttl', 'Turtle');
```

## Usage

```bash
python run.py --config C-triple+T+V --benchmark extended
python evaluate.py results/extended_C-triple+T+V.jsonl
```

Configurations: `C`, `C-triple`, `C-triple+V`, `C-triple+T+V`, `V`, `TransE`.
Benchmarks: `original` (70 questions), `extended` (209 questions).

The models, the judge and the retrieval parameters are set in `config.yaml`.
