"""Question answering pipeline: structured retrieval, fallback and answer generation."""

import time
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings

from .kg import KnowledgeGraph, load_triples
from .retrievers import CypherRetriever, VectorRetriever
from .transe import TransERetriever

DATA = Path(__file__).resolve().parents[1] / "data"


class Pipeline:
    def __init__(self, settings, name):
        options = settings["configurations"][name]
        self.name = name
        self.chat = ChatOllama(**settings["llm"])
        self.answer_prompt = (DATA / "prompts/answer_generation.txt").read_text(encoding="utf-8")
        self.kg = self.cypher = None
        if options.get("cypher"):
            self.kg = KnowledgeGraph(settings["neo4j"]["timeout_s"])
            self.cypher = CypherRetriever(
                self.chat, self.kg,
                (DATA / "prompts/cypher_generation.txt").read_text(encoding="utf-8"),
                settings["cypher"]["max_triples"],
                triples=options.get("triples", False),
                validation=options.get("validation", False),
            )
        self.fallback = {}
        for source in options.get("fallback", []):
            triples = load_triples(DATA / "knowledge_graph.ttl")
            if source == "transe":
                self.fallback[source] = TransERetriever(
                    DATA / "embeddings/transe_entity_embeddings.pkl",
                    DATA / "embeddings/transe_relation_embeddings.pkl",
                    triples, **settings["transe"])
            else:
                self.fallback[source] = VectorRetriever(
                    OllamaEmbeddings(**settings["embeddings"]),
                    DATA / "embeddings/entity_embeddings_nomic.json",
                    triples, **settings["vector"])

    def close(self):
        if self.kg:
            self.kg.close()

    def run(self, question):
        start = time.perf_counter()
        context, source, log = [], "none", None
        if self.cypher:
            context, log = self.cypher.retrieve(question)
            source = "cypher" if context else "none"
        for name, retriever in self.fallback.items():
            if context:
                break
            context = retriever.retrieve(question)
            source = name if context else "none"
        text = "\n".join(context) or "No context was retrieved."
        answer = self.chat.invoke([
            ("system", self.answer_prompt),
            ("user", f"Context: {text}\n\nQuestion: {question}"),
        ]).content.strip()
        return {"configuration": self.name, "source": source, "cypher": log, "context": context,
                "answer": answer, "latency_s": round(time.perf_counter() - start, 3)}
