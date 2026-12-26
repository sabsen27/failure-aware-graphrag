"""Structured (Cypher) and semantic (Vector) retrieval."""

import json
from pathlib import Path

import numpy as np
from neo4j.exceptions import Neo4jError

from .cypher import extract_query, rewrite_to_triples
from .kg import records_to_context, short_name

QUERY_ERRORS = (Neo4jError, PermissionError, OSError)


class CypherRetriever:
    def __init__(self, chat, kg, prompt, max_triples, triples=False, validation=False):
        self.chat = chat
        self.kg = kg
        self.prompt = prompt
        self.max_triples = max_triples
        self.triples = triples
        self.validation = validation

    def retrieve(self, question):
        """Returns (context, log). The context is empty when the evidence is rejected."""
        output = self.chat.invoke([("system", self.prompt), ("user", f"Question:\n{question}")]).content.strip()
        query = extract_query(output)
        failures, context = self._execute(query)
        log = {"output": output, "query": query, "failures": failures}
        return ([] if self.validation and failures else context), log

    def _execute(self, query):
        if query is None:
            return ["NO_QUERY"], []
        syntax_ok, schema_ok = self.kg.explain(query)
        if not syntax_ok:
            return ["SYNTAX"], []
        failures = [] if schema_ok else ["SCHEMA"]
        try:
            context = records_to_context(self.kg.run(query))
        except QUERY_ERRORS:
            return failures + ["RUNTIME"], []
        if context and self.triples:
            context = self._as_triples(query) or context
        if not context:
            failures.append("EMPTY")
        elif len(context) > self.max_triples:
            failures.append("TOO_BROAD")
        return failures, context

    def _as_triples(self, query):
        rewritten = rewrite_to_triples(query)
        if rewritten is None:
            return []
        try:
            return records_to_context(self.kg.run(rewritten))
        except QUERY_ERRORS:
            return []


class VectorRetriever:
    def __init__(self, embeddings, entity_embeddings_path, triples, top_k):
        data = json.loads(Path(entity_embeddings_path).read_text(encoding="utf-8"))
        self.names = list(data)
        matrix = np.array(list(data.values()))
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        self.embeddings = embeddings
        self.triples = [tuple(short_name(x) for x in triple) for triple in triples]
        self.top_k = top_k

    def retrieve(self, question):
        """Returns the triples that mention the entities most similar to the question."""
        vector = np.array(self.embeddings.embed_query(question))
        similarity = self.matrix @ (vector / np.linalg.norm(vector))
        entities = [short_name(self.names[i]) for i in np.argsort(-similarity, kind="stable")[:self.top_k]]
        return [" ".join(triple) for entity in entities for triple in self.triples if entity in triple]
