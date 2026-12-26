"""Knowledge graph access: Neo4j queries and triples from the Turtle file."""

import os
import re

import rdflib
from neo4j import READ_ACCESS, GraphDatabase, Query
from neo4j.exceptions import Neo4jError

SCHEMA_WARNINGS = {
    "Neo.ClientNotification.Statement.UnknownLabelWarning",
    "Neo.ClientNotification.Statement.UnknownRelationshipTypeWarning",
}
WRITE_CLAUSE = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV)\b", re.IGNORECASE)
NAMESPACES = (
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://example.org/stix#",
    "http://d3fend.mitre.org/ontologies/d3fend.owl#",
    "http://example.org/network#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/2004/02/skos/core#",
)


class KnowledgeGraph:
    def __init__(self, timeout_s):
        self.timeout_s = timeout_s
        self.driver = GraphDatabase.driver(
            os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ.get("NEO4J_PASSWORD", "")),
        )

    def close(self):
        self.driver.close()

    def explain(self, query):
        """Compile a query without running it. Returns (syntax_ok, schema_ok)."""
        try:
            with self.driver.session(default_access_mode=READ_ACCESS) as session:
                summary = session.run(Query("EXPLAIN " + query, timeout=self.timeout_s)).consume()
        except Neo4jError:
            return False, False
        codes = {str(getattr(n, "code", "")) for n in summary.summary_notifications or []}
        return True, not codes & SCHEMA_WARNINGS

    def run(self, query):
        """Execute a read-only query and return its records."""
        if WRITE_CLAUSE.search(re.sub(r"\"[^\"]*\"|'[^']*'", '""', query)):
            raise PermissionError("write clauses are not allowed")
        with self.driver.session(default_access_mode=READ_ACCESS) as session:
            return session.run(Query(query, timeout=self.timeout_s)).data()


def local_name(value):
    return re.split(r"[#/]", str(value))[-1] if value is not None else ""


def records_to_context(records):
    """Serialise Neo4j records as deduplicated context lines."""
    lines = []
    for record in records:
        subject = record.get("subject", record.get("s", record.get("source")))
        predicate = record.get("predicate", record.get("p", record.get("relationship")))
        obj = record.get("object", record.get("o", record.get("target")))
        if None not in (subject, predicate, obj):
            line = f"{local_name(subject)} {local_name(predicate)} {local_name(obj)}"
        else:
            line = "; ".join(f"{key}: {local_name(value)}" for key, value in record.items())
        lines.append(re.sub(r"ns[012]__", "", line).replace("__", ":"))
    return list(dict.fromkeys(line for line in lines if line.strip()))


def short_name(uri):
    return re.split(r"[#/]", uri)[-1] if uri.startswith(NAMESPACES) else uri


def load_triples(ttl_path):
    """All triples of the Turtle file, as full URIs, in a deterministic order."""
    graph = rdflib.Graph()
    graph.parse(str(ttl_path), format="turtle")
    return sorted({(str(s), str(p), str(o)) for s, p, o in graph})
