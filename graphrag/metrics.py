"""Entity-level F1 and answer correctness against the reference answers."""

import re

import rdflib
from rdflib.namespace import RDF, RDFS, SKOS

MAX_NGRAM = 10


def normalise(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def split_camel(name):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


class EntityF1:
    def __init__(self, ttl_path):
        graph = rdflib.Graph()
        graph.parse(str(ttl_path), format="turtle")
        members, self.aliases = {}, {}
        for uri, cls in graph.subject_objects(RDF.type):
            if str(cls).startswith("http://www.w3.org/"):
                continue
            name = re.split(r"[#/]", str(uri))[-1]
            members.setdefault(re.split(r"[#/]", str(cls))[-1], []).append(name)
            labels = [str(x) for p in (RDFS.label, SKOS.altLabel) for x in graph.objects(uri, p)]
            for form in (name, split_camel(name), *labels):
                if normalise(form):
                    self.aliases[normalise(form)] = name
        self.aliases.pop("remote", None)
        self.aliases["remotesubnet"] = "Remote"
        for cls, names in members.items():
            if len(names) == 1:
                self.aliases.setdefault(normalise(cls), names[0])

    def entities(self, text):
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        found, i = set(), 0
        while i < len(tokens):
            for n in range(min(MAX_NGRAM, len(tokens) - i), 0, -1):
                key = "".join(tokens[i:i + n])
                entity = self.aliases.get(key)
                if entity is None and n > 1 and key.endswith("s"):
                    entity = self.aliases.get(key[:-1])
                if entity:
                    found.add(entity)
                    break
            i += n
        return found

    def score(self, question, answer, reference):
        """Entities of the question are ignored. None when the reference names no other entity."""
        known = self.entities(question)
        expected = self.entities(reference) - known
        if not expected:
            return None
        predicted = self.entities(answer) - known
        return 2 * len(predicted & expected) / (len(predicted) + len(expected))


async def answer_correctness(correctness, similarity, question, answer, reference):
    """RAGAS answer correctness and factual recall; answers without statements have no factual score."""
    expected = await correctness._generate_statements(question, reference)
    stated = await correctness._generate_statements(question, answer)
    factual = recall = 0.0
    if stated:
        labels = await correctness._classify_statements(question, stated, expected)
        factual = float(correctness._compute_f1_score(labels))
        matched, missing = len(labels.TP), len(labels.FN)
        recall = matched / (matched + missing) if matched + missing else None
    semantic = float((await similarity.ascore(reference=reference, response=answer)).value)
    return 0.75 * factual + 0.25 * semantic, recall
