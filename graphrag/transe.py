"""TransE retrieval: entity and relation linking, then ranking of the knowledge graph triples."""

import pickle
import re
from collections import defaultdict

import numpy as np

STIX = "http://example.org/stix#"
NETWORK = "http://example.org/network#"

ENTITY_VARIANTS = {
    "dos": ["denialofservice", "networkdenialofservice", "endpointdenialofservice"],
    "ndos": ["networkdenialofservice"],
    "edos": ["endpointdenialofservice"],
    "apt": ["apt28", "apt29"],
    "malware": [],
    "intrusion": [],
}
MULTI_WORD_ENTITIES = [
    "Network Denial of Service", "Endpoint Denial of Service", "Direct Network Flood",
    "Reflection Amplification", "Application Exhaustion Flood", "OS Exhaustion Flood",
    "Service Exhaustion Flood", "intrusion set", "attack pattern", "data component",
]
RELATIONS = {name: STIX + name for name in (
    "uses", "mitigates", "detects", "impacts", "subtechnique-of", "is_subtechnique", "referenced-by",
)} | {name: NETWORK + name for name in (
    "contains", "wired_connection", "wireless_connection", "filter_traffic", "provides_vpn_access",
    "delivers_mail", "resolves_mail", "provide_mail_access", "validates_mail_domains",
)}
RELATION_HINTS = {
    "uses": ["uses"],
    "malware": ["uses"],
    "intrusion": ["uses"],
    "software": ["uses"],
    "mitigat": ["mitigates"],
    "counter": ["mitigates"],
    "prevent": ["mitigates"],
    "defend": ["mitigates"],
    "reduc": ["mitigates"],
    "detect": ["detects"],
    "component": ["detects"],
    "monitor": ["detects"],
    "reveal": ["detects"],
    "impact": ["impacts"],
    "affect": ["impacts", "contains"],
    "target": ["impacts"],
    "asset": ["impacts", "contains"],
    "subtechni": ["subtechnique-of", "is_subtechnique"],
    "related": ["subtechnique-of", "is_subtechnique", "uses"],
    "pattern": ["subtechnique-of", "is_subtechnique"],
    "attack": ["subtechnique-of", "is_subtechnique", "uses", "impacts"],
    "contain": ["contains"],
    "lan": ["contains", "wired_connection", "wireless_connection"],
    "network": ["contains", "wired_connection", "wireless_connection", "filter_traffic"],
    "segment": ["contains"],
    "device": ["contains", "wired_connection", "wireless_connection"],
    "host": ["contains", "wired_connection"],
    "connection": ["wired_connection", "wireless_connection"],
    "connected": ["wired_connection", "wireless_connection"],
    "vpn": ["provides_vpn_access"],
    "mail": ["delivers_mail", "resolves_mail", "provide_mail_access"],
    "firewall": ["filter_traffic"],
    "filter": ["filter_traffic"],
    "router": ["filter_traffic"],
    "wireless": ["wireless_connection"],
    "wired": ["wired_connection"],
    "reference": ["referenced-by"],
    "report": ["referenced-by"],
    "cite": ["referenced-by"],
    "access": ["provides_vpn_access", "provide_mail_access"],
}
STOPWORDS = {
    "which", "what", "where", "who", "when", "how", "are", "is", "the", "a", "an", "of", "to", "in",
    "for", "and", "or", "not", "with", "by", "from", "that", "this", "these", "those", "can", "may",
    "does", "do", "did", "has", "have", "been", "data",
}
MAX_EXPANSION = 3
DIVERSITY_WEIGHT = 0.1


def is_structural(uri):
    return uri.startswith((STIX, NETWORK))


def compact(name):
    return name.lower().replace(" ", "").replace("-", "")


class TransERetriever:
    def __init__(self, entity_path, relation_path, triples, top_k, max_seed_entities):
        with open(entity_path, "rb") as f:
            self.entities = pickle.load(f)
        with open(relation_path, "rb") as f:
            self.relations = pickle.load(f)
        self.triples = sorted(triples)
        self.known = set(triples)
        self.top_k = top_k
        self.max_seed_entities = max_seed_entities

        self.uris_by_name, self.name_by_uri = defaultdict(list), {}
        for key in self.entities:
            name = re.split("#" if "#" in key else "/", key)[-1] if key.startswith("http") else key
            self.uris_by_name[name.lower()].append(key)
            if key.startswith("http"):
                self.name_by_uri[key] = name
        self.neighbours = defaultdict(list)
        for triple in self.triples:
            self.neighbours[triple[0]].append(triple)
            self.neighbours[triple[2]].append(triple)
        relation_names = {uri.split("#")[-1] for uri in self.relations if "#" in uri}
        self.candidates = [uri for uri in self.entities if is_structural(uri)
                           and uri not in self.relations and uri.split("#")[-1] not in relation_names]

    def retrieve(self, question):
        relations = self._link_relations(question)
        seeds = self._link_entities(question)
        if seeds:
            triples = [triple for seed in seeds for relation in relations for other in self.candidates
                       if other != seed
                       for triple in ((seed, relation, other), (other, relation, seed))
                       if triple in self.known]
        else:
            triples = self._match_by_relation(question, relations)
        scored = [(triple, score) for triple in triples if (score := self._score(*triple)) is not None]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [f"{self._name(h)} {r.split('#')[-1]} {self._name(t)}"
                for h, r, t in self._diversify(list(dict(scored).items()))]

    def _name(self, uri):
        return self.name_by_uri.get(uri, uri.split("#")[-1])

    def _score(self, h, r, t):
        if not (is_structural(h) and is_structural(t)):
            return None
        if h not in self.entities or r not in self.relations or t not in self.entities:
            return None
        return float(-np.linalg.norm(self.entities[h] + self.relations[r] - self.entities[t]))

    def _link_relations(self, question):
        text = question.lower()
        names = {name for hint, names in RELATION_HINTS.items() if hint in text for name in names}
        return sorted(RELATIONS[name] for name in names or RELATIONS)

    def _link_entities(self, question):
        seeds = set()
        for mention in self._mentions(question):
            uris = self._find_entity(mention)
            seeds.update([u for u in uris if is_structural(u)] or uris)
        seeds = sorted(seeds)[:self.max_seed_entities]
        expanded = set(seeds)
        for seed in seeds:
            for h, r, t in self.neighbours[seed]:
                if r in (RELATIONS["subtechnique-of"], RELATIONS["is_subtechnique"]):
                    expanded.add(t if h == seed else h)
                if len(expanded) >= len(seeds) + MAX_EXPANSION:
                    break
        return sorted(expanded)

    def _mentions(self, question):
        mentions = set()
        for name in MULTI_WORD_ENTITIES:
            if name.lower() in question.lower():
                mentions.add(name)
                question = question.replace(name, "")
        text = question.lower()
        mentions.update(token for token in re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", question)
                        if token.lower() not in STOPWORDS)
        mentions.update(name for name in self.uris_by_name if len(name) > 3 and name in text)
        mentions.update(token for token in text.split() if token in ENTITY_VARIANTS)
        return sorted(mentions)

    def _find_entity(self, mention):
        name = mention.lower()
        exact = [u for u in self.uris_by_name.get(name, []) if is_structural(u)]
        if exact:
            return exact
        fuzzy = self._fuzzy_match(compact(mention).strip())
        if fuzzy:
            return fuzzy
        found = set()
        for key, uris in self.uris_by_name.items():
            if name in key or key in name:
                found.update([u for u in uris if is_structural(u)] or uris)
        return sorted(found)

    def _fuzzy_match(self, name):
        if not name:
            return []
        found = set()
        for variant in ENTITY_VARIANTS.get(name, []):
            found.update(self.uris_by_name.get(variant, []))
        for key, uris in self.uris_by_name.items():
            key = compact(key)
            partial = len(name) > 4 and key and (name in key or key in name)
            if name == key or (partial and len(set(name) & set(key)) / min(len(name), len(key)) > 0.7):
                found.update(uris)
        return sorted([u for u in found if is_structural(u)] or found)

    def _match_by_relation(self, question, relations):
        tokens = set(question.lower().split())
        return [(h, r, t) for h, r, t in self.triples if r in relations and any(
            tokens & set(self._name(uri).lower().replace("-", " ").split()) for uri in (h, t))]

    def _diversify(self, scored):
        if len(scored) <= self.top_k:
            return [triple for triple, _ in scored]
        selected, remaining = [scored[0][0]], scored[1:]
        while len(selected) < self.top_k:
            def value(item):
                (h, r, t), score = item
                diversity = min(1.0 - 0.3 * (h == sh or t == st) - 0.2 * (r == sr) for sh, sr, st in selected)
                return score + DIVERSITY_WEIGHT * diversity
            best = max(range(len(remaining)), key=lambda i: value(remaining[i]))
            selected.append(remaining.pop(best)[0])
        return selected
