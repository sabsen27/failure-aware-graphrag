"""Cypher queries: extraction from the LLM output and rewriting into triples."""

import re

START = re.compile(r"^\s*(OPTIONAL\s+MATCH|MATCH|WITH|UNWIND|CALL|RETURN)\b", re.IGNORECASE)
CONTINUATION = re.compile(
    r"^\s*(OPTIONAL|MATCH|WHERE|AND|OR|XOR|NOT|WITH|UNWIND|CALL|YIELD|RETURN|UNION|ORDER|SKIP|LIMIT"
    r"|DISTINCT|CASE|WHEN|THEN|ELSE|END|AS|[()\[\]{},.'\"`<>=|-]|\d|//)",
    re.IGNORECASE,
)
PROSE = re.compile(
    r"^\s*(This|The|These|Note|Explanation|Here|In this|It|I|Please|Assuming|Alternatively|You)\b")
FENCE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.DOTALL)

STRING = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
UNION = re.compile(r"\bUNION(?:\s+ALL)?\b", re.IGNORECASE)
RETURN = re.compile(r"\bRETURN\b", re.IGNORECASE)
UNSUPPORTED = re.compile(r"\b(WITH|CALL|UNWIND|FOREACH)\b", re.IGNORECASE)
AGGREGATE = re.compile(r"\b(count|collect|sum|avg|min|max|stdev|percentile\w*)\s*\(", re.IGNORECASE)
MATCH = re.compile(r"\bMATCH\b(.*?)(?=\bWHERE\b|\bOPTIONAL\b|\bMATCH\b|$)", re.IGNORECASE | re.DOTALL)
NODE = re.compile(r"\(\s*(\w*)\s*((?::\s*`?[\w\-]+`?)*)\s*(\{[^}]*\})?\s*\)")
REL = re.compile(r"\[\s*(\w*)\s*((?::\s*`?[\w\-|]+`?)*)\s*(\*[^\]{]*)?\s*(\{[^}]*\})?\s*\]")
PROPERTY = re.compile(r"\b([A-Za-z_]\w*)\.(`[^`]+`|[A-Za-z_]\w*)")
INLINE_KEY = re.compile(r"(`[^`]+`|[A-Za-z_]\w*)\s*:")


def extract_query(output):
    """Return the Cypher query contained in the LLM output, or None."""
    fenced = FENCE.search(output)
    lines = (fenced.group(1) if fenced else output).splitlines()
    start = next((i for i, line in enumerate(lines) if START.match(line)), None)
    if start is None:
        return None
    kept, blank = [], False
    for line in lines[start:]:
        if not line.strip():
            blank = True
            continue
        if PROSE.match(line) or (blank and not CONTINUATION.match(line)):
            break
        blank = False
        kept.append(line.rstrip())
    return "\n".join(kept).strip().rstrip(";").strip() or None


def rewrite_to_triples(query):
    """Replace RETURN with the matched facts as triples. Returns None for unsupported queries."""
    strings = []

    def mask(m):
        strings.append(m.group(0))
        return f"\x00{len(strings) - 1}\x00"

    parts = [_rewrite(part) for part in UNION.split(STRING.sub(mask, query.strip().rstrip(";")))]
    if None in parts:
        return None
    return re.sub(r"\x00(\d+)\x00", lambda m: strings[int(m.group(1))], " UNION ".join(parts))


def _rewrite(part):
    returns = list(RETURN.finditer(part))
    if not returns:
        return None
    body, projection = part[:returns[-1].start()], part[returns[-1].end():]
    if UNSUPPORTED.search(body) or AGGREGATE.search(projection):
        return None

    nodes, properties, relationships = {}, {}, []
    counter = {"n": 0, "r": 0}
    variable_length = False

    def new_name(kind):
        counter[kind] += 1
        return f"_{kind}{counter[kind]}"

    def name_node(m):
        var, labels, props = m.group(1) or new_name("n"), m.group(2) or "", m.group(3) or ""
        names = [x.strip().strip("`") for x in labels.split(":") if x.strip()]
        if names or var not in nodes:
            nodes[var] = names[0] if names else nodes.get(var)
        if props:
            properties.setdefault(var, []).extend(k.strip("`") for k in INLINE_KEY.findall(props[1:-1]))
        return f"({var}{labels}{' ' + props if props else ''})"

    def name_relationship(m):
        nonlocal variable_length
        variable_length = variable_length or bool(m.group(3))
        var, types, props = m.group(1) or new_name("r"), m.group(2) or "", m.group(4) or ""
        relationships.append(var)
        return f"[{var}{types}{' ' + props if props else ''}]"

    body_named = MATCH.sub(
        lambda m: "MATCH" + NODE.sub(name_node, REL.sub(name_relationship, m.group(1))), body)
    if variable_length:
        return None
    for var, key in PROPERTY.findall(body + " " + projection):
        if var in nodes:
            properties.setdefault(var, []).append(key.strip("`"))

    items = [f"[startNode({r}).uri, type({r}), endNode({r}).uri]" for r in dict.fromkeys(relationships)]
    items += [f'[{v}.uri, "type", "{label}"]' for v, label in nodes.items() if label]
    items += [f'[{v}.uri, "{k}", toString({v}.`{k}`)]'
              for v, keys in properties.items() for k in dict.fromkeys(keys) if k != "uri"]
    if not items:
        return None
    return (f"{body_named.rstrip()} UNWIND [{', '.join(items)}] AS _t "
            "WITH _t WHERE _t[0] IS NOT NULL AND _t[2] IS NOT NULL "
            "RETURN DISTINCT _t[0] AS subject, _t[1] AS predicate, _t[2] AS object")
