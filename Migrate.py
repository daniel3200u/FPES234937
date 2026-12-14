import bz2
import json
import re
from collections import defaultdict
from neo4j import GraphDatabase

URI = "neo4j+s://700acbec.databases.neo4j.io"
AUTH = ("700acbec", "Sk4pc0BVC7CGRcxupTVWBVQ8dLO5rGbJKTFkez4mERg")
BZ2_PATH = "hetionet-v1.0.json.bz2"
BATCH_SIZE = 5000

LABEL_MAP = {
    "Gene": "Gene",
    "Compound": "Compound",
    "Disease": "Disease",
    "Side Effect": "SideEffect"
}

EXCLUDED_KINDS = {
    "interacts",
    "covaries",
    "regulates",
    "upregulates",
    "downregulates"
}

def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

def to_rel_type(kind_str):
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", kind_str.strip()).upper().strip("_")
    return cleaned or "RELATED_TO"

with bz2.open(BZ2_PATH, "rt", encoding="utf-8") as f:
    data = json.load(f)

valid_ids = set()
for n in data["nodes"]:
    label = LABEL_MAP.get(n["kind"])
    if label:
        valid_ids.add((label, str(n["identifier"])))

edges_by_group = defaultdict(list)
total_edges = 0

for e in data["edges"]:
    raw_kind = e.get("kind", "")
    if raw_kind.lower() in EXCLUDED_KINDS:
        continue
    src_pair = e.get("source_id") or e.get("source")
    tgt_pair = e.get("target_id") or e.get("target")
    if not src_pair or not tgt_pair:
        continue
    src_label = LABEL_MAP.get(src_pair[0])
    tgt_label = LABEL_MAP.get(tgt_pair[0])
    src_id = str(src_pair[1])
    tgt_id = str(tgt_pair[1])
    if (src_label, src_id) in valid_ids and (tgt_label, tgt_id) in valid_ids:
        rel_type = to_rel_type(raw_kind)
        edges_by_group[(src_label, rel_type, tgt_label)].append({
            "src_id": src_id,
            "tgt_id": tgt_id,
            "source": e.get("data", {}).get("source", "")
        })
        total_edges += 1

print(f"Total relasi siap masuk: {total_edges:,} / 400,000")
for group, rows in edges_by_group.items():
    print(f"  {group}: {len(rows):,}")

if total_edges == 0 or total_edges > 400000:
    raise ValueError(f"Jumlah relasi tidak valid untuk AuraDB Free: {total_edges}")

driver = GraphDatabase.driver(URI, auth=AUTH)

with driver.session() as session:
    for (src_label, rel_type, tgt_label), rows in edges_by_group.items():
        for batch in chunked(rows, BATCH_SIZE):
            session.run(
                f"""
                UNWIND $rows AS row
                MATCH (s:{src_label} {{id: row.src_id}})
                MATCH (t:{tgt_label} {{id: row.tgt_id}})
                MERGE (s)-[r:{rel_type}]->(t)
                SET r.source = row.source
                """,
                rows=batch
            )
        print(f"Selesai upload ({src_label})-[:{rel_type}]->({tgt_label}): {len(rows):,}")

driver.close()