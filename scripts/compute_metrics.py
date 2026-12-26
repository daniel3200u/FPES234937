import bz2
import json
import sys
from collections import defaultdict
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import networkx as nx
from neo4j import GraphDatabase

from configs.config import PROJECT_ROOT, require_neo4j_config

BZ2_PATH = PROJECT_ROOT / "hetionet-v1.0.json.bz2"
BATCH_SIZE = 5000

LABEL_MAP = {
    "Gene": "Gene",
    "Compound": "Compound",
    "Disease": "Disease",
    "Side Effect": "SideEffect",
}
EXCLUDED_KINDS = {
    "interacts",
    "covaries",
    "regulates",
    "upregulates",
    "downregulates",
}


def get_working_driver():
    neo4j_uri, neo4j_user, neo4j_pass = require_neo4j_config()
    candidate_uris = [neo4j_uri]
    if "://" in neo4j_uri:
        host_part = neo4j_uri.split("://", 1)[1]
        for scheme in ("neo4j+s", "neo4j+ssc", "bolt+s", "bolt+ssc"):
            alt = f"{scheme}://{host_part}"
            if alt not in candidate_uris:
                candidate_uris.append(alt)

    last_err = None
    for uri in candidate_uris:
        driver = GraphDatabase.driver(
            uri,
            auth=(neo4j_user, neo4j_pass),
            connection_timeout=10.0,
        )
        try:
            with driver.session() as session:
                session.run("RETURN 1").consume()
            print(f"Terhubung ke Neo4j via: {uri}")
            return driver
        except Exception as err:
            last_err = err
            driver.close()

    raise RuntimeError(f"Gagal terhubung ke Neo4j AuraDB: {last_err}")


def main():
    print(f"Membaca dataset {BZ2_PATH}...")
    with bz2.open(BZ2_PATH, "rt", encoding="utf-8") as f:
        data = json.load(f)

    g = nx.Graph()
    node_names: dict[tuple[str, str], str] = {}

    for n in data["nodes"]:
        label = LABEL_MAP.get(n.get("kind"))
        if label:
            node_id = str(n["identifier"])
            name = str(n.get("name", node_id))
            key = (label, node_id)
            g.add_node(key)
            node_names[key] = name

    for e in data["edges"]:
        if e.get("kind", "").lower() in EXCLUDED_KINDS:
            continue
        src = e.get("source_id") or e.get("source")
        tgt = e.get("target_id") or e.get("target")
        if not src or not tgt:
            continue
        u = (LABEL_MAP.get(src[0]), str(src[1]))
        v = (LABEL_MAP.get(tgt[0]), str(tgt[1]))
        if u in g and v in g:
            g.add_edge(u, v)

    print(f"Graf dimuat: {g.number_of_nodes():,} node, {g.number_of_edges():,} edge.")

    print("1/3 Menghitung Degree & Degree Centrality...")
    degree_raw = dict(g.degree())
    degree_cent = nx.degree_centrality(g)

    print("2/3 Menghitung Betweenness Centrality (sampling k=150 pivot)...")
    betweenness = nx.betweenness_centrality(g, k=150, seed=42)

    print("3/3 Menghitung Louvain Community Detection...")
    communities = nx.community.louvain_communities(g, seed=42)
    community_map: dict[tuple[str, str], int] = {}
    for comm_id, members in enumerate(communities):
        for node_key in members:
            community_map[node_key] = comm_id
    print(f"Terdeteksi {len(communities):,} komunitas Louvain.")

    rows_by_label = defaultdict(list)
    for key in g.nodes():
        label, node_id = key
        rows_by_label[label].append(
            {
                "id": node_id,
                "name": node_names[key],
                "degree": int(degree_raw[key]),
                "degree_centrality": float(degree_cent[key]),
                "betweenness": float(betweenness[key]),
                "community_id": int(community_map[key]),
            }
        )

    driver = get_working_driver()
    try:
        with driver.session() as session:
            for label, rows in rows_by_label.items():
                for i in range(0, len(rows), BATCH_SIZE):
                    batch = rows[i : i + BATCH_SIZE]
                    session.run(
                        f"""
                        UNWIND $rows AS row
                        MATCH (n:{label} {{id: row.id}})
                        SET n.name = coalesce(n.name, row.name),
                            n.degree = row.degree,
                            n.degree_centrality = row.degree_centrality,
                            n.betweenness = row.betweenness,
                            n.community_id = row.community_id
                        """,
                        rows=batch,
                    )
                print(f"Selesai menyimpan metrik ke Neo4j untuk {label}: {len(rows):,} node")
    finally:
        driver.close()

    print("Selesai! Seluruh metrik sentralitas & komunitas Louvain sudah tersimpan di Neo4j.")


if __name__ == "__main__":
    main()
