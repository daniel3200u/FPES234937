from langchain_core.tools import tool
from neo4j import GraphDatabase
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USERNAME

_ACTIVE_NEO4J_URI: str = NEO4J_URI


def query_neo4j(
    cypher: str,
    entity: str,
    rel_type: str | None,
    limit: int,
) -> list[dict]:
    """Query langsung ke Neo4j AuraDB (mencoba skema SSL/Bolt AuraDB jika neo4j+s gagal routing)."""
    global _ACTIVE_NEO4J_URI

    candidate_uris = [_ACTIVE_NEO4J_URI]
    if "://" in _ACTIVE_NEO4J_URI:
        host_part = _ACTIVE_NEO4J_URI.split("://", 1)[1]
        for scheme in ("neo4j+s", "neo4j+ssc", "bolt+s", "bolt+ssc"):
            alt_uri = f"{scheme}://{host_part}"
            if alt_uri not in candidate_uris:
                candidate_uris.append(alt_uri)

    last_err: Exception | None = None
    for uri in candidate_uris:
        driver = GraphDatabase.driver(
            uri,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
            connection_timeout=8.0,
        )
        try:
            with driver.session() as session:
                records = [
                    dict(rec)
                    for rec in session.run(
                        cypher,
                        entity=entity,
                        rel_type=rel_type.strip() if rel_type else None,
                        limit=limit,
                    )
                ]
            _ACTIVE_NEO4J_URI = uri
            return records
        except Exception as err:
            last_err = err
        finally:
            driver.close()

    raise RuntimeError(
        f"Gagal terhubung ke Neo4j AuraDB ({NEO4J_URI}): {last_err}. "
        "Pastikan instance AuraDB berstatus Running (tidak Paused) di console.neo4j.io "
        "dan jaringan tidak memblokir port 7687."
    )


def retrieve_from_graph(
    entity: str,
    rel_type: str | None = None,
    limit: int = 25,
) -> str:
    """
    Ambil konteks relasi 1-hop langsung dari Neo4j AuraDB berdasarkan nama atau ID entitas
    (Gene, Compound, Disease, SideEffect).
    """
    entity = entity.strip()
    if not entity:
        return "Nama atau ID entitas kosong."

    cypher = """
    MATCH (n)
    WHERE (n:Gene OR n:Compound OR n:Disease OR n:SideEffect)
      AND (
        toLower(coalesce(n.name, "")) CONTAINS toLower($entity)
        OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
      )
    WITH n,
         CASE
           WHEN toLower(coalesce(n.name, "")) = toLower($entity)
                OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(coalesce(n.name, "")) ASC
    LIMIT 5
    MATCH (n)-[r]-(m)
    WHERE (m:Gene OR m:Compound OR m:Disease OR m:SideEffect)
      AND ($rel_type IS NULL OR toUpper(type(r)) = toUpper($rel_type))
    RETURN
      labels(n)[0] AS source_type,
      coalesce(n.name, toString(n.id)) AS source_name,
      toString(n.id) AS source_id,
      type(r) AS relation,
      startNode(r) = n AS is_outgoing,
      labels(m)[0] AS target_type,
      coalesce(m.name, toString(m.id)) AS target_name,
      toString(m.id) AS target_id
    LIMIT $limit
    """

    records = query_neo4j(
        cypher=cypher,
        entity=entity,
        rel_type=rel_type,
        limit=limit,
    )

    if not records:
        return (
            f"Tidak ditemukan data graph di Neo4j untuk entitas '{entity}'. "
            "Pastikan nama entitas menggunakan Bahasa Inggris (misal 'Fever', 'Aspirin', 'diabetes mellitus')."
        )

    lines = [f"Hasil graph Neo4j Hetionet untuk '{entity}':"]
    for rec in records:
        src = f"({rec['source_type']}: {rec['source_name']} [id={rec['source_id']}])"
        tgt = f"({rec['target_type']}: {rec['target_name']} [id={rec['target_id']}])"
        rel = rec["relation"]
        if rec["is_outgoing"]:
            lines.append(f"- {src} -[:{rel}]-> {tgt}")
        else:
            lines.append(f"- {tgt} -[:{rel}]-> {src}")

    return "\n".join(lines)


@tool
def search_hetionet_graph(
    entity: str,
    rel_type: str | None = None,
    limit: int = 25,
) -> str:
    """
    Cari relasi biomedis di knowledge graph Hetionet berdasarkan nama atau ID entitas
    (Gene, Compound, Disease, SideEffect).
    PENTING: Parameter 'entity' HARUS dalam Bahasa Inggris karena dataset Hetionet
    berbahasa Inggris (contoh: ubah 'demam' menjadi 'Fever', 'sakit kepala' menjadi 'Headache').
    Opsional filter rel_type: TREATS, PALLIATES, CAUSES, BINDS, ASSOCIATES, RESEMBLES.
    """
    return retrieve_from_graph(entity=entity, rel_type=rel_type, limit=limit)
