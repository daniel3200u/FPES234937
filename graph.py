from langchain_core.tools import tool
from neo4j import GraphDatabase
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USERNAME

_ACTIVE_NEO4J_URI: str = NEO4J_URI


def query_neo4j(cypher: str, **params) -> list[dict]:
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
                records = [dict(rec) for rec in session.run(cypher, **params)]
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
    """Ambil konteks relasi langsung (1-hop) dari Neo4j AuraDB berdasarkan nama atau ID entitas."""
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
        cypher,
        entity=entity,
        rel_type=rel_type.strip() if rel_type else None,
        limit=int(limit),
    )

    if not records:
        return (
            f"Tidak ditemukan data graph di Neo4j untuk entitas '{entity}'. "
            "Pastikan nama entitas menggunakan Bahasa Inggris (misal 'Fever', 'Aspirin', 'PTGS2')."
        )

    lines = [f"Hasil 1-hop Neo4j Hetionet untuk '{entity}':"]
    for rec in records:
        src = f"({rec['source_type']}: {rec['source_name']} [id={rec['source_id']}])"
        tgt = f"({rec['target_type']}: {rec['target_name']} [id={rec['target_id']}])"
        rel = rec["relation"]
        if rec["is_outgoing"]:
            lines.append(f"- {src} -[:{rel}]-> {tgt}")
        else:
            lines.append(f"- {tgt} -[:{rel}]-> {src}")

    return "\n".join(lines)


def trace_gene_pathway(gene: str, limit: int = 10) -> str:
    """
    Telusuri rantai 2-3 hop mulai dari Gene:
    (Gene) <-[:BINDS]- (Compound) -[:TREATS|PALLIATES]-> (Disease)
                                 └─[:CAUSES]-> (SideEffect)
    beserta Disease yang berasosiasi langsung dengan Gene tersebut.
    """
    gene = gene.strip()
    if not gene:
        return "Nama atau simbol Gene kosong."

    cypher = """
    MATCH (g:Gene)
    WHERE toLower(coalesce(g.name, "")) CONTAINS toLower($gene)
       OR toLower(coalesce(toString(g.id), "")) = toLower($gene)
    WITH g,
         CASE
           WHEN toLower(coalesce(g.name, "")) = toLower($gene)
                OR toLower(coalesce(toString(g.id), "")) = toLower($gene)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(coalesce(g.name, "")) ASC
    LIMIT 1
    OPTIONAL MATCH (assoc_d:Disease)-[:ASSOCIATES]->(g)
    WITH g, collect(DISTINCT coalesce(assoc_d.name, toString(assoc_d.id)))[0..10] AS gene_diseases
    OPTIONAL MATCH (c:Compound)-[:BINDS]->(g)
    OPTIONAL MATCH (c)-[tr:TREATS|PALLIATES]->(d:Disease)
    WITH g, gene_diseases, c,
         collect(
           DISTINCT CASE
             WHEN d IS NOT NULL THEN type(tr) + ": " + coalesce(d.name, toString(d.id))
             ELSE NULL
           END
         ) AS raw_treated
    WITH g, gene_diseases, c, [x IN raw_treated WHERE x IS NOT NULL] AS all_treated
    ORDER BY size(all_treated) DESC, coalesce(c.name, "") ASC
    LIMIT $limit
    OPTIONAL MATCH (c)-[:CAUSES]->(se:SideEffect)
    RETURN
      coalesce(g.name, toString(g.id)) AS gene_name,
      toString(g.id) AS gene_id,
      gene_diseases,
      CASE WHEN c IS NOT NULL THEN coalesce(c.name, toString(c.id)) ELSE NULL END AS compound_name,
      CASE WHEN c IS NOT NULL THEN toString(c.id) ELSE NULL END AS compound_id,
      all_treated[0..6] AS treated_diseases,
      [x IN collect(DISTINCT coalesce(se.name, toString(se.id))) WHERE x IS NOT NULL][0..8] AS side_effects
    """

    records = query_neo4j(cypher, gene=gene, limit=int(limit))
    if not records:
        return (
            f"Tidak ditemukan Gene '{gene}' di Neo4j. "
            "Gunakan simbol gen standar HGNC/Entrez (contoh: 'PTGS2', 'EGFR', 'TP53', 'DRD2', 'ADRB2')."
        )

    first = records[0]
    lines = [
        f"Rantai Multi-Hop untuk Gene '{first['gene_name']}' [id={first['gene_id']}]:",
    ]
    if first["gene_diseases"]:
        lines.append(
            f"  Penyakit yang berasosiasi langsung dengan gen ini (ASSOCIATES): {', '.join(first['gene_diseases'])}"
        )

    has_compound = False
    for idx, rec in enumerate(records, start=1):
        if not rec["compound_name"]:
            continue
        has_compound = True
        diseases_str = (
            ", ".join(rec["treated_diseases"])
            if rec["treated_diseases"]
            else "tidak tercatat relasi TREATS/PALLIATES langsung"
        )
        se_str = (
            ", ".join(rec["side_effects"])
            if rec["side_effects"]
            else "tidak tercatat efek samping di graph"
        )
        lines.append(
            f"{idx}. Compound pengikat (BINDS): {rec['compound_name']} [id={rec['compound_id']}]\n"
            f"   -> Mengobati/meringankan Disease : {diseases_str}\n"
            f"   -> Menyebabkan SideEffect (CAUSES): {se_str}"
        )

    if not has_compound:
        lines.append("  Tidak ada Compound yang tercatat mengikat (BINDS) gen ini di graph.")

    return "\n".join(lines)


def trace_disease_pathway(disease: str, limit: int = 10) -> str:
    """
    Telusuri rantai 2-3 hop mulai dari Disease:
    (Disease) -[:ASSOCIATES]-> (Gene) <-[:BINDS]- (Compound) -[:CAUSES]-> (SideEffect)
    serta obat yang langsung mengobati (TREATS/PALLIATES) penyakit tersebut beserta efek sampingnya.
    """
    disease = disease.strip()
    if not disease:
        return "Nama Disease kosong."

    cypher = """
    MATCH (d:Disease)
    WHERE toLower(coalesce(d.name, "")) CONTAINS toLower($disease)
       OR toLower(coalesce(toString(d.id), "")) = toLower($disease)
    WITH d,
         CASE
           WHEN toLower(coalesce(d.name, "")) = toLower($disease)
                OR toLower(coalesce(toString(d.id), "")) = toLower($disease)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(coalesce(d.name, "")) ASC
    LIMIT 1
    OPTIONAL MATCH (d)-[:ASSOCIATES]->(ag:Gene)
    WITH d, collect(DISTINCT coalesce(ag.name, toString(ag.id)))[0..12] AS assoc_genes
    OPTIONAL MATCH (c:Compound)-[tr:TREATS|PALLIATES]->(d)
    OPTIONAL MATCH (d)-[:ASSOCIATES]->(g:Gene)<-[:BINDS]-(c)
    WITH d, assoc_genes, c,
         collect(DISTINCT type(tr)) AS direct_therapies,
         collect(DISTINCT coalesce(g.name, toString(g.id))) AS target_genes
    WHERE c IS NOT NULL
    ORDER BY size(direct_therapies) DESC, size(target_genes) DESC, coalesce(c.name, "") ASC
    LIMIT $limit
    OPTIONAL MATCH (c)-[:CAUSES]->(se:SideEffect)
    RETURN
      coalesce(d.name, toString(d.id)) AS disease_name,
      toString(d.id) AS disease_id,
      assoc_genes,
      coalesce(c.name, toString(c.id)) AS compound_name,
      toString(c.id) AS compound_id,
      [x IN direct_therapies WHERE x IS NOT NULL] AS therapies,
      [x IN target_genes WHERE x IS NOT NULL][0..6] AS shared_genes,
      [x IN collect(DISTINCT coalesce(se.name, toString(se.id))) WHERE x IS NOT NULL][0..8] AS side_effects
    """

    records = query_neo4j(cypher, disease=disease, limit=int(limit))
    if not records:
        return (
            f"Tidak ditemukan rantai terapi/gen untuk Disease '{disease}' di Neo4j. "
            "Gunakan nama penyakit dalam Bahasa Inggris (contoh: 'diabetes mellitus', 'hypertension', 'asthma')."
        )

    first = records[0]
    lines = [
        f"Rantai Multi-Hop untuk Disease '{first['disease_name']}' [id={first['disease_id']}]:"
    ]
    if first["assoc_genes"]:
        lines.append(f"  Gene terkait (ASSOCIATES): {', '.join(first['assoc_genes'])}")

    for idx, rec in enumerate(records, start=1):
        therapy_str = ", ".join(rec["therapies"]) if rec["therapies"] else " belum tercatat TREATS langsung"
        gene_str = ", ".join(rec["shared_genes"]) if rec["shared_genes"] else "-"
        se_str = ", ".join(rec["side_effects"]) if rec["side_effects"] else "tidak tercatat efek samping"
        lines.append(
            f"{idx}. Compound: {rec['compound_name']} [id={rec['compound_id']}] (Relasi terapi: {therapy_str})\n"
            f"   -> Target Gene bersama (BINDS & ASSOCIATES): {gene_str}\n"
            f"   -> Menyebabkan SideEffect (CAUSES)         : {se_str}"
        )

    return "\n".join(lines)


def find_path_between_entities(
    entity_a: str,
    entity_b: str,
    max_hops: int = 3,
    limit: int = 10,
) -> str:
    """Cari jalur hubungan multi-hop (1 s/d 3 hop) antara dua entitas apa saja di Neo4j Hetionet."""
    entity_a = entity_a.strip()
    entity_b = entity_b.strip()
    if not entity_a or not entity_b:
        return "Kedua nama entitas (entity_a dan entity_b) harus diisi."

    hops = max(1, min(int(max_hops), 3))

    cypher = f"""
    MATCH (a)
    WHERE (a:Gene OR a:Compound OR a:Disease OR a:SideEffect)
      AND (
        toLower(coalesce(a.name, "")) CONTAINS toLower($entity_a)
        OR toLower(coalesce(toString(a.id), "")) = toLower($entity_a)
      )
    WITH a,
         CASE
           WHEN toLower(coalesce(a.name, "")) = toLower($entity_a)
                OR toLower(coalesce(toString(a.id), "")) = toLower($entity_a)
           THEN 0 ELSE 1
         END AS rank_a
    ORDER BY rank_a ASC, size(coalesce(a.name, "")) ASC
    LIMIT 3
    MATCH (b)
    WHERE (b:Gene OR b:Compound OR b:Disease OR b:SideEffect)
      AND elementId(a) <> elementId(b)
      AND (
        toLower(coalesce(b.name, "")) CONTAINS toLower($entity_b)
        OR toLower(coalesce(toString(b.id), "")) = toLower($entity_b)
      )
    WITH a, b,
         CASE
           WHEN toLower(coalesce(b.name, "")) = toLower($entity_b)
                OR toLower(coalesce(toString(b.id), "")) = toLower($entity_b)
           THEN 0 ELSE 1
         END AS rank_b
    ORDER BY rank_b ASC, size(coalesce(b.name, "")) ASC
    LIMIT 6
    MATCH p = allShortestPaths((a)-[*1..{hops}]-(b))
    WHERE ALL(n IN nodes(p) WHERE n:Gene OR n:Compound OR n:Disease OR n:SideEffect)
    RETURN
      [n IN nodes(p) | {{
        label: labels(n)[0],
        name: coalesce(n.name, toString(n.id)),
        id: toString(n.id)
      }}] AS path_nodes,
      [idx IN range(0, size(relationships(p)) - 1) | {{
        type: type(relationships(p)[idx]),
        forward: startNode(relationships(p)[idx]) = nodes(p)[idx]
      }}] AS path_rels
    LIMIT $limit
    """

    records = query_neo4j(
        cypher,
        entity_a=entity_a,
        entity_b=entity_b,
        limit=int(limit),
    )

    if not records:
        return (
            f"Tidak ditemukan jalur hubungan <= {hops} hop antara '{entity_a}' dan '{entity_b}'. "
            "Pastikan kedua nama entitas menggunakan Bahasa Inggris."
        )

    lines = [f"Jalur hubungan multi-hop (maks {hops} hop) antara '{entity_a}' dan '{entity_b}':"]
    for rec in records:
        p_nodes = rec["path_nodes"]
        p_rels = rec["path_rels"]
        parts = [f"({p_nodes[0]['label']}: {p_nodes[0]['name']})"]
        for idx, rel in enumerate(p_rels):
            arrow = f"-[:{rel['type']}]->" if rel["forward"] else f"<-[:{rel['type']}]-"
            nxt = p_nodes[idx + 1]
            parts.append(f"{arrow} ({nxt['label']}: {nxt['name']})")
        lines.append(f"- {' '.join(parts)}")

    return "\n".join(lines)


@tool
def search_hetionet_graph(
    entity: str,
    rel_type: str = "",
    limit: int = 25,
) -> str:
    """
    Cari relasi langsung (1-hop) di Neo4j Hetionet berdasarkan nama atau ID entitas
    (Gene, Compound, Disease, SideEffect).
    PENTING: Parameter 'entity' HARUS dalam Bahasa Inggris (contoh: 'Fever', 'Aspirin').
    Kosongkan rel_type ('') untuk semua relasi, atau isi: TREATS, PALLIATES, CAUSES, BINDS, ASSOCIATES, RESEMBLES.
    """
    cleaned_rel = rel_type.strip() if rel_type else None
    return retrieve_from_graph(entity=entity, rel_type=cleaned_rel, limit=int(limit))


@tool
def trace_gene_compound_effect(gene: str, limit: int = 10) -> str:
    """
    Tool multi-hop (2-3 hop) mulai dari sebuah Gene:
    Melacak Compound/obat apa saja yang mengikat (BINDS) Gene tersebut, lalu dari Compound itu
    melacak Disease apa yang bisa diobati (TREATS/PALLIATES) serta SideEffect apa yang ditimbulkannya (CAUSES).
    PENTING: Gunakan simbol Gene standar Bahasa Inggris/HGNC (contoh: 'PTGS2', 'EGFR', 'TP53', 'DRD2', 'ADRB2').
    """
    return trace_gene_pathway(gene=gene, limit=int(limit))


@tool
def trace_disease_therapy_effect(disease: str, limit: int = 10) -> str:
    """
    Tool multi-hop (2-3 hop) mulai dari sebuah Disease (penyakit):
    Melacak Gene yang berasosiasi dengan Disease tersebut, Compound/obat yang mengobatinya (TREATS/PALLIATES)
    serta menargetkan Gene terkait, sekaligus daftar SideEffect (CAUSES) dari masing-masing obat itu.
    PENTING: Parameter 'disease' HARUS dalam Bahasa Inggris (contoh: 'diabetes mellitus', 'asthma', 'hypertension').
    """
    return trace_disease_pathway(disease=disease, limit=int(limit))


@tool
def find_multihop_connection(
    entity_a: str,
    entity_b: str,
    max_hops: int = 3,
    limit: int = 10,
) -> str:
    """
    Tool multi-hop (1 s/d 3 hop) untuk mencari jalur hubungan terpendek antara DUA entitas
    (misal antara Gene dan SideEffect, antara Compound dan Disease, atau antar dua Disease).
    PENTING: Kedua parameter 'entity_a' dan 'entity_b' HARUS dalam Bahasa Inggris.
    """
    return find_path_between_entities(
        entity_a=entity_a,
        entity_b=entity_b,
        max_hops=int(max_hops),
        limit=int(limit),
    )


ALL_GRAPH_TOOLS = [
    search_hetionet_graph,
    trace_gene_compound_effect,
    trace_disease_therapy_effect,
    find_multihop_connection,
]
