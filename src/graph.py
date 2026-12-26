from langchain_core.tools import tool
from neo4j import GraphDatabase
from configs.config import NEO4J_URI, require_neo4j_config

_ACTIVE_NEO4J_URI: str = NEO4J_URI

VALID_LABELS = {
    "gene": "Gene",
    "compound": "Compound",
    "drug": "Compound",
    "obat": "Compound",
    "disease": "Disease",
    "penyakit": "Disease",
    "sideeffect": "SideEffect",
    "side_effect": "SideEffect",
    "efeksamping": "SideEffect",
}

ENTITY_ALIASES = {
    "aspirin": "Acetylsalicylic acid",
    "asetosal": "Acetylsalicylic acid",
    "ibuprofen": "Ibuprofen",
    "paracetamol": "Acetaminophen",
    "parasetamol": "Acetaminophen",
    "tylenol": "Acetaminophen",
    "demam": "Fever",
    "mual": "Nausea",
    "sakit kepala": "Headache",
    "asma": "asthma",
    "asam urat": "gout",
    "migrain": "migraine",
    "hipertensi": "hypertension",
    "darah tinggi": "hypertension",
}


def normalize_entity_name(raw_entity: str) -> str:
    cleaned = raw_entity.strip()
    return ENTITY_ALIASES.get(cleaned.lower(), cleaned)


def query_neo4j(cypher: str, **params) -> list[dict]:
    """Query langsung ke Neo4j AuraDB (mencoba skema SSL/Bolt AuraDB jika neo4j+s gagal routing)."""
    global _ACTIVE_NEO4J_URI
    neo4j_uri, neo4j_user, neo4j_pass = require_neo4j_config()
    active_uri = _ACTIVE_NEO4J_URI or neo4j_uri

    candidate_uris = [active_uri]
    if "://" in active_uri:
        host_part = active_uri.split("://", 1)[1]
        for scheme in ("neo4j+s", "neo4j+ssc", "bolt+s", "bolt+ssc"):
            alt_uri = f"{scheme}://{host_part}"
            if alt_uri not in candidate_uris:
                candidate_uris.append(alt_uri)

    last_err: Exception | None = None
    for uri in candidate_uris:
        driver = GraphDatabase.driver(
            uri,
            auth=(neo4j_user, neo4j_pass),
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
    """Ambil konteks relasi langsung (1-hop) dari Neo4j AuraDB (hanya menampilkan nama entitas)."""
    entity = normalize_entity_name(entity)
    if not entity:
        return "Nama entitas kosong."

    cypher = """
    MATCH (n)
    WHERE (n:Gene OR n:Compound OR n:Disease OR n:SideEffect)
      AND n.name IS NOT NULL
      AND (
        toLower(n.name) CONTAINS toLower($entity)
        OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
      )
    WITH n,
         CASE
           WHEN toLower(n.name) = toLower($entity)
                OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(n.name) ASC
    LIMIT 5
    MATCH (n)-[r]-(m)
    WHERE (m:Gene OR m:Compound OR m:Disease OR m:SideEffect)
      AND m.name IS NOT NULL
      AND ($rel_type IS NULL OR toUpper(type(r)) = toUpper($rel_type))
    WITH n, r, m,
         CASE type(r)
           WHEN 'TREATS' THEN 0
           WHEN 'PALLIATES' THEN 1
           WHEN 'BINDS' THEN 2
           WHEN 'ASSOCIATES' THEN 3
           WHEN 'RESEMBLES' THEN 4
           ELSE 5
         END AS rel_priority
    ORDER BY rel_priority ASC, m.name ASC
    RETURN
      labels(n)[0] AS source_type,
      n.name AS source_name,
      type(r) AS relation,
      startNode(r) = n AS is_outgoing,
      labels(m)[0] AS target_type,
      m.name AS target_name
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
            "Pastikan menggunakan nama generik Bahasa Inggris DrugBank/Hetionet (misal 'Acetylsalicylic acid' untuk Aspirin, 'Fever', 'PTGS2')."
        )

    lines = [f"Hasil relasi langsung (1-hop) untuk '{entity}':"]
    for rec in records:
        src = f"({rec['source_type']}: {rec['source_name']})"
        tgt = f"({rec['target_type']}: {rec['target_name']})"
        rel = rec["relation"]
        if rec["is_outgoing"]:
            lines.append(f"- {src} -[:{rel}]-> {tgt}")
        else:
            lines.append(f"- {tgt} -[:{rel}]-> {src}")

    return "\n".join(lines)


def trace_compound_pathway(compound: str) -> str:
    """
    Telusuri profil lengkap sebuah Compound/obat di Neo4j (hanya menampilkan nama, tanpa ID):
    penyakit yang diobati (TREATS), penyakit yang diringankan (PALLIATES),
    target Gene (BINDS), obat serupa (RESEMBLES), dan contoh SideEffect (CAUSES).
    """
    compound = normalize_entity_name(compound)
    if not compound:
        return "Nama Compound/obat kosong."

    cypher = """
    MATCH (c:Compound)
    WHERE c.name IS NOT NULL
      AND (
        toLower(c.name) CONTAINS toLower($compound)
        OR toLower(coalesce(toString(c.id), "")) = toLower($compound)
      )
    WITH c,
         CASE
           WHEN toLower(c.name) = toLower($compound)
                OR toLower(coalesce(toString(c.id), "")) = toLower($compound)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(c.name) ASC
    LIMIT 1
    OPTIONAL MATCH (c)-[:TREATS]->(td:Disease) WHERE td.name IS NOT NULL
    WITH c, collect(DISTINCT td.name) AS treats_list
    OPTIONAL MATCH (c)-[:PALLIATES]->(pd:Disease) WHERE pd.name IS NOT NULL
    WITH c, treats_list, collect(DISTINCT pd.name) AS palliates_list
    OPTIONAL MATCH (c)-[:BINDS]->(g:Gene) WHERE g.name IS NOT NULL
    WITH c, treats_list, palliates_list, collect(DISTINCT g.name)[0..15] AS binds_genes
    OPTIONAL MATCH (c)-[:RESEMBLES]-(rc:Compound) WHERE rc.name IS NOT NULL
    WITH c, treats_list, palliates_list, binds_genes, collect(DISTINCT rc.name)[0..8] AS similar_compounds
    OPTIONAL MATCH (c)-[:CAUSES]->(se:SideEffect) WHERE se.name IS NOT NULL
    RETURN
      c.name AS compound_name,
      treats_list,
      palliates_list,
      binds_genes,
      similar_compounds,
      collect(DISTINCT se.name)[0..15] AS side_effects
    """

    records = query_neo4j(cypher, compound=compound)
    if not records:
        return (
            f"Tidak ditemukan Compound/obat '{compound}' di Neo4j. "
            "Gunakan nama generik obat dalam Bahasa Inggris/DrugBank (contoh: 'Acetylsalicylic acid' untuk Aspirin, 'Ibuprofen', 'Acetaminophen')."
        )

    rec = records[0]
    lines = [f"Profil Graf Neo4j Hetionet untuk Compound '{rec['compound_name']}':"]
    lines.append(
        f"- Mengobati langsung (TREATS) Disease      : {', '.join(rec['treats_list']) if rec['treats_list'] else 'tidak tercatat'}"
    )
    lines.append(
        f"- Meringankan gejala (PALLIATES) Disease   : {', '.join(rec['palliates_list']) if rec['palliates_list'] else 'tidak tercatat'}"
    )
    lines.append(
        f"- Mengikat target Gene (BINDS)             : {', '.join(rec['binds_genes']) if rec['binds_genes'] else 'tidak tercatat'}"
    )
    lines.append(
        f"- Senyawa/obat serupa (RESEMBLES)          : {', '.join(rec['similar_compounds']) if rec['similar_compounds'] else 'tidak tercatat'}"
    )
    lines.append(
        f"- Contoh efek samping (CAUSES SideEffect)  : {', '.join(rec['side_effects']) if rec['side_effects'] else 'tidak tercatat'}"
    )
    return "\n".join(lines)


def trace_gene_pathway(gene: str, limit: int = 10) -> str:
    """
    Telusuri rantai 2-3 hop mulai dari Gene (hanya menampilkan nama entitas, tanpa ID):
    (Gene) <-[:BINDS]- (Compound) -[:TREATS|PALLIATES]-> (Disease)
                                 └─[:CAUSES]-> (SideEffect)
    """
    gene = gene.strip()
    if not gene:
        return "Nama atau simbol Gene kosong."

    cypher = """
    MATCH (g:Gene)
    WHERE g.name IS NOT NULL
      AND (
        toLower(g.name) CONTAINS toLower($gene)
        OR toLower(coalesce(toString(g.id), "")) = toLower($gene)
      )
    WITH g,
         CASE
           WHEN toLower(g.name) = toLower($gene)
                OR toLower(coalesce(toString(g.id), "")) = toLower($gene)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(g.name) ASC
    LIMIT 1
    OPTIONAL MATCH (assoc_d:Disease)-[:ASSOCIATES]->(g)
    WHERE assoc_d.name IS NOT NULL
    WITH g, collect(DISTINCT assoc_d.name)[0..10] AS gene_diseases
    OPTIONAL MATCH (c:Compound)-[:BINDS]->(g)
    WHERE c.name IS NOT NULL
    OPTIONAL MATCH (c)-[tr:TREATS|PALLIATES]->(d:Disease)
    WHERE d.name IS NOT NULL
    WITH g, gene_diseases, c,
         collect(
           DISTINCT CASE
             WHEN d IS NOT NULL THEN type(tr) + ": " + d.name
             ELSE NULL
           END
         ) AS raw_treated
    WITH g, gene_diseases, c, [x IN raw_treated WHERE x IS NOT NULL] AS all_treated
    ORDER BY size(all_treated) DESC, coalesce(c.degree, 0) DESC, coalesce(c.name, "") ASC
    LIMIT $limit
    OPTIONAL MATCH (c)-[:CAUSES]->(se:SideEffect)
    WHERE se.name IS NOT NULL
    RETURN
      g.name AS gene_name,
      gene_diseases,
      c.name AS compound_name,
      all_treated[0..6] AS treated_diseases,
      [x IN collect(DISTINCT se.name) WHERE x IS NOT NULL][0..8] AS side_effects
    """

    records = query_neo4j(cypher, gene=gene, limit=int(limit))
    if not records:
        return (
            f"Tidak ditemukan Gene '{gene}' di Neo4j. "
            "Gunakan simbol gen standar Bahasa Inggris/HGNC (contoh: 'PTGS2', 'EGFR', 'TP53', 'DRD2', 'ADRB2')."
        )

    first = records[0]
    lines = [f"Rantai Multi-Hop untuk Gene '{first['gene_name']}':"]
    if first["gene_diseases"]:
        lines.append(
            f"  Penyakit yang berasosiasi langsung dengan gen ini: {', '.join(first['gene_diseases'])}"
        )

    has_compound = False
    for idx, rec in enumerate(records, start=1):
        if not rec["compound_name"]:
            continue
        has_compound = True
        diseases_str = (
            ", ".join(rec["treated_diseases"])
            if rec["treated_diseases"]
            else "tidak tercatat terapi langsung"
        )
        se_str = (
            ", ".join(rec["side_effects"])
            if rec["side_effects"]
            else "tidak tercatat efek samping di graph"
        )
        lines.append(
            f"{idx}. Compound pengikat (BINDS): {rec['compound_name']}\n"
            f"   -> Mengobati/meringankan Disease : {diseases_str}\n"
            f"   -> Menyebabkan SideEffect (CAUSES): {se_str}"
        )

    if not has_compound:
        lines.append("  Tidak ada Compound yang tercatat mengikat gen ini di graph.")

    return "\n".join(lines)


def trace_disease_pathway(disease: str, limit: int = 15) -> str:
    """
    Telusuri rantai 2-3 hop mulai dari Disease (hanya menampilkan nama entitas, tanpa ID):
    (Disease) -[:ASSOCIATES]-> (Gene) <-[:BINDS]- (Compound) -[:CAUSES]-> (SideEffect)
    """
    disease = normalize_entity_name(disease)
    if not disease:
        return "Nama Disease kosong."

    cypher = """
    MATCH (d:Disease)
    WHERE d.name IS NOT NULL
      AND (
        toLower(d.name) CONTAINS toLower($disease)
        OR toLower(coalesce(toString(d.id), "")) = toLower($disease)
      )
    WITH d,
         CASE
           WHEN toLower(d.name) = toLower($disease)
                OR toLower(coalesce(toString(d.id), "")) = toLower($disease)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(d.name) ASC
    LIMIT 1
    OPTIONAL MATCH (d)-[:ASSOCIATES]->(ag:Gene)
    WHERE ag.name IS NOT NULL
    WITH d, collect(DISTINCT ag.name)[0..12] AS assoc_genes
    OPTIONAL MATCH (c:Compound)-[tr:TREATS|PALLIATES]->(d)
    OPTIONAL MATCH (d)-[:ASSOCIATES]->(g:Gene)<-[:BINDS]-(c)
    WITH d, assoc_genes, c,
         collect(DISTINCT type(tr)) AS direct_therapies,
         collect(DISTINCT g.name) AS target_genes
    WHERE c IS NOT NULL AND c.name IS NOT NULL
    ORDER BY size(direct_therapies) DESC, size(target_genes) DESC, c.name ASC
    LIMIT $limit
    OPTIONAL MATCH (c)-[:CAUSES]->(se:SideEffect)
    WHERE se.name IS NOT NULL
    RETURN
      d.name AS disease_name,
      assoc_genes,
      c.name AS compound_name,
      [x IN direct_therapies WHERE x IS NOT NULL] AS therapies,
      [x IN target_genes WHERE x IS NOT NULL][0..6] AS shared_genes,
      [x IN collect(DISTINCT se.name) WHERE x IS NOT NULL][0..8] AS side_effects
    """

    records = query_neo4j(cypher, disease=disease, limit=int(limit))
    if not records:
        return (
            f"Tidak ditemukan rantai terapi/gen untuk Disease '{disease}' di Neo4j. "
            "Gunakan nama penyakit dalam Bahasa Inggris (contoh: 'diabetes mellitus', 'hypertension', 'asthma')."
        )

    first = records[0]
    lines = [f"Rantai Multi-Hop untuk Disease '{first['disease_name']}':"]
    if first["assoc_genes"]:
        lines.append(f"  Gene terkait (ASSOCIATES): {', '.join(first['assoc_genes'])}")

    for idx, rec in enumerate(records, start=1):
        therapy_str = ", ".join(rec["therapies"]) if rec["therapies"] else "kandidat via target gen"
        gene_str = ", ".join(rec["shared_genes"]) if rec["shared_genes"] else "-"
        se_str = ", ".join(rec["side_effects"]) if rec["side_effects"] else "tidak tercatat efek samping"
        lines.append(
            f"{idx}. Compound: {rec['compound_name']} ({therapy_str})\n"
            f"   -> Target Gene bersama    : {gene_str}\n"
            f"   -> Menyebabkan SideEffect : {se_str}"
        )

    return "\n".join(lines)


def find_path_between_entities(
    entity_a: str,
    entity_b: str,
    max_hops: int = 3,
    limit: int = 10,
) -> str:
    """Cari jalur hubungan multi-hop (1 s/d 3 hop) antara dua entitas (hanya menampilkan nama)."""
    entity_a = normalize_entity_name(entity_a)
    entity_b = normalize_entity_name(entity_b)
    if not entity_a or not entity_b:
        return "Kedua nama entitas (entity_a dan entity_b) harus diisi."

    hops = max(1, min(int(max_hops), 3))

    cypher = f"""
    MATCH (a)
    WHERE (a:Gene OR a:Compound OR a:Disease OR a:SideEffect)
      AND a.name IS NOT NULL
      AND (
        toLower(a.name) CONTAINS toLower($entity_a)
        OR toLower(coalesce(toString(a.id), "")) = toLower($entity_a)
      )
    WITH a,
         CASE
           WHEN toLower(a.name) = toLower($entity_a)
                OR toLower(coalesce(toString(a.id), "")) = toLower($entity_a)
           THEN 0 ELSE 1
         END AS rank_a
    ORDER BY rank_a ASC, size(a.name) ASC
    LIMIT 3
    MATCH (b)
    WHERE (b:Gene OR b:Compound OR b:Disease OR b:SideEffect)
      AND b.name IS NOT NULL
      AND elementId(a) <> elementId(b)
      AND (
        toLower(b.name) CONTAINS toLower($entity_b)
        OR toLower(coalesce(toString(b.id), "")) = toLower($entity_b)
      )
    WITH a, b,
         CASE
           WHEN toLower(b.name) = toLower($entity_b)
                OR toLower(coalesce(toString(b.id), "")) = toLower($entity_b)
           THEN 0 ELSE 1
         END AS rank_b
    ORDER BY rank_b ASC, size(b.name) ASC
    LIMIT 6
    MATCH p = allShortestPaths((a)-[*1..{hops}]-(b))
    WHERE ALL(n IN nodes(p) WHERE (n:Gene OR n:Compound OR n:Disease OR n:SideEffect) AND n.name IS NOT NULL)
    RETURN
      [n IN nodes(p) | {{
        label: labels(n)[0],
        name: n.name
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


def find_top_central_nodes(
    label: str = "Gene",
    metric: str = "degree",
    limit: int = 10,
) -> str:
    """
    Ambil Top-N entitas paling sentral berdasarkan Degree Centrality (Hub) atau
    Betweenness Centrality (Bridge). Hanya mengembalikan nama entitas (tanpa ID).
    """
    clean_key = label.strip().lower().replace(" ", "").replace("_", "")
    clean_label = VALID_LABELS.get(clean_key, "Gene")
    use_betweenness = "between" in metric.strip().lower()

    if use_betweenness:
        cypher = f"""
        MATCH (n:{clean_label})
        WHERE n.name IS NOT NULL AND n.betweenness IS NOT NULL
        RETURN
          n.name AS name,
          coalesce(n.degree, COUNT {{ (n)--() }}) AS degree,
          n.betweenness AS betweenness
        ORDER BY n.betweenness DESC, degree DESC
        LIMIT $limit
        """
        records = query_neo4j(cypher, limit=int(limit))
        if not records:
            return (
                f"Skor Betweenness Centrality untuk {clean_label} belum terisi di Neo4j. "
                "Jalankan 'python scripts/compute_metrics.py' satu kali untuk menghitung dan menyimpan skor Betweenness & Louvain."
            )
        lines = [f"Top {len(records)} {clean_label} dengan Betweenness Centrality (peran jembatan/bridge) tertinggi:"]
        for idx, rec in enumerate(records, start=1):
            lines.append(
                f"{idx}. {rec['name']} (skor betweenness: {rec['betweenness']:.6f}, jumlah koneksi: {rec['degree']})"
            )
        return "\n".join(lines)

    # Degree Centrality: langsung bekerja baik dengan n.degree maupun COUNT { (n)--() } murni Cypher
    cypher = f"""
    MATCH (n:{clean_label})
    WHERE n.name IS NOT NULL
    WITH n, coalesce(n.degree, COUNT {{ (n)--() }}) AS deg
    ORDER BY deg DESC, n.name ASC
    LIMIT $limit
    RETURN
      n.name AS name,
      deg AS degree
    """
    records = query_neo4j(cypher, limit=int(limit))
    if not records:
        return f"Tidak ditemukan data {clean_label} di Neo4j."

    lines = [f"Top {len(records)} {clean_label} dengan Degree Centrality (jumlah koneksi/Hub) tertinggi:"]
    for idx, rec in enumerate(records, start=1):
        lines.append(f"{idx}. {rec['name']} (total koneksi langsung: {rec['degree']})")
    return "\n".join(lines)


def find_similar_nodes(entity: str, limit: int = 10) -> str:
    """
    Cari entitas yang paling mirip menggunakan Jaccard Node Similarity di Neo4j
    berdasarkan irisan tetangga biologis bersama (hanya menampilkan nama entitas).
    """
    entity = normalize_entity_name(entity)
    if not entity:
        return "Nama entitas kosong."

    cypher = """
    MATCH (n)
    WHERE (n:Gene OR n:Compound OR n:Disease OR n:SideEffect)
      AND n.name IS NOT NULL
      AND (
        toLower(n.name) CONTAINS toLower($entity)
        OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
      )
    WITH n,
         CASE
           WHEN toLower(n.name) = toLower($entity)
                OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(n.name) ASC
    LIMIT 1
    MATCH (n)-[r1]-(shared)-[r2]-(m)
    WHERE labels(m) = labels(n)
      AND m.name IS NOT NULL
      AND shared.name IS NOT NULL
      AND elementId(m) <> elementId(n)
      AND (
        (n:SideEffect AND type(r1) = 'CAUSES' AND type(r2) = 'CAUSES')
        OR (
          NOT n:SideEffect
          AND type(r1) IN ['BINDS', 'TREATS', 'PALLIATES', 'ASSOCIATES']
          AND type(r2) IN ['BINDS', 'TREATS', 'PALLIATES', 'ASSOCIATES']
        )
      )
    WITH n, m,
         count(DISTINCT shared) AS intersection,
         collect(DISTINCT shared.name)[0..6] AS shared_names
    WITH n, m, intersection, shared_names,
         CASE
           WHEN n:SideEffect THEN COUNT { (n)-[:CAUSES]-() }
           ELSE COUNT { (n)-[:BINDS|TREATS|PALLIATES|ASSOCIATES]-() }
         END AS deg_n,
         CASE
           WHEN m:SideEffect THEN COUNT { (m)-[:CAUSES]-() }
           ELSE COUNT { (m)-[:BINDS|TREATS|PALLIATES|ASSOCIATES]-() }
         END AS deg_m
    WITH n, m, intersection, shared_names,
         CASE
           WHEN (deg_n + deg_m - intersection) > 0
           THEN toFloat(intersection) / toFloat(deg_n + deg_m - intersection)
           ELSE 0.0
         END AS jaccard
    ORDER BY jaccard DESC, intersection DESC, m.name ASC
    LIMIT $limit
    RETURN
      labels(n)[0] AS source_type,
      n.name AS source_name,
      m.name AS similar_name,
      jaccard,
      intersection,
      shared_names
    """

    records = query_neo4j(cypher, entity=entity, limit=int(limit))
    if not records:
        return (
            f"Tidak ditemukan entitas yang mirip secara profil graf dengan '{entity}'. "
            "Pastikan nama entitas menggunakan Bahasa Inggris (contoh: 'Ibuprofen', 'asthma', 'PTGS2')."
        )

    head = records[0]
    lines = [
        f"Top {len(records)} {head['source_type']} yang paling mirip dengan '{head['source_name']}' (Jaccard Node Similarity):"
    ]
    for idx, rec in enumerate(records, start=1):
        shared_str = ", ".join(rec["shared_names"])
        lines.append(
            f"{idx}. {rec['similar_name']} — skor kemiripan Jaccard: {rec['jaccard']:.3f} "
            f"({rec['intersection']} koneksi bersama, contoh: {shared_str})"
        )
    return "\n".join(lines)


def find_louvain_community_members(entity: str, limit: int = 15) -> str:
    """
    Cari anggota klaster/komunitas biologis (Louvain Community) dari suatu entitas
    di Neo4j (hanya menampilkan nama entitas, tanpa ID).
    """
    entity = normalize_entity_name(entity)
    if not entity:
        return "Nama entitas kosong."

    cypher = """
    MATCH (n)
    WHERE (n:Gene OR n:Compound OR n:Disease OR n:SideEffect)
      AND n.name IS NOT NULL
      AND (
        toLower(n.name) CONTAINS toLower($entity)
        OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
      )
    WITH n,
         CASE
           WHEN toLower(n.name) = toLower($entity)
                OR toLower(coalesce(toString(n.id), "")) = toLower($entity)
           THEN 0 ELSE 1
         END AS rank
    ORDER BY rank ASC, size(n.name) ASC
    LIMIT 1
    OPTIONAL MATCH (m)
    WHERE n.community_id IS NOT NULL
      AND (m:Gene OR m:Compound OR m:Disease OR m:SideEffect)
      AND m.name IS NOT NULL
      AND m.community_id = n.community_id
      AND elementId(m) <> elementId(n)
    WITH n, m, coalesce(m.degree, 0) AS deg
    ORDER BY deg DESC, coalesce(m.name, "") ASC
    LIMIT $limit
    RETURN
      labels(n)[0] AS target_type,
      n.name AS target_name,
      n.community_id AS community_id,
      CASE WHEN m IS NOT NULL THEN labels(m)[0] ELSE NULL END AS member_type,
      CASE WHEN m IS NOT NULL THEN m.name ELSE NULL END AS member_name,
      deg AS member_degree
    """

    records = query_neo4j(cypher, entity=entity, limit=int(limit))
    if not records:
        return (
            f"Entitas '{entity}' tidak ditemukan di Neo4j. "
            "Pastikan menggunakan nama Bahasa Inggris (contoh: 'asthma', 'Ibuprofen', 'PTGS2')."
        )

    head = records[0]
    if head["community_id"] is None:
        return (
            f"Entitas '{head['target_name']}' ditemukan, namun label Louvain Community belum tersimpan di Neo4j. "
            "Jalankan 'python scripts/compute_metrics.py' satu kali untuk menghitung dan menyimpan klaster Louvain."
        )

    lines = [
        f"Klaster Louvain Community untuk {head['target_type']} '{head['target_name']}' "
        f"(Komunitas #{head['community_id']}) — anggota paling sentral di ekosistem yang sama:"
    ]
    has_member = False
    for rec in records:
        if not rec["member_name"]:
            continue
        has_member = True
        lines.append(
            f"- ({rec['member_type']}) {rec['member_name']} (koneksi: {rec['member_degree']})"
        )

    if not has_member:
        lines.append("- Tidak ada anggota lain di komunitas ini.")

    return "\n".join(lines)


@tool
def search_hetionet_graph(
    entity: str,
    rel_type: str = "",
    limit: int = 25,
) -> str:
    """
    Cari relasi langsung (1-hop) di Neo4j Hetionet berdasarkan nama entitas
    (Gene, Compound, Disease, SideEffect).
    PENTING: Parameter 'entity' HARUS dalam Bahasa Inggris / nama generik DrugBank
    (contoh: 'Acetylsalicylic acid' untuk Aspirin, 'Acetaminophen' untuk Paracetamol, 'Ibuprofen', 'Fever').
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
def trace_disease_therapy_effect(disease: str, limit: int = 15) -> str:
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


@tool
def get_top_central_entities(
    label: str = "Gene",
    metric: str = "degree",
    limit: int = 10,
) -> str:
    """
    Tool Centrality untuk mencari entitas paling penting/sentral (Hub atau Jembatan/Bridge) di graf:
    - label : pilih 'Gene', 'Compound', 'Disease', atau 'SideEffect'.
    - metric: isi 'degree' untuk Degree Centrality (entitas paling banyak koneksi/Hub),
              atau 'betweenness' untuk Betweenness Centrality (entitas jembatan antar kelompok).
    """
    return find_top_central_nodes(label=label, metric=metric, limit=int(limit))


@tool
def find_similar_entities(entity: str, limit: int = 10) -> str:
    """
    Tool Node Similarity (Jaccard Similarity) untuk mencari obat, penyakit, gen, atau efek samping
    yang profil hubungan biologisnya paling mirip dengan 'entity' berdasarkan irisan tetangga bersama
    (misal untuk mencari rekomendasi obat alternatif yang target gennya mirip).
    PENTING: Parameter 'entity' HARUS dalam Bahasa Inggris / nama generik DrugBank (contoh: 'Ibuprofen', 'Acetylsalicylic acid', 'asthma', 'PTGS2').
    """
    return find_similar_nodes(entity=entity, limit=int(limit))


@tool
def get_entity_community(entity: str, limit: int = 15) -> str:
    """
    Tool Louvain Community Detection untuk melihat klaster/komunitas ekosistem biologis dari suatu entitas
    beserta daftar Gene, Compound, Disease, dan SideEffect utama yang berada di komunitas yang sama.
    PENTING: Parameter 'entity' HARUS dalam Bahasa Inggris (contoh: 'asthma', 'Ibuprofen', 'EGFR').
    """
    return find_louvain_community_members(entity=entity, limit=int(limit))


@tool
def trace_compound_effect(compound: str) -> str:
    """
    Tool profil lengkap untuk sebuah Compound/obat:
    Melacak Disease apa saja yang diobati (TREATS) dan diringankan (PALLIATES) oleh obat tersebut,
    target Gene yang diikat (BINDS), obat serupa (RESEMBLES), serta efek sampingnya (CAUSES).
    PENTING: Gunakan nama generik Bahasa Inggris/DrugBank (contoh: 'Acetylsalicylic acid' untuk Aspirin, 'Ibuprofen', 'Acetaminophen').
    """
    return trace_compound_pathway(compound=compound)


ALL_GRAPH_TOOLS = [
    search_hetionet_graph,
    trace_compound_effect,
    trace_gene_compound_effect,
    trace_disease_therapy_effect,
    find_multihop_connection,
    get_top_central_entities,
    find_similar_entities,
    get_entity_community,
]
