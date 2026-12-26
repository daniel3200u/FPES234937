import argparse
import bz2
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from neo4j import GraphDatabase

from configs.config import PROJECT_ROOT, require_neo4j_config

HETIONET_URL = (
    "https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2"
)
BZ2_PATH = PROJECT_ROOT / "hetionet-v1.0.json.bz2"
EXPECTED_SHA256 = "a342ab57e9073e6c02bb5e109d1f16917e6f933be4e5c77ebbaebfa26b984c19"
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


def chunked(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def to_rel_type(kind_str: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", kind_str.strip()).upper().strip("_")
    return cleaned or "RELATED_TO"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(output_path: Path = BZ2_PATH, verify: bool = True) -> Path:
    """Unduh hetionet-v1.0.json.bz2 bila belum tersedia dan verifikasi checksum SHA-256."""
    if output_path.exists():
        digest = sha256_file(output_path)
        if not verify or digest == EXPECTED_SHA256:
            print(f"Dataset terverifikasi: {output_path.resolve()} (SHA-256 cocok)")
            return output_path
        print(f"Peringatan: checksum tidak cocok ({digest}), mengunduh ulang...")

    print(f"Mengunduh Hetionet v1.0 dari:\n  {HETIONET_URL}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".part")

    with httpx.stream("GET", HETIONET_URL, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\rProgres: {downloaded / (1024 * 1024):.2f} MB ({pct:.1f}%)", end="")
    print()

    digest = sha256_file(tmp_path)
    if verify and digest != EXPECTED_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Verifikasi SHA-256 gagal! Diharapkan {EXPECTED_SHA256}, didapat {digest}."
        )

    tmp_path.replace(output_path)
    print(f"Unduhan selesai & terverifikasi: {output_path.resolve()}")
    return output_path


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unduh Hetionet v1.0, buat constraint, unggah simpul & relasi ke Neo4j AuraDB."
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Hanya mengunduh & memverifikasi dataset tanpa mengunggah ke Neo4j.",
    )
    args = parser.parse_args()

    dataset_path = ensure_dataset(BZ2_PATH)
    if args.download_only:
        return

    with bz2.open(dataset_path, "rt", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Kumpulkan simpul valid (4 label)
    valid_ids = set()
    nodes_by_label = defaultdict(list)
    for n in data["nodes"]:
        label = LABEL_MAP.get(n.get("kind"))
        if not label:
            continue
        node_id = str(n["identifier"])
        valid_ids.add((label, node_id))
        nodes_by_label[label].append(
            {
                "id": node_id,
                "name": str(n.get("name", node_id)),
                "source": str(n.get("data", {}).get("source", "")),
            }
        )

    # 2. Kumpulkan & saring relasi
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
            edges_by_group[(src_label, rel_type, tgt_label)].append(
                {
                    "src_id": src_id,
                    "tgt_id": tgt_id,
                    "source": e.get("data", {}).get("source", ""),
                }
            )
            total_edges += 1

    print(f"Total simpul siap masuk : {len(valid_ids):,}")
    for label, rows in nodes_by_label.items():
        print(f"  Node {label}: {len(rows):,}")

    print(f"Total relasi siap masuk : {total_edges:,} / 400,000")
    for group, rows in edges_by_group.items():
        print(f"  Edge {group}: {len(rows):,}")

    if total_edges == 0 or total_edges > 400000:
        raise ValueError(f"Jumlah relasi tidak valid untuk AuraDB Free: {total_edges}")

    driver = get_working_driver()
    try:
        with driver.session() as session:
            # 3. Buat constraint unik (otomatis membuat indeks pada properti id)
            for label in sorted(nodes_by_label.keys()):
                constraint_name = f"uniq_{label.lower()}_id"
                session.run(
                    f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
                ).consume()
                print(f"Constraint siap: {constraint_name} ({label}.id)")

            # 4. Unggah simpul secara idempoten (MERGE)
            for label, rows in nodes_by_label.items():
                for batch in chunked(rows, BATCH_SIZE):
                    session.run(
                        f"""
                        UNWIND $rows AS row
                        MERGE (n:{label} {{id: row.id}})
                        SET n.name = row.name,
                            n.source = row.source
                        """,
                        rows=batch,
                    ).consume()
                print(f"Selesai upload simpul {label}: {len(rows):,}")

            # 5. Unggah relasi secara idempoten (MERGE)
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
                        rows=batch,
                    ).consume()
                print(
                    f"Selesai upload ({src_label})-[:{rel_type}]->({tgt_label}): {len(rows):,}"
                )
    finally:
        driver.close()

    print("Migrasi selesai! Seluruh simpul, constraint, dan relasi tersimpan di Neo4j.")


if __name__ == "__main__":
    main()
