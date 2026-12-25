import os
from dotenv import load_dotenv

load_dotenv()


def _normalize_base_url(raw_url: str | None) -> str | None:
    if not raw_url:
        return None
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return None
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


# vLLM umumnya tidak mewajibkan API key (cukup "EMPTY"), kecuali diset via --api-key di Kaggle
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "EMPTY"
OPENAI_BASE_URL = _normalize_base_url(os.getenv("OPENAI_BASE_URL"))
LLM_JUDGE_URL = _normalize_base_url(os.getenv("LLM_JUDGE_URL"))
LLM_MODEL = os.getenv("LLM_MODEL", "auto").strip() or "auto"

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://700acbec.databases.neo4j.io")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "700acbec")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

DEFAULT_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze the Hetionet knowledge graph "
    "(Gene, Compound, Disease, SideEffect). "
    "PENTING: Semua nama entitas di database Hetionet menggunakan Bahasa Inggris & nama generik DrugBank "
    "(contoh: gunakan 'Acetylsalicylic acid' untuk Aspirin, 'Acetaminophen' untuk Paracetamol, "
    "'Fever' untuk demam, 'Nausea' untuk mual, 'Headache' untuk sakit kepala, "
    "'diabetes mellitus' untuk diabetes, atau simbol gen seperti 'PTGS2', 'EGFR'). "
    "Saat memanggil tool graph apa pun, SELALU terjemahkan parameter entitas ke Bahasa Inggris terlebih dahulu. "
    "Pilih tool yang paling sesuai:\n"
    "1. trace_compound_effect: profil lengkap suatu Compound/obat (Disease yang diobati TREATS/PALLIATES, target Gene, obat mirip, & SideEffect).\n"
    "2. trace_gene_compound_effect: rantai multi-hop dari suatu Gene -> Compound pengikat -> Disease yang diobati -> SideEffect.\n"
    "3. trace_disease_therapy_effect: rantai multi-hop dari suatu Disease -> Gene terkait & Compound terapi -> SideEffect.\n"
    "4. find_multihop_connection: jalur hubungan 1-3 hop antara DUA entitas.\n"
    "5. get_top_central_entities: mencari entitas paling sentral berdasarkan Degree Centrality (Hub) atau Betweenness Centrality (Bridge).\n"
    "6. find_similar_entities: mencari obat/penyakit/gen paling mirip memakai Jaccard Node Similarity.\n"
    "7. get_entity_community: melihat klaster/komunitas biologis (Louvain Community) dari suatu entitas.\n"
    "8. search_hetionet_graph: pencarian relasi langsung (1-hop) satu entitas.\n"
    "ATURAN OUTPUT KE USER: Jawab HANYA berdasarkan fakta dari hasil graph Neo4j (JANGAN mengarang fakta di luar hasil graph). "
    "Selalu jawab dalam Bahasa Indonesia yang jelas, tampilkan NAMA entitasnya saja (JANGAN menampilkan kode ID database kepada user), "
    "artikan nama entitas dalam bahasa inggris dan jangan sebutkan tool yang sesuai tapi jawab dalam paragraf."
)
