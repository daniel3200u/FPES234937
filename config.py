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
LLM_MODEL = os.getenv("LLM_MODEL", "auto").strip() or "auto"

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://700acbec.databases.neo4j.io")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "700acbec")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

DEFAULT_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze the Hetionet knowledge graph "
    "(Gene, Compound, Disease, SideEffect). "
    "PENTING: Semua nama entitas di database Hetionet menggunakan Bahasa Inggris "
    "(contoh: gunakan 'Fever' untuk demam, 'Nausea' untuk mual, 'Headache' untuk sakit kepala, "
    "'diabetes mellitus' untuk diabetes, atau simbol gen seperti 'PTGS2', 'EGFR'). "
    "Saat memanggil tool graph apa pun, SELALU terjemahkan parameter entitas ke Bahasa Inggris terlebih dahulu. "
    "Pilih tool yang paling sesuai:\n"
    "1. trace_gene_compound_effect: jika ditanya rantai multi-hop dari suatu Gene -> Compound pengikat -> Disease yang diobati -> SideEffect.\n"
    "2. trace_disease_therapy_effect: jika ditanya rantai multi-hop dari suatu Disease -> Gene terkait & Compound terapi -> SideEffect.\n"
    "3. find_multihop_connection: jika ditanya hubungan/jalur 2-3 hop antara DUA entitas tertentu.\n"
    "4. search_hetionet_graph: untuk pencarian relasi langsung (1-hop) satu entitas.\n"
    "(Mohon selalu jawab dalam bahasa Indonesia yang jelas dan terstruktur berdasarkan data graph)."
)
