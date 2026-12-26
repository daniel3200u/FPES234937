import hashlib
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _normalize_base_url(raw_url: str | None) -> str | None:
    if not raw_url:
        return None
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return None
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# Sumber konfigurasi eksperimen tunggal (dipakai bersama oleh Baseline, GraphRAG, dan Judge)
GENERATOR_CONFIG: dict = {
    "model": "Qwen/Qwen3-8B-AWQ",
    "temperature": 0.0,
    "max_tokens": 1024,
    "seed": 42,
}

JUDGE_CONFIG: dict = {
    "model": "auto",
    "temperature": 0.0,
    "max_tokens": 512,
    "seed": 42,
}

EVAL_CONFIG: dict = {
    "questions_file": "json_data/eval_questions.json",
    "results_file": "json_data/eval_results.json",
    "judge_results_file": "json_data/judge_results.json",
    "per_question_csv": "results/per_question.csv",
    "calls_log_file": "results/logs/calls.jsonl",
    "shuffle_seed": 42,
    "fallback_tokenizer": "cl100k_base",
}

# vLLM umumnya tidak mewajibkan API key (cukup "EMPTY"), kecuali diset via --api-key di Kaggle
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "EMPTY"
OPENAI_BASE_URL = _normalize_base_url(os.getenv("OPENAI_BASE_URL"))
LLM_JUDGE_URL = _normalize_base_url(os.getenv("LLM_JUDGE_URL"))
LLM_MODEL = os.getenv("LLM_MODEL", GENERATOR_CONFIG["model"]).strip() or "auto"

# Kredensial Neo4j wajib berasal dari variabel lingkungan (.env) — tidak ada default hardcoded
NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "").strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "").strip()


def require_neo4j_config() -> tuple[str, str, str]:
    """Pastikan kredensial Neo4j sudah diset di .env sebelum membuka koneksi."""
    missing = [
        name
        for name, val in (
            ("NEO4J_URI", NEO4J_URI),
            ("NEO4J_USERNAME", NEO4J_USERNAME),
            ("NEO4J_PASSWORD", NEO4J_PASSWORD),
        )
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"Konfigurasi Neo4j belum lengkap di file .env: {', '.join(missing)}. "
            "Salin .env.example menjadi .env dan isi kredensial Neo4j AuraDB Anda."
        )
    return NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD


# Prompt dasar IDENTIK untuk konfigurasi Tanpa RAG (baseline) dan Dengan GraphRAG
BASE_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze biomedical concepts "
    "(Gene, Compound, Disease, SideEffect).\n"
    "ATURAN OUTPUT KE USER: Jawab secara akurat dan faktual, jangan mengarang fakta. "
    "Selalu jawab dalam Bahasa Indonesia yang jelas dalam bentuk paragraf, "
    "tampilkan nama entitasnya saja tanpa kode ID database, dan artikan istilah "
    "entitas biomedis berbahasa Inggris ke dalam Bahasa Indonesia."
)

# Instruksi tambahan khusus retrieval GraphRAG (hanya digabungkan pada mode GraphRAG)
RETRIEVAL_INSTRUCTIONS = (
    "INSTRUKSI KHUSUS GRAPHRAG HETIONET:\n"
    "Semua nama entitas di database Hetionet menggunakan Bahasa Inggris & nama generik DrugBank "
    "(contoh: gunakan 'Acetylsalicylic acid' untuk Aspirin, 'Acetaminophen' untuk Paracetamol, "
    "'Fever' untuk demam, 'Nausea' untuk mual, 'Headache' untuk sakit kepala, "
    "'diabetes mellitus' untuk diabetes, atau simbol gen seperti 'PTGS2', 'EGFR', 'BRAF').\n"
    "Saat memanggil tool graph apa pun, SELALU terjemahkan parameter entitas ke Bahasa Inggris terlebih dahulu.\n"
    "Pilih tool yang paling sesuai:\n"
    "1. trace_compound_effect: profil lengkap suatu Compound/obat (Disease yang diobati TREATS/PALLIATES, target Gene, obat mirip, & SideEffect).\n"
    "2. trace_gene_compound_effect: rantai multi-hop dari suatu Gene -> Compound pengikat -> Disease yang diobati -> SideEffect.\n"
    "3. trace_disease_therapy_effect: rantai multi-hop dari suatu Disease -> Gene terkait & Compound terapi -> SideEffect.\n"
    "4. find_multihop_connection: jalur hubungan 1-3 hop antara DUA entitas.\n"
    "5. get_top_central_entities: mencari entitas paling sentral berdasarkan Degree Centrality (Hub) atau Betweenness Centrality (Bridge).\n"
    "6. find_similar_entities: mencari obat/penyakit/gen paling mirip memakai Jaccard Node Similarity.\n"
    "7. get_entity_community: melihat klaster/komunitas biologis (Louvain Community) dari suatu entitas.\n"
    "8. search_hetionet_graph: pencarian relasi langsung (1-hop) satu entitas.\n"
    "Jawab HANYA berdasarkan fakta dari hasil graph Neo4j (JANGAN mengarang fakta di luar hasil graph) "
    "dan jangan sebutkan nama tool internal kepada pengguna."
)

DEFAULT_SYSTEM_PROMPT = f"{BASE_SYSTEM_PROMPT}\n\n{RETRIEVAL_INSTRUCTIONS}"

# Prompt LLM-as-a-Judge simetris & buta (Lampiran C)
JUDGE_SYSTEM_PROMPT = (
    "Anda adalah penilai. Nilai apakah JAWABAN MODEL setara maknanya dengan salah satu JAWABAN EMAS untuk PERTANYAAN.\n"
    "Aturan: sinonim, terjemahan Bahasa Indonesia-Inggris, singkatan, dan perbedaan format penulisan dianggap benar; "
    "jawaban yang kurang pada poin inti, salah, atau menambah fakta yang bertentangan dengan JAWABAN EMAS dianggap salah. "
    "Jangan menilai gaya bahasa.\n"
    'Keluaran hanya JSON: {"verdict": "benar" | "salah", "reason": "satu kalimat"}'
)
