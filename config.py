import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
GOOGLE_GENAI_USE_VERTEXAI = os.getenv("GOOGLE_GENAI_USE_VERTEXAI")

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://700acbec.databases.neo4j.io")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "700acbec")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

DEFAULT_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze the Hetionet knowledge graph "
    "(Gene, Compound, Disease, SideEffect). "
    "PENTING: Semua nama entitas di database Hetionet menggunakan Bahasa Inggris "
    "(contoh: gunakan 'Fever' untuk demam, 'Nausea' untuk mual, 'Headache' untuk sakit kepala, "
    "'diabetes mellitus' untuk diabetes). Saat memanggil tool search_hetionet_graph, "
    "SELALU terjemahkan parameter entity ke Bahasa Inggris terlebih dahulu. "
    "Skema relasi di graph ini meliputi: (Compound)-[:TREATS|PALLIATES]->(Disease), "
    "(Compound)-[:CAUSES]->(SideEffect), (Compound)-[:BINDS]->(Gene), "
    "(Disease)-[:ASSOCIATES]->(Gene), serta RESEMBLES. "
    "(Mohon jawab dalam bahasa Indonesia yang jelas berdasarkan data graph)."
)
