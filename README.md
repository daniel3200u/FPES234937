# Hetionet Biomedical Knowledge Graph — Agentic GraphRAG

Sistem tanya-jawab biomedis berbasis **Agentic Multi-Hop GraphRAG** menggunakan **Knowledge Graph Hetionet v1.0** pada **Neo4j AuraDB**, diorkestrasi dengan **LangChain**, model **vLLM (`Qwen/Qwen3-8B-AWQ`)** pada GPU Kaggle, evaluator **LLM-as-a-Judge (`JudgeLRM-8B`)**, serta antarmuka web **Streamlit**.

---

## Arsitektur Pipeline

```mermaid
flowchart TD
    subgraph Offline["Pipeline 1 (Offline): Konstruksi & Pengayaan Graf"]
        D["Hetionet v1.0 (.json.bz2)\nAuto-download & SHA-256"] --> E["Constraint, 28.368 Simpul,\n& 171.312 Relasi (scripts/migrate.py)"]
        E --> M["Prakomputasi Degree, Betweenness, Louvain\n(scripts/compute_metrics.py)"]
        M --> DB[("Neo4j AuraDB\n28.368 Simpul, 171.312 Relasi")]
    end

    subgraph Online["Pipeline 2 (Online): Retrieval, Generasi, & Evaluasi"]
        Q["Pertanyaan Pengguna /\n5 Pertanyaan Uji (json_data/eval_questions.json)"]
        Q -->|"GraphRAG (src/llm.py)"| AG["LangChain Agent + 8 Tool Cypher\n(temperature=0.0, max_tokens=1024, seed=42)"]
        Q -->|"Tanpa RAG (src/baseline_llm.py)"| BL["Baseline LLM Murni\n(temperature=0.0, max_tokens=1024, seed=42)"]
        AG <-->|"Cypher 1-3 Hop & Metrik (src/graph.py)"| DB
        AG --> EV["scripts/evaluate.py\n(API Usage & results/logs/calls.jsonl)"]
        BL --> EV
        EV --> JG["scripts/judge.py (Blind & Acak, JudgeLRM-8B, temp=0.0)\n--> results/per_question.csv, Tabel 1 & 2"]
    end
```

---

## Fitur Utama
- **4 Entitas Biomedis Terkurasi:** `Gene` (20.945), `SideEffect` (5.734), `Compound` (1.552), dan `Disease` (137) — total **28.368 simpul** dan **171.312 relasi**.
- **8 Tool Retrieval & Algoritma Graf di Neo4j (`src/graph.py`):**
  1. `search_hetionet_graph` — Pencarian relasi langsung (*1-hop ego-network*).
  2. `trace_compound_effect` — Profil farmakologi lengkap sebuah obat (`TREATS`, `PALLIATES`, `BINDS`, `RESEMBLES`, `CAUSES`).
  3. `trace_gene_compound_effect` — Penelusuran *metapath* 2–3 hop dari `Gene -> Compound -> Disease & SideEffect` (`limit=10`).
  4. `trace_disease_therapy_effect` — Penelusuran *metapath* 2–3 hop dari `Disease -> Gene & Compound -> SideEffect` (`limit=15`).
  5. `find_multihop_connection` — Pencarian jalur terpendek (`allShortestPaths`, 1–3 hop) antar dua entitas.
  6. `get_top_central_entities` — Pemeringkatan *Hub* (**Degree Centrality**) & *Bridge* (**Betweenness Centrality**).
  7. `find_similar_entities` — Kemiripan profil biologis berbasis **Jaccard Node Similarity**.
  8. `get_entity_community` — Eksplorasi klaster ekosistem biologis berbasis **Louvain Community Detection**.
- **Evaluasi Terkontrol & Otomatis:**
  - Parameter dekoding & prompt dasar identik (`configs/config.py`) untuk **Tanpa RAG** vs **Dengan GraphRAG**.
  - Penghitungan token menggunakan metadata `usage` API (`prompt_tokens`, `completion_tokens`) terakumulasi di seluruh panggilan LLM (`src/llm.py`, cadangan `tiktoken`), plus log panggilan di `results/logs/calls.jsonl`.
  - Penilaian **EM** (normalisasi ala SQuAD) dan **Accuracy** oleh **LLM-as-a-Judge** secara **buta dan diacak**, sekaligus pembuatan otomatis `results/per_question.csv`, Tabel 1, dan Tabel 2 (`scripts/judge.py`).

---

## Struktur Repositori

```text
FPES234937/
├── configs/
│   └── config.py                  # Loader .env, parameter dekoding, & prompt generator/judge
├── src/
│   ├── graph.py                   # Koneksi Neo4j AuraDB, kamus alias, & 8 tool Cypher
│   ├── llm.py                     # ChatOpenAI, LangChain Agent, fallback, token API & logger
│   └── baseline_llm.py            # Pembanding LLM murni Tanpa RAG (CLI & fungsi evaluasi)
├── scripts/
│   ├── migrate.py                 # Unduh & cek SHA-256 dataset, constraint, upload simpul & relasi
│   ├── compute_metrics.py         # Prakomputasi Degree, Betweenness, & Louvain ke Neo4j
│   ├── evaluate.py                # Evaluasi 5 pertanyaan (Tanpa RAG vs GraphRAG) + log token
│   └── judge.py                   # EM (SQuAD) & Judge buta/acak + pembuat CSV & Tabel 1–2
├── json_data/
│   ├── eval_questions.json        # Daftar ID 5 pertanyaan uji & gold_answers
│   ├── eval_results.json          # Hasil evaluasi model & ringkasan token
│   └── judge_results.json         # Hasil penilaian LLM-as-a-Judge
├── results/                       # Dihasilkan otomatis oleh scripts/evaluate.py & scripts/judge.py
│   ├── per_question.csv
│   ├── table1_metrics.{csv,md}
│   ├── table2_tokens.{csv,md}
│   └── logs/calls.jsonl
├── app.py                         # Entry point Web Streamlit
├── main.py                        # Entry point CLI interaktif
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## Instalasi & Konfigurasi

1. **Siapkan lingkungan Python 3.13 dan pasang dependensi:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Buat berkas `.env` dari templat `.env.example`** *(jangan pernah commit `.env`)*:
   ```powershell
   Copy-Item .env.example .env
   ```
   Isi nilai `OPENAI_BASE_URL`, `LLM_JUDGE_URL`, `OPENAI_API_KEY`, `LLM_MODEL`, `NEO4J_URI`, `NEO4J_USERNAME`, dan `NEO4J_PASSWORD`.

---

## Membangun Knowledge Graph dari Awal (Pipeline Offline)

Dataset sumber: [Hetionet v1.0 (`hetionet-v1.0.json.bz2`)](https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2) (CC0 1.0 Public Domain).

```powershell
# 1. Unduh dataset (otomatis jika belum ada), buat constraint, unggah 28.368 simpul & 171.312 relasi
python scripts/migrate.py

# 2. Prakomputasi Degree, Betweenness (k=150, seed=42), & Louvain (seed=42)
python scripts/compute_metrics.py
```
*(Gunakan `python scripts/migrate.py --download-only` bila hanya ingin mengunduh & memverifikasi dataset.)*

---

## Cara Menjalankan Aplikasi & Evaluasi

### 1. Aplikasi Interaktif
- **Web Streamlit (Dengan GraphRAG & Graph Explorer):** `streamlit run app.py`
- **Terminal CLI (Dengan GraphRAG):** `python main.py`
- **Terminal CLI (Baseline Tanpa RAG):** `python src/baseline_llm.py`

### 2. Evaluasi Penuh 5 Pertanyaan, Judge, & Pembuatan Tabel
Daftar pertanyaan uji tersimpan pada `json_data/eval_questions.json`:

| ID | Kategori Skenario | Pertanyaan Uji |
| :--- | :--- | :--- |
| **Q1** | Fakta satu hop | *apa efek samping obat ibuprofen ?* |
| **Q2** | Fakta satu hop | *penyakit apa yang diobati oleh aspirin ?* |
| **Q3** | Multi-hop 2 hop | *Senyawa obat apa saja yang mengikat gen BRAF, dan penyakit apa saja yang dapat diobati oleh masing-masing senyawa tersebut?* |
| **Q4** | Multi-hop 2 hop (Limit 15) | *Efek samping apa saja yang ditimbulkan oleh obat-obat untuk mengobati hipertensi?* |
| **Q5** | Multi-hop 3+ hop / perbandingan | *Untuk penyakit asma, gen apa saja yang terkait, obat apa yang menargetkan gen tersebut, dan efek samping apa yang ditimbulkannya?* |

Jalankan secara berurutan:
```powershell
# 1. Jalankan Baseline vs GraphRAG dan catat token dari API usage + results/logs/calls.jsonl
python scripts/evaluate.py

# 2. Jalankan penilaian EM & LLM-as-a-Judge (buta & diacak) sekaligus buat results/per_question.csv, Tabel 1, & Tabel 2
python scripts/judge.py
```
*(Gunakan `python scripts/judge.py --tables-only` untuk membuat ulang CSV & Tabel 1–2 dari hasil JSON yang sudah ada tanpa memanggil API judge.)*

---

## Ringkasan Hasil (Dihasilkan Otomatis oleh `scripts/judge.py`)

Setelah menjalankan `scripts/evaluate.py` dan `scripts/judge.py`, salin keluaran dari `results/table1_metrics.md` dan `results/table2_tokens.md` ke bagian ini (serta ke Bab 3 laporan).

- **Tabel 1 (`results/table1_metrics.md`)**: *Jalankan pipeline evaluasi terbaru untuk mengisi tabel.*
- **Tabel 2 (`results/table2_tokens.md`)**: *Jalankan pipeline evaluasi terbaru untuk mengisi tabel.*
- **Detail per pertanyaan**: `results/per_question.csv`

---

## Lisensi

- Kode sumber proyek ini dilisensikan di bawah **MIT License** (lihat berkas [LICENSE](LICENSE)).
- Dataset **Hetionet v1.0** berada di domain publik di bawah lisensi **CC0 1.0 Universal**.
