"""Compare search (embedding) models on the Knowledge Hub's own test questions.

Run from the hub folder with the database running and the hub itself stopped:
    .venv\\Scripts\\python.exe C:\\llm\\embed_eval.py
    .venv\\Scripts\\python.exe C:\\llm\\embed_eval.py --only ultrabert-int8,qwen3-0.6b-int8

For each model it builds a separate index of the sample documents (frontend/data/documents) in
its own database, times the indexing, tunes the similarity cutoff on the dev questions without
the re-ranker, then scores all 86 questions (and the dev / holdout splits) with and without the
re-ranker. Nothing in the hub's own database or .env changes.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

REPO = Path.cwd()
OUT_DIR = Path(r"C:\llm") if os.name == "nt" else REPO
RESULTS_JSON = OUT_DIR / "embed-eval-results.json"
RESULTS_MD = OUT_DIR / "embed-eval-results.md"
DOCS = REPO / "frontend" / "data" / "documents"

CONFIGS = [
    {"name": "ultrabert-150m-int8", "model": "dmis-lab/UltraBERT-Embed-150M", "int8": True, "trust": True},
    {"name": "arctic-m-v2-int8", "model": "Snowflake/snowflake-arctic-embed-m-v2.0", "int8": True, "trust": True},
    {"name": "gemma2-text-int8", "model": "google/embeddinggemma-2", "int8": True, "gemma": True, "text_only": True},
    {"name": "qwen3-0.6b-int8", "model": "Qwen/Qwen3-Embedding-0.6B", "int8": True},
    {"name": "gemma2-current-fp32", "model": "google/embeddinggemma-2", "current": True},
]
CUTOFFS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]


def download(models: list[str]) -> None:
    from huggingface_hub import snapshot_download

    for m in models:
        print(f"download/check {m}", flush=True)
        snapshot_download(m)


class Embedder:
    """sentence-transformers model on the CPU, optionally text-only and int8 (dynamic quantization)."""

    default_min_similarity = 0.5
    default_media_min_similarity = 0.35

    def __init__(self, cfg: dict, dim: int = 768):
        import torch
        from sentence_transformers import SentenceTransformer

        self.gemma = bool(cfg.get("gemma"))
        kw = dict(device="cpu", local_files_only=True, trust_remote_code=bool(cfg.get("trust")),
                  model_kwargs={"torch_dtype": torch.float32}, truncate_dim=dim)
        note = []
        model = None
        if cfg.get("text_only"):
            try:
                model = SentenceTransformer(cfg["model"], config_kwargs={"vision_config": None, "audio_config": None}, **kw)
                note.append("text-only")
            except Exception as exc:
                print(f"  text-only load failed ({exc}); loading the full model", flush=True)
        if model is None:
            model = SentenceTransformer(cfg["model"], **kw)
        self.params = sum(p.numel() for p in model.parameters())
        if cfg.get("int8"):
            try:
                from torch.ao.quantization import quantize_dynamic

                model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                note.append("int8")
            except Exception as exc:
                print(f"  int8 quantization unavailable ({exc}); running fp32", flush=True)
                note.append("fp32 (int8 failed)")
        else:
            note.append("fp32")
        self.model = model
        self.dim = dim
        self.note = ", ".join(note)
        self.name = f"{cfg['model']}@{dim}+{self.note.replace(', ', '+')}"

    def embed_documents(self, texts):
        if not texts:
            return []
        v = self.model.encode(list(texts), batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        return [x.tolist() for x in v]

    def embed_query(self, text):
        if self.gemma and hasattr(self.model, "encode_query"):
            v = self.model.encode_query([text], normalize_embeddings=True, convert_to_numpy=True)
        elif "query" in (getattr(self.model, "prompts", None) or {}):
            v = self.model.encode([text], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True)
        else:
            v = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return v[0].tolist()


def plain_document_text(title, body):
    t = (title or "").strip()
    return f"{t}\n{body}" if t else body


def make_db(admin_url: str, name: str) -> str:
    import psycopg

    base, _, _ = admin_url.rpartition("/")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {name}")
    return f"{base}/{name}"


def count_chunks(url: str) -> int:
    import psycopg

    with psycopg.connect(url) as conn:
        return conn.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]


def rss_mb() -> int | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6)
    except Exception:
        return None


def evaluate(cfg: dict, admin_url: str, skip_index: bool) -> dict:
    import rag_core
    import rag_core.chunking as chunking
    from rag_core import Settings, open_pipeline, sync
    import search_eval as se

    result = {"name": cfg["name"], "model": cfg["model"]}
    rss_before = rss_mb()
    started = time.time()
    if cfg.get("current"):
        from rag_core.embedder import GemmaEmbedder

        emb = GemmaEmbedder(cfg["model"], 768, device="cpu")
        emb.note = "fp32, full multimodal (as the hub runs it now)"
        emb.params = sum(p.numel() for p in emb.model.parameters())
    else:
        emb = Embedder(cfg)
    result["load_s"] = round(time.time() - started, 1)
    result["params_m"] = round(emb.params / 1e6)
    result["precision"] = emb.note
    rss_after = rss_mb()
    if rss_before and rss_after:
        result["model_ram_mb"] = rss_after - rss_before

    chunking.document_text = ORIGINAL_DOCUMENT_TEXT if (cfg.get("gemma") or cfg.get("current")) else plain_document_text
    rag_core.make_embedder = lambda *a, **k: emb

    sample = [f"Section {i}: incident tickets must be triaged within two business hours, assigned an owner, "
              f"and tagged with the affected system and customer impact level. " * 6 for i in range(64)]
    emb.embed_documents(sample[:4])
    t = time.time()
    emb.embed_documents(sample)
    result["chunks_per_s_bench"] = round(64 / (time.time() - t), 1)

    db = "eval_" + cfg["name"].replace("-", "_").replace(".", "_")
    if skip_index:
        base, _, _ = admin_url.rpartition("/")
        url = f"{base}/{db}"
    else:
        url = make_db(admin_url, db)
        os.environ["RAG_DATABASE_URL"] = url
        os.environ["DOCUMENTS_ROOT"] = str(DOCS)
        state = OUT_DIR / "embed-eval-state" / cfg["name"]
        state.mkdir(parents=True, exist_ok=True)
        print(f"  indexing {DOCS} into {db} ...", flush=True)
        t = time.time()
        code = sync.main([str(DOCS), "--state-dir", str(state), "--force"])
        result["index_s"] = round(time.time() - t)
        result["index_exit"] = code
    result["chunks"] = count_chunks(url)
    if result.get("index_s"):
        result["index_chunks_per_s"] = round(result["chunks"] / max(1, result["index_s"]), 1)

    settings = replace(Settings.from_env(), database_url=url)
    pipe = open_pipeline(settings, embedder=emb)
    try:
        cases = se.load_cases()
        dev = [c for c in cases if se.split_of(c["id"]) == "dev"]
        hold = [c for c in cases if se.split_of(c["id"]) == "holdout"]
        sweep = []
        for cut in CUTOFFS:
            s = se.summarise(se.run(pipe, dev, {"min_similarity": cut, "rerank_candidates": 0}))
            sweep.append((s["passed"], s["mrr"], cut))
            print(f"  cutoff {cut}: dev passed {s['passed']}/{s['cases']} mrr {s['mrr']}", flush=True)
        best = max(sweep, key=lambda x: (x[0], x[1], -abs(x[2] - 0.6)))[2]
        result["cutoff"] = best
        reranker = pipe.retriever.reranker
        result["reranker"] = getattr(reranker, "name", None) if reranker else None
        for label, rr in (("no_rerank", 0), ("rerank", 30)):
            if rr and not reranker:
                continue
            rows = se.run(pipe, cases, {"min_similarity": best, "rerank_candidates": rr})
            by_id = {r["id"]: r for r in rows}
            result[label] = {
                "all": se.summarise(rows),
                "dev": se.summarise([by_id[c["id"]] for c in dev]),
                "holdout": se.summarise([by_id[c["id"]] for c in hold]),
                "failed": [r["id"] for r in rows if not r["passed"]],
            }
            a = result[label]["all"]
            print(f"  {label}: passed {a['passed']}/{a['cases']} mrr {a['mrr']} {a['avg_ms']} ms/search", flush=True)
    finally:
        pipe.close()
    return result


def write_report(results: list[dict]) -> None:
    RESULTS_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
    lines = ["| model | precision | params | index time | chunks/s | cutoff | passed (no rerank) | passed (rerank) | holdout (rerank) | MRR (rerank) | ms/search (rerank) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['name']} | ERROR: {r['error'][:80]} |||||||||")
            continue
        nr, rr = r.get("no_rerank", {}).get("all", {}), r.get("rerank", {}).get("all", {})
        ho = r.get("rerank", {}).get("holdout", {})
        lines.append(f"| {r['name']} | {r['precision']} | {r['params_m']}M | {r.get('index_s', '-')} s | "
                     f"{r.get('index_chunks_per_s', '-')} | {r['cutoff']} | {nr.get('passed', '-')}/{nr.get('cases', '-')} | "
                     f"{rr.get('passed', '-')}/{rr.get('cases', '-')} | {ho.get('passed', '-')}/{ho.get('cases', '-')} | "
                     f"{rr.get('mrr', '-')} | {rr.get('avg_ms', '-')} |")
    text = "\n".join(lines)
    RESULTS_MD.write_text(text + "\n", encoding="utf-8")
    print("\n" + text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--skip-index", action="store_true")
    args = parser.parse_args()
    if not (REPO / "rag_core" / "eval" / "search_eval.py").is_file():
        raise SystemExit("Run this from the Knowledge Hub folder (C:\\llm\\knowledge-hub).")
    configs = [c for c in CONFIGS if not args.only or c["name"] in args.only.split(",")]
    download(sorted({c["model"] for c in configs}))

    sys.path.insert(0, str(REPO / "rag_core" / "src"))
    sys.path.insert(0, str(REPO / "rag_core" / "eval"))
    from rag_core.config import _load_dotenv

    _load_dotenv(REPO / ".env")
    os.environ["RAG_EMBED_DEVICE"] = "cpu"
    os.environ["RAG_RERANK_DEVICE"] = "cpu"
    admin_url = os.environ.get("RAG_DATABASE_URL") or os.environ["DATABASE_URL"]

    import rag_core.chunking as chunking

    global ORIGINAL_DOCUMENT_TEXT
    ORIGINAL_DOCUMENT_TEXT = chunking.document_text

    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else []
    results = [r for r in results if r["name"] not in {c["name"] for c in configs}]
    for cfg in configs:
        print(f"\n=== {cfg['name']} ({cfg['model']})", flush=True)
        try:
            results.append(evaluate(cfg, admin_url, args.skip_index))
        except Exception as exc:
            traceback.print_exc()
            results.append({"name": cfg["name"], "model": cfg["model"], "error": f"{type(exc).__name__}: {exc}"})
        write_report(results)
        gc.collect()
    print(f"\nSaved {RESULTS_MD} and {RESULTS_JSON}")


if __name__ == "__main__":
    main()
