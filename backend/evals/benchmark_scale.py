"""Scale and EXPLAIN ANALYZE benchmark for multi-tenant pgvector + GIN FTS retrieval."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
import uuid

from sqlalchemy import text

from app.core.config import Settings
from app.db.session import create_db_engine
from app.models.entities import EMBEDDING_DIMENSION


def _rand_unit_vec(rng: random.Random, dim: int = EMBEDDING_DIMENSION) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 5) for x in raw]


def run_benchmark(*, database_url: str, total_chunks: int = 10_000) -> dict:
    settings = Settings(
        environment="test",
        database_url=database_url,
        jwt_secret_key="scale-bench-ephemeral-secret-not-for-production-0123456789",
    )
    engine = create_db_engine(settings)
    assert engine is not None

    # Recreate via real Alembic migrations so GIN + HNSW indexes match production exactly.
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    env = {"NEXUS_DATABASE_URL": database_url, "NEXUS_JWT_SECRET_KEY": settings.jwt_secret_key}
    import os

    full_env = {**os.environ, **env}
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True, env=full_env)

    rng = random.Random(42)
    # Skewed multi-tenant distribution: 1 large org (60%) + 5 smaller orgs (40%).
    org_shares = [
        ("large-org", int(total_chunks * 0.60)),
        ("mid-org-1", int(total_chunks * 0.15)),
        ("mid-org-2", int(total_chunks * 0.10)),
        ("small-org-1", int(total_chunks * 0.08)),
        ("small-org-2", int(total_chunks * 0.05)),
        ("tiny-org", total_chunks - int(total_chunks * 0.98)),
    ]

    # Build a small pool of unit vectors perturbed with tiny noise so inserts run fast on CPU.
    anchors = [_rand_unit_vec(rng) for _ in range(16)]
    codes = ["ERR-4042", "INV-2026-0891", "EXP-204", "CHK-9103", "SEC-ONCALL-24", "REL-2026-Q4"]
    topics = [
        "annual leave carryover sick days handbook policy",
        "kubernetes rollout canary deployment rollback window",
        "vendor billing invoice accounts payable tax gstin",
        "incident severity escalation bridge postmortem sla",
        "hardware mfa badge access onboarding training",
    ]

    t_seed = time.perf_counter()
    org_ids: dict[str, uuid.UUID] = {}
    with engine.begin() as conn:
        for slug, count in org_shares:
            oid = uuid.uuid4()
            org_ids[slug] = oid
            conn.execute(
                text(
                    "INSERT INTO organizations (id, name, slug, created_at, updated_at) "
                    "VALUES (:id, :name, :slug, now(), now())"
                ),
                {"id": str(oid), "name": slug, "slug": slug},
            )
            # ~100 chunks per doc.
            docs_needed = max(1, math.ceil(count / 100))
            chunk_idx_global = 0
            for d_i in range(docs_needed):
                did = uuid.uuid4()
                conn.execute(
                    text(
                        "INSERT INTO documents (id, organization_id, original_filename, "
                        "file_extension, mime_type, size_bytes, content_hash, storage_key, "
                        "status, chunk_count, embedding_model, created_at, updated_at) "
                        "VALUES (:id, :oid, :fn, 'txt', 'text/plain', 1024, :ch, :sk, "
                        "'ready', 100, 'nomic-embed-text', now(), now())"
                    ),
                    {
                        "id": str(did),
                        "oid": str(oid),
                        "fn": f"{slug}_{d_i}.txt",
                        "ch": uuid.uuid4().hex + uuid.uuid4().hex,
                        "sk": f"{oid}/{did}.txt",
                    },
                )
                batch = []
                for c_i in range(100):
                    if chunk_idx_global >= count:
                        break
                    base = anchors[rng.randrange(len(anchors))]
                    # Slight deterministic jitter formatted as pgvector literal.
                    jitter = 0.02 * ((chunk_idx_global % 7) - 3)
                    coords = ",".join(
                        f"{(x + jitter if idx == 0 else x):.5f}" for idx, x in enumerate(base)
                    )
                    vec_str = f"[{coords}]"
                    code_tag = (
                        f" {codes[chunk_idx_global % len(codes)]}"
                        if chunk_idx_global % 500 == 0
                        else ""
                    )
                    topic = topics[chunk_idx_global % len(topics)]
                    body = f"Chunk {chunk_idx_global} for {slug}: {topic}.{code_tag}"
                    batch.append(
                        {
                            "id": str(uuid.uuid4()),
                            "oid": str(oid),
                            "did": str(did),
                            "ci": c_i,
                            "content": body,
                            "cc": len(body),
                            "vec": vec_str,
                        }
                    )
                    chunk_idx_global += 1
                conn.execute(
                    text(
                        "INSERT INTO document_chunks (id, organization_id, document_id, "
                        "chunk_index, content, char_count, embedding_model, embedding, created_at) "
                        "VALUES (:id, :oid, :did, :ci, :content, :cc, "
                        "'nomic-embed-text', CAST(:vec AS vector), now())"
                    ),
                    batch,
                )
        conn.execute(text("ANALYZE organizations; ANALYZE documents; ANALYZE document_chunks;"))
    seed_s = round(time.perf_counter() - t_seed, 2)

    q_vec_str = "[" + ",".join(f"{x:.5f}" for x in anchors[0]) + "]"
    with engine.begin() as conn:
        pgvec_ver = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
        iterative_scan_supported = True
        try:
            conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        except Exception:
            iterative_scan_supported = False

    def _explain(sql: str, params: dict, *, iterative: bool = False) -> tuple[float, str]:
        with engine.begin() as conn:
            if iterative and iterative_scan_supported:
                conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            rows = conn.execute(text(f"EXPLAIN (ANALYZE, BUFFERS) {sql}"), params).scalars().all()
        plan = "\n".join(rows)
        exec_ms = 0.0
        for ln in rows:
            if ln.startswith("Execution Time:"):
                exec_ms = float(ln.split()[2])
        return exec_ms, plan

    dense_sql = (
        "SELECT dc.id, dc.embedding <=> CAST(:qvec AS vector) AS d "
        "FROM document_chunks dc "
        "JOIN documents d ON dc.document_id = d.id AND dc.organization_id = d.organization_id "
        "WHERE dc.organization_id = :oid AND d.organization_id = :oid "
        "AND d.status = 'ready' AND dc.embedding_model = 'nomic-embed-text' "
        "ORDER BY d ASC LIMIT 20"
    )
    fts_expr = (
        "to_tsvector('simple', translate("
        "coalesce(dc.section_title, '') || ' ' || dc.content, '-_/:.', '     '))"
    )
    fts_sql = (
        f"SELECT dc.id, ts_rank_cd({fts_expr}, to_tsquery('simple', '(err <-> 4042)')) AS r "
        "FROM document_chunks dc "
        "JOIN documents d ON dc.document_id = d.id AND dc.organization_id = d.organization_id "
        "WHERE dc.organization_id = :oid AND d.organization_id = :oid "
        "AND d.status = 'ready' AND dc.embedding_model = 'nomic-embed-text' "
        f"AND {fts_expr} @@ to_tsquery('simple', '(err <-> 4042)') "
        "ORDER BY r DESC LIMIT 20"
    )

    large_ms, large_plan = _explain(
        dense_sql, {"oid": str(org_ids["large-org"]), "qvec": q_vec_str}, iterative=True
    )
    tiny_ms, tiny_plan = _explain(
        dense_sql, {"oid": str(org_ids["tiny-org"]), "qvec": q_vec_str}, iterative=True
    )
    fts_ms, fts_plan = _explain(fts_sql, {"oid": str(org_ids["large-org"])})

    result = {
        "total_chunks": total_chunks,
        "seed_seconds": seed_s,
        "pgvector_version": pgvec_ver,
        "hnsw_iterative_scan_supported": iterative_scan_supported,
        "large_org_dense_ms": large_ms,
        "large_org_dense_uses_hnsw": "ix_document_chunks_embedding_hnsw" in large_plan,
        "tiny_org_dense_ms": tiny_ms,
        "tiny_org_dense_uses_hnsw": "ix_document_chunks_embedding_hnsw" in tiny_plan,
        "large_org_fts_ms": fts_ms,
        "large_org_fts_uses_gin": "ix_document_chunks_fts_simple" in fts_plan,
        "plans": {
            "large_dense": large_plan,
            "tiny_dense": tiny_plan,
            "large_fts": fts_plan,
        },
    }
    engine.dispose()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--database-url", required=True)
    p.add_argument("--total-chunks", type=int, default=10_000)
    args = p.parse_args()
    run_benchmark(database_url=args.database_url, total_chunks=args.total_chunks)
