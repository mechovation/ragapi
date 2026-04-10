"""
RAG Knowledge Base API
Ingestion and retrieval over pgvector + PostgreSQL.
Embedding via local Ollama (nomic-embed-text).
"""

import os
import re
import json
import asyncio
import tempfile
import httpx
import asyncpg
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional
from contextlib import asynccontextmanager
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ── Config ────────────────────────────────────────────────────────────────────

DATABASE_URL = (
    f"postgresql://{os.environ['RAGAPI_DB_USER']}:"
    f"{os.environ['RAGAPI_DB_PASSWORD']}@"
    f"{os.environ.get('POSTGRES_HOST', 'postgres')}:5432/"
    f"{os.environ['RAGAPI_DB']}"
)
OLLAMA_URL   = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434")
EMBED_MODEL  = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE   = int(os.environ.get("CHUNK_SIZE", "400"))   # tokens (approx words)
CHUNK_OVERLAP= int(os.environ.get("CHUNK_OVERLAP", "50"))

# ── MCP Server ────────────────────────────────────────────────────────────────

mcp = FastMCP(
    "knowledge",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)
mcp.settings.streamable_http_path = "/"

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    fastapi_app.state.pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=10)
    async with mcp.session_manager.run():
        yield
    await fastapi_app.state.pool.close()

app = FastAPI(title="RAG Knowledge Base", lifespan=lifespan)

# ── MCP Tools ────────────────────────────────────────────────────────────────

@mcp.tool(
    description=(
        "Search the technical knowledge base. Use this for:"
        " - Looking up how systems work (van electrical, plumbing, HVAC)"
        " - Finding development documentation (API specs, library docs)"
        " - Diagnosing problems based on symptoms"
        " - Any factual technical lookup."
        " DO NOT use for personal/preference questions — use recall_memory for those."
    )
)
async def search_docs(
    query: str,
    namespace: str | None = None,
    limit: int = 5,
    threshold: float = 0.3,
) -> str:
    """Semantic search across knowledge namespaces."""
    vector = await embed(query)

    if namespace:
        namespace_filter = "AND namespace = $4"
        params = [str(vector), limit, threshold, namespace]
    else:
        namespace_filter = ""
        params = [str(vector), limit, threshold]

    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(f"""
            SELECT namespace, source, title, content,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM documents
            WHERE 1 - (embedding <=> $1::vector) >= $3
            {namespace_filter}
            ORDER BY embedding <=> $1::vector
            LIMIT $2
        """, *params)

    if not rows:
        msg = f"No results found for '{query}'"
        if namespace:
            msg += f" in namespace '{namespace}'"
        return msg

    lines = [f"Found {len(rows)} results:\n"]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"[{i}] ({r['namespace']}/{r['source']}) "
            f"similarity={r['similarity']:.2f}\n"
            f"{r['content']}\n"
        )
    return "\n".join(lines)


@mcp.tool(description="List available knowledge bases and how many documents are in each.")
async def list_namespaces() -> str:
    """List all namespaces with chunk and source counts."""
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT namespace, COUNT(*) as chunks, COUNT(DISTINCT source) as sources
            FROM documents
            GROUP BY namespace
            ORDER BY namespace
        """)
    if not rows:
        return "No knowledge bases found. Ingest some documents first."
    return "\n".join(
        f"  {r['namespace']}: {r['chunks']} chunks from {r['sources']} sources"
        for r in rows
    )


@mcp.tool(
    description=(
        "Store new technical knowledge into the knowledge base. "
        "Use during knowledge capture sessions to preserve information "
        "the user shares about their systems or projects."
    )
)
async def ingest_text(
    text: str,
    namespace: str,
    source: str,
    title: str | None = None,
) -> str:
    """Chunk, embed, and store text in the knowledge base."""
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM documents WHERE namespace=$1 AND source=$2",
            namespace, source
        )

    chunks = chunk_text(text)
    if not chunks:
        return "No usable text extracted — check input"

    BATCH_SIZE = 10
    vectors = []
    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start:batch_start + BATCH_SIZE]
        batch_vectors = await asyncio.gather(*(embed(c) for c in batch))
        vectors.extend(batch_vectors)

    async with app.state.pool.acquire() as conn:
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            await conn.execute("""
                INSERT INTO documents (namespace, source, title, content, embedding, metadata)
                VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb)
            """, namespace, source, title, chunk,
                str(vector), json.dumps({"chunk_index": i}))

    return f"Stored {len(chunks)} chunks -> {namespace}/{source}"


# Mount MCP on /mcp — agents connect via streamable-http transport
app.mount("/mcp", mcp.streamable_http_app())

# ── Helpers ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sliding window chunker. Splits on sentence boundaries where possible."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_len = [], [], 0
    for sentence in sentences:
        words = sentence.split()
        if current_len + len(words) > size and current:
            chunks.append(" ".join(current))
            # keep overlap words for context continuity
            overlap_words = current[-overlap:] if overlap < len(current) else current
            current = overlap_words + words
            current_len = len(current)
        else:
            current.extend(words)
            current_len += len(words)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.split()) > 10]  # drop tiny fragments

async def embed(text: str) -> list[float]:
    """Get embedding from local Ollama."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text}
        )
        r.raise_for_status()
        return r.json()["embedding"]

# ── Models ────────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    text:      str
    namespace: str
    source:    str
    title:     Optional[str] = None
    metadata:  Optional[dict] = {}

class SearchRequest(BaseModel):
    query:     str
    namespace: Optional[str] = None   # None = search all namespaces
    limit:     int = 5
    threshold: float = 0.3            # minimum similarity score (0-1)

class DeleteRequest(BaseModel):
    namespace: str
    source:    Optional[str] = None   # None = delete entire namespace

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "embed_model": EMBED_MODEL}

@app.get("/namespaces")
async def rest_list_namespaces():
    """List all namespaces and document counts."""
    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT namespace, COUNT(*) as chunks, COUNT(DISTINCT source) as sources
            FROM documents
            GROUP BY namespace
            ORDER BY namespace
        """)
    return [dict(r) for r in rows]

@app.post("/ingest")
async def ingest(req: IngestRequest):
    """
    Chunk text, embed each chunk, store in pgvector.
    Idempotent: re-ingesting the same source+namespace replaces existing chunks.
    """
    # Remove existing chunks for this source (safe re-ingest)
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM documents WHERE namespace=$1 AND source=$2",
            req.namespace, req.source
        )

    chunks = chunk_text(req.text)
    if not chunks:
        raise HTTPException(400, "No usable text extracted — check input")

    # Embed all chunks in parallel batches for speed
    BATCH_SIZE = 10
    vectors = []
    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start:batch_start + BATCH_SIZE]
        batch_vectors = await asyncio.gather(*(embed(c) for c in batch))
        vectors.extend(batch_vectors)

    async with app.state.pool.acquire() as conn:
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            await conn.execute("""
                INSERT INTO documents (namespace, source, title, content, embedding, metadata)
                VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb)
            """, req.namespace, req.source, req.title, chunk,
                str(vector), json.dumps({**req.metadata, "chunk_index": i}))

    return {
        "status": "ingested",
        "namespace": req.namespace,
        "source": req.source,
        "chunks": len(chunks)
    }

@app.post("/search")
async def search(req: SearchRequest):
    """
    Semantic search over stored documents.
    Optionally filtered by namespace.
    Returns top N chunks above similarity threshold.
    """
    vector = await embed(req.query)

    if req.namespace:
        namespace_filter = "AND namespace = $4"
        params = [str(vector), req.limit, req.threshold, req.namespace]
    else:
        namespace_filter = ""
        params = [str(vector), req.limit, req.threshold]

    async with app.state.pool.acquire() as conn:
        rows = await conn.fetch(f"""
            SELECT
                namespace,
                source,
                title,
                content,
                metadata,
                1 - (embedding <=> $1::vector) AS similarity
            FROM documents
            WHERE 1 - (embedding <=> $1::vector) >= $3
            {namespace_filter}
            ORDER BY embedding <=> $1::vector
            LIMIT $2
        """, *params)

    return {
        "query": req.query,
        "namespace": req.namespace,
        "results": [dict(r) for r in rows]
    }

@app.delete("/documents")
async def delete_documents(req: DeleteRequest):
    """Delete by namespace, optionally filtered to a specific source."""
    async with app.state.pool.acquire() as conn:
        if req.source:
            count = await conn.fetchval(
                "SELECT COUNT(*) FROM documents WHERE namespace=$1 AND source=$2",
                req.namespace, req.source
            )
            await conn.execute(
                "DELETE FROM documents WHERE namespace=$1 AND source=$2",
                req.namespace, req.source
            )
        else:
            count = await conn.fetchval(
                "SELECT COUNT(*) FROM documents WHERE namespace=$1",
                req.namespace
            )
            await conn.execute(
                "DELETE FROM documents WHERE namespace=$1",
                req.namespace
            )
    return {"deleted": count, "namespace": req.namespace, "source": req.source}

@app.post("/ingest/file")
async def ingest_file_upload(
    file:      UploadFile = File(...),
    namespace: str        = Form(...),
    source:    Optional[str] = Form(None),
    title:     Optional[str] = Form(None),
):
    """
    Upload a file directly for ingestion.
    Supports: .pdf, .txt, .md, .csv, .json
    """
    suffix = Path(file.filename).suffix.lower()
    source = source or file.filename

    # Write to temp file
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        text = extract_text_from_file(tmp_path, suffix)
    finally:
        tmp_path.unlink(missing_ok=True)

    if not text.strip():
        raise HTTPException(400, "No usable text extracted from file")

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(400, "No usable text extracted — check input")

    # Remove existing chunks for this source (safe re-ingest)
    async with app.state.pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM documents WHERE namespace=$1 AND source=$2",
            namespace, source
        )

    # Embed all chunks in parallel batches for speed
    BATCH_SIZE = 10
    vectors = []
    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start:batch_start + BATCH_SIZE]
        batch_vectors = await asyncio.gather(*(embed(c) for c in batch))
        vectors.extend(batch_vectors)

    async with app.state.pool.acquire() as conn:
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            await conn.execute("""
                INSERT INTO documents
                  (namespace, source, title, content, embedding, metadata)
                VALUES ($1,$2,$3,$4,$5::vector,$6::jsonb)
            """, namespace, source, title or Path(file.filename).stem,
                chunk, str(vector),
                json.dumps({"filename": file.filename, "chunk_index": i}))

    return {
        "status": "ingested",
        "namespace": namespace,
        "source": source,
        "chunks": len(chunks),
        "filename": file.filename
    }


# ── File / Bulk helpers ───────────────────────────────────────────────────────

def extract_text_from_file(path: Path, suffix: str) -> str:
    """Extract plain text from various file formats."""

    if suffix == ".pdf":
        import fitz
        doc = fitz.open(path)
        pages = []
        for page in doc:
            text = page.get_text()
            if text.strip():
                pages.append(f"[Page {page.number + 1}]\n{text}")
        return "\n\n".join(pages)

    elif suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")

    elif suffix == ".csv":
        df = pd.read_csv(path)
        lines = []
        for _, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items()
                     if pd.notna(val) and str(val).strip()]
            lines.append(". ".join(parts))
        return "\n".join(lines)

    elif suffix == ".json":
        data = json.loads(path.read_text())
        return flatten_json_to_text(data)

    else:
        raise HTTPException(400, f"Unsupported file type: {suffix}")


def flatten_json_to_text(obj, prefix="") -> str:
    """Recursively flatten JSON to human-readable key: value lines."""
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            lines.append(flatten_json_to_text(v, key))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            lines.append(flatten_json_to_text(item, f"{prefix}[{i}]"))
    else:
        if str(obj).strip():
            lines.append(f"{prefix}: {obj}")
    return "\n".join(lines)


# ── Bulk ingest ───────────────────────────────────────────────────────────────

class BulkIngestRequest(BaseModel):
    directory:  str
    namespace:  str
    recursive:  bool = False
    extensions: list[str] = [".pdf", ".txt", ".md", ".csv", ".json"]

@app.post("/ingest/bulk")
async def ingest_bulk(req: BulkIngestRequest):
    """
    Ingest all files in a directory.
    Mount the directory into the ragapi container to use this.
    """
    base = Path(req.directory)
    if not base.exists():
        raise HTTPException(400, f"Directory not found: {req.directory}")

    pattern = "**/*" if req.recursive else "*"
    files = [
        p for p in base.glob(pattern)
        if p.is_file() and p.suffix.lower() in req.extensions
    ]

    if not files:
        return {"status": "nothing_to_ingest", "directory": str(base)}

    results = []
    for path in files:
        try:
            text = extract_text_from_file(path, path.suffix.lower())
            if not text.strip():
                results.append({"file": path.name, "status": "skipped_empty"})
                continue
            chunks = chunk_text(text)
            async with app.state.pool.acquire() as conn:
                await conn.execute(
                    "DELETE FROM documents WHERE namespace=$1 AND source=$2",
                    req.namespace, path.name
                )
                for i, chunk in enumerate(chunks):
                    vector = await embed(chunk)
                    await conn.execute("""
                        INSERT INTO documents
                          (namespace, source, title, content, embedding, metadata)
                        VALUES ($1,$2,$3,$4,$5::vector,$6::jsonb)
                    """, req.namespace, path.name, path.stem,
                        chunk, str(vector),
                        json.dumps({"file_path": str(path), "chunk_index": i}))
            results.append({"file": path.name, "status": "ok", "chunks": len(chunks)})
        except Exception as e:
            results.append({"file": path.name, "status": "error", "error": str(e)})

    total_chunks = sum(r.get("chunks", 0) for r in results)
    return {
        "status": "complete",
        "namespace": req.namespace,
        "files_processed": len(results),
        "total_chunks": total_chunks,
        "results": results
    }
