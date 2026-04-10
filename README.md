# ragapi

A self-hosted RAG (Retrieval-Augmented Generation) API built with FastAPI, pgvector, and Ollama. Provides semantic document search, multiple ingestion pipelines, and an MCP server for agent integration.

## Features

- Semantic search via pgvector (768-dim embeddings)
- Embeddings via local Ollama (`nomic-embed-text` by default)
- Namespace-based document isolation
- MCP server (Streamable HTTP) for agent tool integration
- Multiple ingestion methods: REST API, file upload, bulk directory, file watcher
- Idempotent ingestion — re-ingesting the same `namespace`+`source` replaces existing chunks
- Full-text search index alongside vector search

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        ragapi                           │
│                                                         │
│   FastAPI ─── /ingest, /search, /documents, /health    │
│       │                                                 │
│       └── FastMCP ─── /mcp/ (Streamable HTTP)          │
│                                                         │
│   asyncpg ──► PostgreSQL + pgvector                     │
│   httpx   ──► Ollama (embeddings)                       │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                      rag-watcher                        │
│   watchdog ──► monitors mounted directories             │
│              ──► POSTs new/changed files to /ingest/file│
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Prerequisites

- PostgreSQL with the `pgvector` extension (`pgvector/pgvector:pg17` image recommended)
- Ollama running with `nomic-embed-text` pulled (`ollama pull nomic-embed-text`)

### 2. Create the database

```sql
CREATE DATABASE knowledge;
CREATE USER ragapi WITH PASSWORD 'yourpassword';
GRANT ALL PRIVILEGES ON DATABASE knowledge TO ragapi;
\c knowledge
GRANT ALL ON SCHEMA public TO ragapi;
```

Then apply the schema:

```bash
psql -U ragapi -d knowledge -f schema.sql
```

### 3. Environment variables

| Variable | Default | Description |
|---|---|---|
| `RAGAPI_DB_USER` | — | PostgreSQL username |
| `RAGAPI_DB_PASSWORD` | — | PostgreSQL password |
| `RAGAPI_DB` | — | PostgreSQL database name |
| `POSTGRES_HOST` | `postgres` | PostgreSQL host |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | Ollama base URL |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHUNK_SIZE` | `400` | Approximate chunk size in words |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks in words |

### 4. Run with Docker Compose

```yaml
services:
  ragapi:
    build: ./ragapi
    environment:
      POSTGRES_HOST: postgres
      RAGAPI_DB_USER: ragapi
      RAGAPI_DB_PASSWORD: yourpassword
      RAGAPI_DB: knowledge
      OLLAMA_BASE_URL: http://ollama:11434
    ports:
      - "127.0.0.1:8400:8000"
    depends_on:
      - postgres
      - ollama
```

## REST API

### Ingest text

```
POST /ingest
Content-Type: application/json

{
  "text": "Document content...",
  "namespace": "my-namespace",
  "source": "my-doc.md",
  "title": "My Document",       // optional
  "metadata": {}                // optional
}
```

### Upload a file

```
POST /ingest/file
Content-Type: multipart/form-data

file=<upload>
namespace=my-namespace
source=my-doc.md    // optional, defaults to filename
title=My Document   // optional
```

Supported formats: `.pdf`, `.txt`, `.md`, `.csv`, `.json`

### Bulk ingest a directory

The directory must be mounted into the ragapi container.

```
POST /ingest/bulk
Content-Type: application/json

{
  "directory": "/watch/my-namespace",
  "namespace": "my-namespace",
  "recursive": true,
  "extensions": [".md", ".txt", ".pdf"]
}
```

### Search

```
POST /search
Content-Type: application/json

{
  "query": "how do I configure X",
  "namespace": "my-namespace",   // optional, omit to search all
  "limit": 5,
  "threshold": 0.3
}
```

Returns ranked chunks with `namespace`, `source`, `similarity`, and `content`.

### Other endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `GET /namespaces` | List namespaces with chunk/source counts |
| `GET /documents` | List documents (supports `?namespace=` filter) |
| `DELETE /documents` | Delete by namespace+source |

## MCP Server

The MCP server is mounted at `/mcp/` using Streamable HTTP transport. Connect from any MCP-compatible agent:

```yaml
# hermes-agent config.yaml example
mcp_servers:
  knowledge:
    url: http://ragapi:8000/mcp/
    transport: streamable-http
```

### MCP Tools

| Tool | Description |
|---|---|
| `search_docs` | Semantic search across namespaces |
| `list_namespaces` | List available namespaces with counts |
| `ingest_text` | Store new knowledge (idempotent) |

See `skills/knowledge-mcp/SKILL.md` for a hermes-agent skill template.

## File Watcher

The `rag-watcher` container watches mounted directories and auto-ingests new or changed files.

```yaml
  rag-watcher:
    build: ./ragapi/watcher
    environment:
      RAGAPI_URL: http://ragapi:8000
    volumes:
      - ./my-docs/project-a:/watch/project-a:ro
      - ./my-docs/project-b:/watch/project-b:ro
    depends_on:
      - ragapi
```

Each subdirectory under `/watch/` becomes a namespace. Files are ingested on creation or modification.

## Namespaces

Namespaces isolate document collections. Use them to separate concerns:

```
homelab/      — server config, infrastructure docs
dev-docs/     — API references, library docs
project-x/    — project-specific knowledge
```

Namespace is a free-form string — create them implicitly by ingesting with a new namespace value.

## Troubleshooting

**421 "Invalid Host header" on MCP endpoint**
The MCP SDK's DNS rebinding protection rejects Docker hostnames. Already disabled in `app/main.py` via `TransportSecuritySettings(enable_dns_rebinding_protection=False)`. If it reappears after a rebuild, verify this setting is present.

**No results returned**
- Lower the threshold (try `0.2`)
- Check `GET /namespaces` to verify the namespace is populated
- Verify Ollama is running and `nomic-embed-text` is available

**Embedding model mismatch**
The schema uses `vector(768)` dimensions, which matches `nomic-embed-text`. If you change the embedding model, drop and recreate the `documents` table.

**Multi-worker startup race**
If starting with multiple uvicorn workers and the table doesn't exist yet, the workers may race on table creation. Start with 1 worker first, then scale up.
