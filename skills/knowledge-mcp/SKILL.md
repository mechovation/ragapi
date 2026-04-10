---
name: knowledge-mcp
description: Use the self-hosted RAG knowledge base to search technical documentation, store new knowledge, and list available namespaces. Connected via MCP over Streamable HTTP to a local ragapi instance.
version: 1.0.0
category: mcp
---

# Self-Hosted Knowledge Base MCP

## When to Use

Call `search_docs` before answering questions that may be covered by stored documentation — system configs, project specs, API references, how-to guides. If the knowledge base may have the answer, check it first rather than guessing.

## Connection

Configure the MCP server in your agent's config:

```yaml
mcp_servers:
  knowledge:
    url: http://ragapi:8000/mcp/
    transport: streamable-http
```

The MCP tools will be available with the `mcp_knowledge_` prefix.

## Available Tools

### `search_docs`
Semantic search across one or all namespaces.

```
search_docs(query, namespace=None, limit=5, threshold=0.3)
```

- `query` — natural language question or keyword phrase
- `namespace` — optional filter. Omit to search all namespaces.
- `limit` — max results (default 5)
- `threshold` — minimum similarity 0–1 (default 0.3; raise to 0.5+ for stricter matches)

Returns ranked chunks with namespace, source, similarity score, and content.

### `list_namespaces`
Lists all available namespaces with chunk and source counts. Call this first to discover what knowledge is available.

### `ingest_text`
Store new knowledge during a session.

```
ingest_text(text, namespace, source, title=None)
```

- Re-ingesting the same `namespace`+`source` replaces existing chunks (idempotent).
- Use when the user shares technical details worth preserving for future sessions.
- For large documents, prefer the REST `/ingest` endpoint or the file watcher.

## Namespaces

Namespaces are defined by what you ingest. Common patterns:

| Namespace | Content |
|---|---|
| `homelab` | Server config, Docker stack, network layout |
| `dev-docs` | API references, library docs, framework guides |
| `project-x` | Project specs, design decisions, schema docs |

Run `list_namespaces` to see what is available in your instance.

## Troubleshooting

**No results returned**
- Lower threshold to `0.2`
- Call `list_namespaces` to verify the namespace is populated
- Rephrase the query with different keywords

**Slow search**
Embedding the query requires a round-trip to Ollama. Normal latency is 0.5–2s. Check Ollama container status if consistently slow.
