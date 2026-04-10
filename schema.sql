CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          SERIAL PRIMARY KEY,
    namespace   TEXT NOT NULL,
    source      TEXT NOT NULL,
    title       TEXT,
    content     TEXT NOT NULL,
    embedding   vector(768),
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX ON documents (namespace);
CREATE INDEX ON documents (source);
CREATE INDEX ON documents USING gin(to_tsvector('english', content));
