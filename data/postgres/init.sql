-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;

-- ==========================================
-- Table: manuals
-- ==========================================
CREATE TABLE IF NOT EXISTS manuals (
    id           SERIAL PRIMARY KEY,
    manual_name  TEXT NOT NULL,      -- e.g. "Astor Manual"
    manual_type  TEXT NOT NULL,      -- e.g. "astor", "tiago"
    pdf_path     TEXT,               -- optional: path/identifier to original PDF
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Each manual_type should be unique ("astor", "tiago", etc.)
CREATE UNIQUE INDEX IF NOT EXISTS manuals_manual_type_idx
    ON manuals (manual_type);

-- ==========================================
-- Table: chunks
-- ==========================================
-- NOTE: adjust vector(1536) to your embedding dimension if needed.
CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,

    manual_id       INTEGER NOT NULL
                    REFERENCES manuals(id)
                    ON DELETE CASCADE,

    -- Original JSONL IDs / metadata
    chunk_id        INTEGER NOT NULL,        -- from JSONL "chunk_id"
    physical_page   INTEGER,
    logical_page    INTEGER,
    section_path    TEXT,                    -- e.g. "Opening & Closing > Doors > Child Lock"
    heading         TEXT,
    content_type    TEXT,                    -- 'body', 'heading', 'table', 'warning', etc.
    safety_level    SMALLINT,                -- 0/1/2

    content         TEXT NOT NULL,           -- markdown/plain text content of chunk

    -- Extra metadata from your JSONL
    block_ids       INTEGER[],
    block_bboxes    JSONB,                   -- [[x1,y1,x2,y2], ...]
    block_texts     TEXT[],
    images          JSONB,                   -- [{image_id, page, bbox}, ...]

    token_count     INTEGER,                 -- optional: token count for this chunk

    embedding       vector(1024),            -- pgvector column

    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Fast filtering by manual + page
CREATE INDEX IF NOT EXISTS chunks_manual_page_idx
    ON chunks (manual_id, physical_page);

-- Filter by content_type quickly (warnings, tables, etc.)
CREATE INDEX IF NOT EXISTS chunks_content_type_idx
    ON chunks (content_type);

-- Vector index for similarity search (Approximate Nearest Neighbours)
-- You can tune `lists` based on data size.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks
    USING HNSW (embedding vector_cosine_ops)
    WITH (
        m = 16,
        ef_construction = 64
    );

-- ==========================================
-- Similarity search function for PostgREST
-- Exposed as: POST /rpc/search_chunks
-- ==========================================



CREATE OR REPLACE FUNCTION search_chunks(
    q_embedding   vector(1024),  -- query embedding as array from JSON
    p_manual_type TEXT   DEFAULT NULL,
    p_limit       INTEGER DEFAULT 5
)
RETURNS TABLE (
    id              BIGINT,
    manual_type     TEXT,
    section_path    TEXT,
    heading         TEXT,
    content         TEXT,
    content_type    TEXT,
    safety_level    SMALLINT,
    physical_page   INTEGER,
    logical_page    INTEGER,
    similarity      double precision,
    block_bboxes    JSONB
)
LANGUAGE plpgsql
STABLE
SET search_path = public, pg_catalog, pg_temp
AS $$

BEGIN
    -- Convert float8[] into pgvector(1024)
    RETURN QUERY
    SELECT
        c.id,
        m.manual_type,
        c.section_path,
        c.heading,
        c.content,
        c.content_type,
        c.safety_level,
        c.physical_page,
        c.logical_page,
        1 - (c.embedding <=> q_embedding) AS similarity,
        c.block_bboxes
    FROM chunks c
    JOIN manuals m ON c.manual_id = m.id
    WHERE
        p_manual_type IS NULL
        OR m.manual_type = p_manual_type
    ORDER BY c.embedding <=> q_embedding
    LIMIT p_limit;
END;
$$;

GRANT EXECUTE ON FUNCTION search_chunks( vector(1024), TEXT, INTEGER) TO postgres;


-- ==========================================
-- Agent Session Management Tables
-- ==========================================

-- Table: agent_sessions
-- ==========================================
CREATE TABLE IF NOT EXISTS agent_sessions (
    session_id      TEXT PRIMARY KEY,           -- UUID or unique session identifier
    thread_data     JSONB NOT NULL,             -- Serialized thread data from Agent Framework
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_activity   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index for faster lookups by session_id
CREATE INDEX IF NOT EXISTS agent_sessions_session_id_idx
    ON agent_sessions (session_id);

-- Index for cleanup of old sessions (last activity older than X days)
CREATE INDEX IF NOT EXISTS agent_sessions_last_activity_idx
    ON agent_sessions (last_activity);

-- ==========================================
-- Table: agent_messages (optional, for message history)
-- ==========================================
CREATE TABLE IF NOT EXISTS agent_messages (
    id              BIGSERIAL PRIMARY KEY,
    session_id      TEXT NOT NULL
                    REFERENCES agent_sessions(session_id)
                    ON DELETE CASCADE,
    role            TEXT NOT NULL,              -- 'user', 'assistant', 'system'
    content         TEXT NOT NULL,              -- Message content
    timestamp       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata        JSONB                       -- Additional metadata (tool calls, etc.)
);

-- Index for chronological ordering within sessions
CREATE INDEX IF NOT EXISTS agent_messages_session_timestamp_idx
    ON agent_messages (session_id, timestamp);

-- Function to update last_activity when session is accessed
CREATE OR REPLACE FUNCTION update_session_activity()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE agent_sessions
    SET last_activity = NOW(), updated_at = NOW()
    WHERE session_id = NEW.session_id;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger to automatically update session activity
CREATE TRIGGER update_session_activity_trigger
    AFTER INSERT ON agent_messages
    FOR EACH ROW
    EXECUTE FUNCTION update_session_activity();

-- Grant permissions
GRANT ALL ON TABLE agent_sessions TO postgres;
GRANT ALL ON TABLE agent_messages TO postgres;
GRANT ALL ON SEQUENCE agent_messages_id_seq TO postgres;



