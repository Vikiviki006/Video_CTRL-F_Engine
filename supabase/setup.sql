-- ============================================================================
-- VideoCtrl-F — Supabase / PostgreSQL schema (authoritative init path)
-- ----------------------------------------------------------------------------
-- Database: Supabase Cloud PostgreSQL (or a local PostgreSQL 14+)
-- Vector extension: pgvector (schema is discovered at runtime, see below)
-- Embedding model: SigLIP-2 (1152 dimensions)
--
-- Run from repository root:
--     python supabase/setup.py
--     python supabase/setup.py --verify
--
-- The token __VECTOR_SCHEMA__ is replaced by setup.py with the schema that
-- PostgreSQL reports for the installed `vector` extension (Supabase normally
-- uses `extensions`, a local install usually uses `public`). Do not run this
-- file directly with psql: the token would be sent literally.
--
-- Idempotent: every statement is IF NOT EXISTS / ON CONFLICT-safe. setup.py
-- runs it in a single transaction and never drops or truncates data.
-- ============================================================================


-- ============================================================================
-- 1. UPLOADED VIDEOS
-- ============================================================================

CREATE TABLE IF NOT EXISTS videos (
    id UUID PRIMARY KEY,
    filename VARCHAR(512) NOT NULL,
    original_filename VARCHAR(512) NOT NULL,
    path VARCHAR(1024) NOT NULL,
    duration_seconds DOUBLE PRECISION,
    fps DOUBLE PRECISION,
    frame_count INTEGER,
    status VARCHAR(32) NOT NULL DEFAULT 'queued',
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_videos_status
    ON videos(status);

-- Upgrade an existing table in place (safe, additive; never drops a column).
ALTER TABLE videos ADD COLUMN IF NOT EXISTS filename VARCHAR(512);
ALTER TABLE videos ADD COLUMN IF NOT EXISTS original_filename VARCHAR(512);
ALTER TABLE videos ADD COLUMN IF NOT EXISTS path VARCHAR(1024);
ALTER TABLE videos ADD COLUMN IF NOT EXISTS duration_seconds DOUBLE PRECISION;
ALTER TABLE videos ADD COLUMN IF NOT EXISTS fps DOUBLE PRECISION;
ALTER TABLE videos ADD COLUMN IF NOT EXISTS frame_count INTEGER;
ALTER TABLE videos ADD COLUMN IF NOT EXISTS status VARCHAR(32) DEFAULT 'queued';
ALTER TABLE videos ADD COLUMN IF NOT EXISTS error_message TEXT;
ALTER TABLE videos ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW();


-- ============================================================================
-- 2. VIDEO FRAMES + SIGLIP-2 EMBEDDINGS
-- ============================================================================

CREATE TABLE IF NOT EXISTS video_frames (
    id UUID PRIMARY KEY,
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    timestamp_seconds DOUBLE PRECISION NOT NULL,
    frame_number INTEGER NOT NULL,
    thumbnail_path VARCHAR(1024) NOT NULL,

    -- SigLIP-2 embedding: 1152 dimensions
    embedding __VECTOR_SCHEMA__.vector(1152),

    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);


-- Video frame indexes

CREATE INDEX IF NOT EXISTS idx_video_frames_video_id
    ON video_frames(video_id);

ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS video_id UUID;
ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS timestamp_seconds DOUBLE PRECISION;
ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS frame_number INTEGER;
ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS thumbnail_path VARCHAR(1024);
ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS embedding __VECTOR_SCHEMA__.vector(1152);
ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW();

-- Ordered reads for graph construction and per-video timeline queries.
CREATE INDEX IF NOT EXISTS idx_video_frames_video_timestamp
    ON video_frames(video_id, timestamp_seconds);


-- HNSW vector similarity index (cosine distance)

CREATE INDEX IF NOT EXISTS idx_video_frames_embedding
    ON video_frames
    USING hnsw (embedding __VECTOR_SCHEMA__.vector_cosine_ops);


-- ============================================================================
-- 3. RELATIONAL GRAPH: NODES
-- ============================================================================

CREATE TABLE IF NOT EXISTS graph_nodes (
    id UUID PRIMARY KEY,
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,

    node_type VARCHAR(32) NOT NULL,
    entity_key VARCHAR(512) NOT NULL,
    label VARCHAR(512),
    description TEXT,

    timestamp_start DOUBLE PRECISION,
    timestamp_end DOUBLE PRECISION,

    frame_id UUID REFERENCES video_frames(id) ON DELETE CASCADE,

    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    metadata JSONB,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT uq_graph_nodes_identity
        UNIQUE (video_id, node_type, entity_key),

    CONSTRAINT ck_graph_nodes_node_type
        CHECK (
            node_type IN (
                'VIDEO',
                'SCENE',
                'FRAME',
                'OBJECT',
                'TEXT',
                'CONCEPT'
            )
        ),

    CONSTRAINT ck_graph_nodes_confidence
        CHECK (
            confidence IS NULL
            OR (confidence >= 0.0 AND confidence <= 1.0)
        ),

    CONSTRAINT ck_graph_nodes_time_order
        CHECK (
            timestamp_start IS NULL
            OR timestamp_end IS NULL
            OR timestamp_end >= timestamp_start
        )
);


-- ============================================================================
-- 4. RELATIONAL GRAPH: EDGES
-- ============================================================================

ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS video_id UUID;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS node_type VARCHAR(32);
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS entity_key VARCHAR(512);
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS label VARCHAR(512);
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS description TEXT;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS timestamp_start DOUBLE PRECISION;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS timestamp_end DOUBLE PRECISION;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS frame_id UUID;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION DEFAULT 1.0;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS metadata JSONB;
ALTER TABLE graph_nodes ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW();


CREATE TABLE IF NOT EXISTS graph_edges (
    id UUID PRIMARY KEY,

    source_node_id UUID NOT NULL
        REFERENCES graph_nodes(id) ON DELETE CASCADE,

    target_node_id UUID NOT NULL
        REFERENCES graph_nodes(id) ON DELETE CASCADE,

    relationship VARCHAR(32) NOT NULL,

    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,

    timestamp_start DOUBLE PRECISION,
    timestamp_end DOUBLE PRECISION,

    metadata JSONB,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    CONSTRAINT ck_graph_edges_relationship
        CHECK (
            relationship IN (
                'CONTAINS',
                'DEPICTS',
                'BELONGS_TO',
                'FOLLOWED_BY',
                'PRECEDES',
                'SIMILAR_TO',
                'RELATED_TO',
                'SUPPORTS',
                'ASSOCIATED_WITH',
                'OCCURS_NEAR'
            )
        ),

    CONSTRAINT ck_graph_edges_no_self_loop
        CHECK (source_node_id <> target_node_id),

    CONSTRAINT ck_graph_edges_weight
        CHECK (
            weight IS NULL
            OR (weight >= 0.0 AND weight <= 1.0)
        ),

    CONSTRAINT ck_graph_edges_confidence
        CHECK (
            confidence IS NULL
            OR (confidence >= 0.0 AND confidence <= 1.0)
        ),

    CONSTRAINT ck_graph_edges_time_order
        CHECK (
            timestamp_start IS NULL
            OR timestamp_end IS NULL
            OR timestamp_end >= timestamp_start
        ),

    CONSTRAINT uq_graph_edges_relationship_once
        UNIQUE (source_node_id, target_node_id, relationship)
);


-- ============================================================================
-- 5. GRAPH INDEXES
-- ============================================================================

ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS source_node_id UUID;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS target_node_id UUID;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS relationship VARCHAR(32);
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS weight DOUBLE PRECISION DEFAULT 1.0;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION DEFAULT 1.0;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS timestamp_start DOUBLE PRECISION;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS timestamp_end DOUBLE PRECISION;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS metadata JSONB;
ALTER TABLE graph_edges ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW();


CREATE INDEX IF NOT EXISTS ix_graph_nodes_video_id
    ON graph_nodes(video_id);

CREATE INDEX IF NOT EXISTS ix_graph_nodes_node_type
    ON graph_nodes(node_type);

CREATE INDEX IF NOT EXISTS ix_graph_nodes_frame_id
    ON graph_nodes(frame_id);

CREATE INDEX IF NOT EXISTS idx_graph_nodes_video_type
    ON graph_nodes(video_id, node_type);


CREATE INDEX IF NOT EXISTS ix_graph_edges_source_node_id
    ON graph_edges(source_node_id);

CREATE INDEX IF NOT EXISTS ix_graph_edges_target_node_id
    ON graph_edges(target_node_id);

CREATE INDEX IF NOT EXISTS ix_graph_edges_relationship
    ON graph_edges(relationship);

-- Graph expansion filters by relationship on both endpoint directions.
CREATE INDEX IF NOT EXISTS idx_graph_edges_source_relationship
    ON graph_edges(source_node_id, relationship);

CREATE INDEX IF NOT EXISTS idx_graph_edges_target_relationship
    ON graph_edges(target_node_id, relationship);


-- ============================================================================
-- 6. ALEMBIC VERSION
-- ============================================================================
-- setup.py stamps the revision only after verifying that the live schema
-- matches it. The INSERT is therefore intentionally not part of this file.

CREATE TABLE IF NOT EXISTS alembic_version (
    version_num VARCHAR(32) NOT NULL,

    CONSTRAINT alembic_version_pkc
        PRIMARY KEY (version_num)
);


-- ============================================================================
-- VIDEOCTRL-F SCHEMA SETUP COMPLETE
-- ============================================================================
