CREATE TABLE IF NOT EXISTS store_meta (
    name  TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (name)
);

CREATE TABLE IF NOT EXISTS archived_metrics (
    metric     TEXT NOT NULL,
    series     TEXT NOT NULL,
    header     TEXT NOT NULL,
    family     TEXT NOT NULL DEFAULT '',
    uuid_label TEXT NOT NULL DEFAULT '',
    scale      REAL NOT NULL DEFAULT 1,
    reducer    TEXT NOT NULL DEFAULT 'avg',
    agg        TEXT NOT NULL DEFAULT 'mean',
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    PRIMARY KEY (metric)
);

CREATE TABLE IF NOT EXISTS scrape_windows (
    cluster        TEXT    NOT NULL,
    window_start   INTEGER NOT NULL,
    window_seconds INTEGER NOT NULL,
    step           INTEGER NOT NULL,
    metrics        TEXT    NOT NULL DEFAULT '',
    partitions     TEXT    NOT NULL DEFAULT '',
    status         TEXT    NOT NULL
                   CHECK (status IN ('complete', 'partial', 'empty', 'failed')),
    collected_at   TEXT    NOT NULL,
    attempts       INTEGER NOT NULL DEFAULT 1,
    jobs           INTEGER NOT NULL DEFAULT 0,
    gpus           INTEGER NOT NULL DEFAULT 0,
    fragments      INTEGER NOT NULL DEFAULT 0,
    runs_found     INTEGER NOT NULL DEFAULT 0,
    runs_stored    INTEGER NOT NULL DEFAULT 0,
    runs_skipped   INTEGER NOT NULL DEFAULT 0,
    runs_empty     INTEGER NOT NULL DEFAULT 0,
    runs_failed    INTEGER NOT NULL DEFAULT 0,
    runs_thin      INTEGER NOT NULL DEFAULT 0,
    runs_kept      INTEGER NOT NULL DEFAULT 0,
    host_filter    TEXT    NOT NULL DEFAULT '',
    presence       TEXT    NOT NULL DEFAULT ''
                   CHECK (presence IN ('', 'last_over_time', 'bare', 'timestamp')),
    detail         TEXT    NOT NULL DEFAULT '',
    archived_to    TEXT    NOT NULL DEFAULT '',
    covered_from   INTEGER,
    covered_until  INTEGER,
    PRIMARY KEY (cluster, window_start),
    CHECK (window_seconds > 0),
    CHECK (window_start % window_seconds = 0),
    CHECK (step > 0)
);

CREATE TABLE IF NOT EXISTS archived_jobs (
    cluster    TEXT    NOT NULL,
    jobid_raw  INTEGER NOT NULL,
    run_start  INTEGER NOT NULL,
    jobid      TEXT    NOT NULL,
    state      TEXT    NOT NULL,
    partition  TEXT    NOT NULL DEFAULT '',
    user       TEXT    NOT NULL DEFAULT '',
    account    TEXT    NOT NULL DEFAULT '',
    qos        TEXT    NOT NULL DEFAULT '',
    gpu_model  TEXT    NOT NULL DEFAULT '',
    gpus_alloc INTEGER NOT NULL DEFAULT 0,
    nodes      INTEGER NOT NULL DEFAULT 0,
    submitted_at INTEGER,
    eligible_at  INTEGER,
    started_at INTEGER,
    ended_at   INTEGER,
    elapsed_s  INTEGER,
    timelimit_s     INTEGER,
    timelimit       TEXT    NOT NULL DEFAULT '',
    cpus_alloc      INTEGER NOT NULL DEFAULT 0,
    mem_alloc_bytes INTEGER NOT NULL DEFAULT 0,
    first_seen TEXT    NOT NULL,
    last_seen  TEXT    NOT NULL,
    collected_at TEXT  NOT NULL DEFAULT '',
    series_at  TEXT    NOT NULL DEFAULT '',
    metrics    TEXT    NOT NULL DEFAULT '',
    expired_at TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (cluster, jobid_raw, run_start)
);

CREATE INDEX IF NOT EXISTS job_ended     ON archived_jobs (cluster, ended_at);
CREATE INDEX IF NOT EXISTS job_user      ON archived_jobs (cluster, user, ended_at);
CREATE INDEX IF NOT EXISTS job_partition ON archived_jobs (cluster, partition, ended_at);
CREATE INDEX IF NOT EXISTS job_display   ON archived_jobs (jobid);

CREATE TABLE IF NOT EXISTS archived_gpus (
    cluster   TEXT    NOT NULL,
    jobid_raw INTEGER NOT NULL,
    run_start INTEGER NOT NULL,
    uuid      TEXT    NOT NULL,
    node      TEXT    NOT NULL DEFAULT '',
    minor     TEXT    NOT NULL DEFAULT '',
    model     TEXT    NOT NULL DEFAULT '',
    mig       INTEGER NOT NULL DEFAULT 0 CHECK (mig IN (0, 1)),
    PRIMARY KEY (cluster, jobid_raw, run_start, uuid)
);

CREATE TABLE IF NOT EXISTS archived_nodes (
    cluster      TEXT    NOT NULL,
    jobid_raw    INTEGER NOT NULL,
    run_start    INTEGER NOT NULL,
    node         TEXT    NOT NULL,
    cpus         INTEGER NOT NULL DEFAULT 0,
    total_memory INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (cluster, jobid_raw, run_start, node)
);

CREATE TABLE IF NOT EXISTS gpu_scrapes (
    cluster      TEXT    NOT NULL,
    jobid_raw    INTEGER NOT NULL,
    run_start    INTEGER NOT NULL,
    uuid         TEXT    NOT NULL,
    metric       TEXT    NOT NULL,

    step         INTEGER NOT NULL,
    first_stamp  INTEGER NOT NULL,
    last_stamp   INTEGER NOT NULL,

    expected     INTEGER NOT NULL,
    arrived      INTEGER NOT NULL,

    min          REAL,
    max          REAL,
    sum          REAL,
    value_first  REAL,
    value_last   REAL,

    encoding     TEXT    NOT NULL
                 CHECK (encoding IN ('f4', 'f4z', 'f8', 'f8z', 'gone')),
    series       BLOB,
    units_version INTEGER NOT NULL DEFAULT 1,

    PRIMARY KEY (cluster, jobid_raw, run_start, uuid, metric),

    CHECK (step > 0),
    CHECK (last_stamp >= first_stamp),
    CHECK ((last_stamp - first_stamp) % step = 0),
    CHECK (expected = (last_stamp - first_stamp) / step + 1),
    CHECK (arrived BETWEEN 0 AND expected)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS host_scrapes (
    cluster      TEXT    NOT NULL,
    jobid_raw    INTEGER NOT NULL,
    run_start    INTEGER NOT NULL,
    node         TEXT    NOT NULL,
    metric       TEXT    NOT NULL,

    step         INTEGER NOT NULL,
    first_stamp  INTEGER NOT NULL,
    last_stamp   INTEGER NOT NULL,

    expected     INTEGER NOT NULL,
    arrived      INTEGER NOT NULL,

    min          REAL,
    max          REAL,
    sum          REAL,
    value_first  REAL,
    value_last   REAL,

    encoding     TEXT    NOT NULL
                 CHECK (encoding IN ('f4', 'f4z', 'f8', 'f8z', 'gone')),
    series       BLOB,
    units_version INTEGER NOT NULL DEFAULT 1,

    PRIMARY KEY (cluster, jobid_raw, run_start, node, metric),

    CHECK (step > 0),
    CHECK (last_stamp >= first_stamp),
    CHECK ((last_stamp - first_stamp) % step = 0),
    CHECK (expected = (last_stamp - first_stamp) / step + 1),
    CHECK (arrived BETWEEN 0 AND expected)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS job_metrics (
    cluster     TEXT    NOT NULL,
    jobid_raw   INTEGER NOT NULL,
    run_start   INTEGER NOT NULL,
    level       TEXT    NOT NULL CHECK (level IN ('job', 'gpu', 'node', 'host')),
    unit        TEXT    NOT NULL,
    metric      TEXT    NOT NULL,
    ended_at    INTEGER,

    value       REAL,

    samples     INTEGER NOT NULL DEFAULT 0,
    expected    INTEGER NOT NULL DEFAULT 0,
    total       REAL,
    min         REAL,
    max         REAL,
    value_first REAL,
    value_last  REAL,
    first_stamp INTEGER,
    last_stamp  INTEGER,
    closed_at   TEXT    NOT NULL DEFAULT '',
    units_version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (cluster, jobid_raw, run_start, level, unit, metric)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS job_metrics_ended ON job_metrics (cluster, ended_at);

DROP VIEW IF EXISTS job_metric_coverage;
CREATE VIEW job_metric_coverage AS
SELECT cluster, jobid_raw, run_start, uuid, metric,
       expected,
       arrived,
       first_stamp,
       last_stamp,
       step,
       CASE WHEN encoding = 'gone' THEN 1 ELSE 0 END AS pruned
FROM gpu_scrapes;

DROP VIEW IF EXISTS job_window_cover;
CREATE VIEW job_window_cover AS
SELECT cluster, jobid_raw, run_start,
       CASE WHEN collected_at <> '' THEN 1 ELSE 0 END AS collected,
       collected_at
FROM archived_jobs;

DROP VIEW IF EXISTS job_quality;
CREATE VIEW job_quality AS
SELECT j.cluster, j.jobid_raw, j.run_start, j.jobid, j.user, j.partition, j.state,
       j.started_at, j.ended_at,
       CASE WHEN j.collected_at <> '' THEN 1 ELSE 0 END AS collected,
       MIN(m.expected)                   AS min_expected,
       MIN(1.0 * m.arrived / m.expected) AS min_coverage,
       COUNT(DISTINCT m.uuid)            AS gpus,
       COUNT(DISTINCT m.metric)          AS metrics
FROM archived_jobs j
LEFT JOIN job_metric_coverage m
  ON m.cluster = j.cluster AND m.jobid_raw = j.jobid_raw
 AND m.run_start = j.run_start
GROUP BY j.cluster, j.jobid_raw, j.run_start;
