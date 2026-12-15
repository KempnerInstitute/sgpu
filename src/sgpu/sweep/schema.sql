CREATE TABLE IF NOT EXISTS sweep_runs (
    run_id        TEXT    NOT NULL,
    partition     TEXT    NOT NULL,
    source_file   TEXT    NOT NULL,
    loaded_at     TEXT    NOT NULL,
    jobs          INTEGER NOT NULL,
    qualified     INTEGER NOT NULL,
    verdict_window TEXT   NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, partition)
);

CREATE TABLE IF NOT EXISTS job_observations (
    run_id      TEXT    NOT NULL,
    partition   TEXT    NOT NULL,
    jobid       TEXT    NOT NULL,
    name        TEXT    NOT NULL DEFAULT '',
    user        TEXT    NOT NULL DEFAULT '',
    account     TEXT    NOT NULL DEFAULT '',
    label       TEXT    NOT NULL,
    verdict     TEXT    NOT NULL DEFAULT '',
    withheld    TEXT    NOT NULL DEFAULT '',
    qualified   INTEGER NOT NULL CHECK (qualified IN (0, 1)),
    summary     TEXT    NOT NULL DEFAULT '',
    observed_at TEXT    NOT NULL,
    action      TEXT    NOT NULL DEFAULT 'none'
                CHECK (action IN ('none', 'notified', 'killed')),
    gpu_label     TEXT    NOT NULL DEFAULT '',
    gpu_verdict   TEXT    NOT NULL DEFAULT '',
    gpu_qualified INTEGER NOT NULL DEFAULT 0 CHECK (gpu_qualified IN (0, 1)),
    timelimit_s     INTEGER,
    timelimit       TEXT    NOT NULL DEFAULT '',
    cpus_alloc      INTEGER NOT NULL DEFAULT 0,
    mem_alloc_bytes INTEGER NOT NULL DEFAULT 0,
    gpus_alloc      INTEGER NOT NULL DEFAULT 0,
    nodes           INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, partition, jobid)
);

CREATE TABLE IF NOT EXISTS observation_sweep_metrics (
    run_id    TEXT NOT NULL,
    partition TEXT NOT NULL,
    jobid     TEXT NOT NULL,
    metric    TEXT NOT NULL,
    mean      REAL,
    PRIMARY KEY (run_id, partition, jobid, metric)
);

CREATE TABLE IF NOT EXISTS observation_metrics (
    run_id      TEXT    NOT NULL,
    partition   TEXT    NOT NULL,
    jobid       TEXT    NOT NULL,
    unit        TEXT    NOT NULL,
    metric      TEXT    NOT NULL,
    model       TEXT    NOT NULL DEFAULT '',
    n           INTEGER,
    expected    INTEGER,
    min         REAL,
    max         REAL,
    mean        REAL,
    swing       REAL,
    below_share REAL,
    idlemax_s   INTEGER,
    idle_s      INTEGER,
    active_s    INTEGER,
    missing_s   INTEGER,
    shape       TEXT,
    PRIMARY KEY (run_id, partition, jobid, unit, metric)
);

CREATE INDEX IF NOT EXISTS obs_qualified ON job_observations (qualified, observed_at);
CREATE INDEX IF NOT EXISTS obs_jobid     ON job_observations (jobid);
CREATE INDEX IF NOT EXISTS obs_account   ON job_observations (account, observed_at);
CREATE INDEX IF NOT EXISTS obs_partition ON job_observations (partition, observed_at);

CREATE TABLE IF NOT EXISTS job_actions (
    jobid      TEXT NOT NULL,
    start_s    INTEGER NOT NULL DEFAULT 0,
    action     TEXT NOT NULL CHECK (action IN ('kill', 'email')),
    status     TEXT NOT NULL CHECK (status IN ('planned', 'done', 'skipped', 'failed')),
    decided_at TEXT NOT NULL,
    run_id     TEXT NOT NULL DEFAULT '',
    partition  TEXT NOT NULL DEFAULT '',
    user       TEXT NOT NULL DEFAULT '',
    target     TEXT NOT NULL DEFAULT '',
    batch      TEXT NOT NULL DEFAULT '',
    detail     TEXT NOT NULL DEFAULT '',
    source     TEXT NOT NULL DEFAULT '',
    outcome    TEXT NOT NULL DEFAULT '',
    attempt    TEXT NOT NULL DEFAULT '',
    jobid_raw  TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (jobid, start_s, action, source)
);

CREATE INDEX IF NOT EXISTS act_status  ON job_actions (status, decided_at);
CREATE INDEX IF NOT EXISTS act_user    ON job_actions (user, action);
CREATE INDEX IF NOT EXISTS act_decided ON job_actions (decided_at);
CREATE INDEX IF NOT EXISTS act_run     ON job_actions (run_id, partition);

CREATE TABLE IF NOT EXISTS sweep_health (
    run_id          TEXT    NOT NULL,
    partition       TEXT    NOT NULL,
    swept_at        TEXT    NOT NULL,
    window          TEXT    NOT NULL DEFAULT '',
    slurm_jobs      INTEGER NOT NULL DEFAULT 0,
    classified_jobs INTEGER NOT NULL DEFAULT 0,
    measured_jobs   INTEGER NOT NULL DEFAULT 0,
    no_data_jobs    INTEGER NOT NULL DEFAULT 0,
    wasteful_jobs   INTEGER NOT NULL DEFAULT 0,
    qualified_jobs  INTEGER NOT NULL DEFAULT 0,
    gpu_wasteful_jobs  INTEGER NOT NULL DEFAULT 0,
    gpu_qualified_jobs INTEGER NOT NULL DEFAULT 0,
    power_units     INTEGER NOT NULL DEFAULT 0,
    zero_power_units INTEGER NOT NULL DEFAULT 0,
    power_gpus      INTEGER,
    zero_power_gpus INTEGER,
    identity_ok     INTEGER NOT NULL DEFAULT 1 CHECK (identity_ok IN (0, 1)),
    coverage        REAL,
    healthy         INTEGER CHECK (healthy IN (0, 1)),
    reasons         TEXT    NOT NULL DEFAULT '',
    notes           TEXT    NOT NULL DEFAULT '',
    judged_labels   TEXT    NOT NULL DEFAULT '',
    problem_nodes   TEXT    NOT NULL DEFAULT '',
    silent_nodes    TEXT    NOT NULL DEFAULT '',
    snapshot        TEXT    NOT NULL DEFAULT '',
    idle_rule       TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, partition)
);

CREATE INDEX IF NOT EXISTS health_partition ON sweep_health (partition, swept_at);

CREATE TABLE IF NOT EXISTS health_checks (
    run_id     TEXT NOT NULL,
    partition  TEXT NOT NULL,
    check_name TEXT NOT NULL,
    scope      TEXT NOT NULL CHECK (scope IN ('cluster', 'partition')),
    outcome    TEXT NOT NULL CHECK (outcome IN ('pass', 'refused', 'note', 'unchecked')),
    message    TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, partition, check_name)
);

CREATE INDEX IF NOT EXISTS checks_outcome ON health_checks (check_name, outcome, run_id);

CREATE TABLE IF NOT EXISTS round_health (
    run_id             TEXT    NOT NULL PRIMARY KEY,
    decided_at         TEXT    NOT NULL,
    healthy            INTEGER NOT NULL CHECK (healthy IN (0, 1)),
    reasons            TEXT    NOT NULL DEFAULT '',
    unchecked          TEXT    NOT NULL DEFAULT '',
    partitions_judged  INTEGER NOT NULL DEFAULT 0,
    partitions_refused INTEGER NOT NULL DEFAULT 0,
    classified_jobs    INTEGER NOT NULL DEFAULT 0,
    confirmed_jobs     INTEGER NOT NULL DEFAULT 0,
    snapshot           TEXT    NOT NULL DEFAULT ''
);

CREATE VIEW IF NOT EXISTS repeat_offenders AS
SELECT jobid,
       COALESCE(start_s, 0) AS start_s,
       MAX(name)                AS name,
       MAX(user)                AS user,
       MAX(account)             AS account,
       MAX(partition)           AS partition,
       COUNT(*)                 AS strikes,
       MIN(observed_at)         AS first_seen,
       MAX(observed_at)         AS last_seen
FROM job_observations
WHERE qualified = 1
GROUP BY jobid, COALESCE(start_s, 0);
