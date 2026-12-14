"""SQLite storage (subset of Tech Spec §7 plus a `prompts` table for the Colab hand-off)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from adaptcode.config import ARMS

SCHEMA = """
CREATE TABLE IF NOT EXISTS problems (
  problem_id   TEXT PRIMARY KEY,          -- 'ds1000/<Library>/q<library_problem_id>'
  ds1000_id    INTEGER,
  library      TEXT NOT NULL,             -- normalised (§3): numpy, pandas, ...
  prompt       TEXT NOT NULL,
  test_code    TEXT NOT NULL,             -- DS-1000 code_context
  reference_code TEXT,
  perturbation_origin_id TEXT,
  perturbation_type TEXT,
  meta_json    TEXT
);
CREATE TABLE IF NOT EXISTS arms (
  arm_id        INTEGER PRIMARY KEY,
  source        TEXT NOT NULL,
  top_k         INTEGER NOT NULL,
  is_bandit_arm INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS retrievals (
  problem_id  TEXT NOT NULL REFERENCES problems,
  arm_id      INTEGER NOT NULL REFERENCES arms,
  snippets_json  TEXT NOT NULL,
  retrieval_ms   REAL,
  PRIMARY KEY (problem_id, arm_id)
);
-- Prompts built locally and shipped to Colab (prompts.jsonl). Not in the spec schema.
CREATE TABLE IF NOT EXISTS prompts (
  prompt_hash  TEXT PRIMARY KEY,
  problem_id   TEXT NOT NULL REFERENCES problems,
  arm_id       INTEGER NOT NULL REFERENCES arms,
  model_id     TEXT NOT NULL,
  decode_hash  TEXT NOT NULL,
  messages_json TEXT NOT NULL,
  prompt_tokens INTEGER,
  context_tokens INTEGER
);
CREATE TABLE IF NOT EXISTS generations (
  prompt_hash  TEXT NOT NULL,
  model_id     TEXT NOT NULL,
  decode_hash  TEXT NOT NULL,
  sample_idx   INTEGER NOT NULL DEFAULT 0,
  provider_version TEXT,
  problem_id   TEXT NOT NULL REFERENCES problems,
  arm_id       INTEGER NOT NULL REFERENCES arms,
  code         TEXT NOT NULL,
  raw_response TEXT,
  finish_reason TEXT,
  tokens_in    INTEGER, tokens_out INTEGER,
  gen_ms       REAL,
  created_at   TEXT DEFAULT (datetime('now')),
  PRIMARY KEY (prompt_hash, model_id, sample_idx)
);
-- One row per experiment condition: the full prompt built for this problem, arm and sample. Written by
-- the prompt builders for every condition, also when an identical prompt was already written for another
-- problem or arm (they then share one generation). `execute` runs exactly this prompt's answer against
-- this problem's test. Not in the spec schema (correction of 2026-10-27, analysis/README.md).
CREATE TABLE IF NOT EXISTS conditions (
  problem_id   TEXT NOT NULL REFERENCES problems,
  arm_id       INTEGER NOT NULL REFERENCES arms,
  model_id     TEXT NOT NULL,
  decode_hash  TEXT NOT NULL,
  sample_idx   INTEGER NOT NULL DEFAULT 0,
  prompt_hash  TEXT NOT NULL,
  PRIMARY KEY (problem_id, arm_id, model_id, decode_hash, sample_idx)
);
CREATE TABLE IF NOT EXISTS executions (
  problem_id   TEXT NOT NULL,
  arm_id       INTEGER NOT NULL,
  model_id     TEXT NOT NULL,
  decode_hash  TEXT NOT NULL,
  sample_idx   INTEGER NOT NULL DEFAULT 0,
  passed       INTEGER NOT NULL,
  exec_success INTEGER NOT NULL,
  error_type   TEXT,
  exec_ms      REAL,
  stderr_tail  TEXT,
  prompt_hash  TEXT,                      -- the generation that was run (conditions.prompt_hash)
  test_sha     TEXT,                      -- sha256 of the test_code it was scored with
  sandbox_image TEXT,                     -- image tag and id
  PRIMARY KEY (problem_id, arm_id, model_id, decode_hash, sample_idx)
);
-- Reference-solution sanity runs of the harness (not part of the matrix).
CREATE TABLE IF NOT EXISTS reference_checks (
  problem_id   TEXT PRIMARY KEY,
  passed       INTEGER NOT NULL,
  exec_success INTEGER NOT NULL,
  error_type   TEXT,
  exec_ms      REAL,
  stderr_tail  TEXT
);
CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE VIEW IF NOT EXISTS reward_matrix AS
  SELECT problem_id, arm_id, model_id, passed AS reward, exec_success
  FROM executions
  WHERE decode_hash = (SELECT value FROM config WHERE key = 'frozen_decode_hash')
    AND model_id = (SELECT value FROM config WHERE key = 'frozen_model_id')
    AND sample_idx = 0
    AND arm_id IN (SELECT arm_id FROM arms WHERE is_bandit_arm = 1);
CREATE TABLE IF NOT EXISTS replay_summary (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL                     -- JSON (policy table, headroom estimate)
);
"""


def connect(path: str | Path, init: bool = True) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    if init:
        con.executescript(SCHEMA)
        have = {r[1] for r in con.execute("PRAGMA table_info(executions)")}
        for col in ("prompt_hash", "test_sha", "sandbox_image"):    # DBs made before 2026-10-27
            if col not in have:
                con.execute(f"ALTER TABLE executions ADD COLUMN {col} TEXT")
        con.executemany(
            "INSERT OR IGNORE INTO arms(arm_id, source, top_k, is_bandit_arm) VALUES (?,?,?,1)",
            [(a["arm_id"], a["source"], a["top_k"]) for a in ARMS],
        )
        con.commit()
    return con


def get_config(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def add_condition(con: sqlite3.Connection, problem_id: str, arm_id: int, model_id: str, decode_hash: str,
                  sample_idx: int, prompt_hash: str) -> None:
    """Record which full prompt answers (problem, arm, sample). A condition never changes its prompt."""
    key = (problem_id, arm_id, model_id, decode_hash, sample_idx)
    row = con.execute("SELECT prompt_hash FROM conditions WHERE problem_id=? AND arm_id=? AND model_id=? "
                      "AND decode_hash=? AND sample_idx=?", key).fetchone()
    if row is None:
        con.execute("INSERT INTO conditions VALUES (?,?,?,?,?,?)", (*key, prompt_hash))
    elif row[0] != prompt_hash:
        raise ValueError(f"condition {key[:2]} sample {sample_idx} already maps to prompt {row[0][:12]}, "
                         f"not {prompt_hash[:12]}: the prompt builder changed")


def set_config(con: sqlite3.Connection, key: str, value: str, overwrite: bool = False) -> str:
    """Write a frozen config value. Returns the stored value (existing values win unless overwrite)."""
    cur = get_config(con, key)
    if cur is not None and not overwrite:
        return cur
    con.execute("INSERT OR REPLACE INTO config(key, value) VALUES (?,?)", (key, value))
    con.commit()
    return value
