CREATE TABLE IF NOT EXISTS trades (
  id TEXT PRIMARY KEY,
  sent_at INTEGER NOT NULL,
  resolved_at INTEGER,
  stage INTEGER NOT NULL,
  payload TEXT NOT NULL,
  observed_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS trades_sent_at ON trades(sent_at DESC);
CREATE TABLE IF NOT EXISTS feed_metadata (
  id INTEGER PRIMARY KEY CHECK(id = 1),
  payload TEXT NOT NULL
);
