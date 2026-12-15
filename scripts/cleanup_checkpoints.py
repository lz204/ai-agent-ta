"""Prune LangGraph checkpoints older than N days (default 30).

SQLite checkpoints grow with every node step.  This script removes threads
whose newest checkpoint is older than the cutoff; it never touches the learning
DB (``ta.sqlite``) except via the optional ``--usage-days`` flag.

Usage:
    python scripts/cleanup_checkpoints.py --days 30 --dry-run
    python scripts/cleanup_checkpoints.py --days 30
    python scripts/cleanup_checkpoints.py --days 30 --usage-days 90
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.maintenance import prune_checkpoints, purge_old_usage  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--usage-days", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--checkpoint-db", default=str(settings.checkpoint_path))
    args = ap.parse_args()
    cutoff = time.time() - args.days * 86400
    cp = Path(args.checkpoint_db)
    if not cp.exists():
        print("no checkpoint database at", cp)
        return
    conn = sqlite3.connect(str(cp), timeout=15.0)
    try:
        stale = prune_checkpoints(conn, cutoff, dry_run=args.dry_run)
        print(json.dumps({
            "checkpoint_db": str(cp), "cutoff_days": args.days, "dry_run": args.dry_run,
            "threads": len(stale), "thread_ids": stale[:20],
        }, ensure_ascii=False))
        if args.usage_days > 0 and Path(settings.db_path).exists():
            db = sqlite3.connect(str(settings.db_path), timeout=15.0)
            db.row_factory = sqlite3.Row
            try:
                n = purge_old_usage(db, time.time() - args.usage_days * 86400, dry_run=args.dry_run)
            finally:
                db.close()
            print(json.dumps({"usage_days": args.usage_days, "rows": n, "dry_run": args.dry_run}, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
