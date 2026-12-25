"""Optional OpenDota collection; the supplied snapshot is sufficient offline.

Run from repository root: python -m src.collect_data --output data/new_dataset.csv
This requests new matches, not the original historical sample.
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests

from src.preprocessing import DATA_COLUMNS, validate_dataset

BASE_URL = "https://api.opendota.com/api"
QUERY = """
SELECT match_id, game_mode, lobby_type, duration, avg_rank_tier
FROM public_matches
WHERE game_mode = 22 AND lobby_type = 7
  AND duration BETWEEN 1500 AND 3600
  AND avg_rank_tier BETWEEN 51 AND 72
ORDER BY match_id DESC
LIMIT {limit}
"""


def get_json(session, endpoint, params=None, retries=4, delay=1.5):
    params = dict(params or {})
    api_key = os.getenv("OPENDOTA_API_KEY")
    if api_key:
        params["api_key"] = api_key
    for attempt in range(retries):
        try:
            response = session.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == retries - 1:
                    response.raise_for_status()
                wait = response.headers.get("Retry-After", "")
                time.sleep(max(delay * 2 ** attempt, float(wait) if wait.isdigit() else 0))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(delay * 2 ** attempt)


def collect(limit, delay):
    frames, failed = [], []
    with requests.Session() as session:
        payload = get_json(session, "explorer", {"sql": QUERY.format(limit=limit)}, delay=delay)
        if payload.get("err"):
            raise RuntimeError(f"Explorer query failed: {payload['err']}")
        rows = payload.get("rows", [])
        if not rows:
            raise RuntimeError("No matching public matches returned by the API.")
        for row in rows:
            match_id = row["match_id"]
            time.sleep(delay)
            try:
                match = get_json(session, f"matches/{match_id}", delay=delay)
                if (match.get("game_mode") != 22 or match.get("lobby_type") != 7
                        or not 1500 <= (match.get("duration") or 0) <= 3600
                        or len(match.get("players", [])) != 10):
                    raise ValueError("Match does not satisfy selection filters.")
                players = pd.DataFrame(match["players"])
                players["match_id"] = match_id
                players["duration"] = match["duration"]
                players = players.reindex(columns=DATA_COLUMNS)
                validate_dataset(players)
                frames.append(players)
                print(f"Collected {match_id}")
            except (requests.RequestException, ValueError, KeyError) as error:
                failed.append(match_id)
                # Avoid printing request URLs, which may contain the API key.
                print(f"Skipped {match_id}: {type(error).__name__}")
                if isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 429:
                    print("Rate limit persists; stopping to preserve the retrieved sample.")
                    break
    if not frames:
        raise RuntimeError("No valid matches collected; no output written.")
    df = pd.concat(frames, ignore_index=True)
    validate_dataset(df)
    return df, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--output", type=Path, default=Path("data/new_dataset.csv"))
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or args.delay < 0:
        parser.error("limit must be 1–100 and delay nonnegative")
    if args.output.exists():
        parser.error("output already exists; choose a different path")
    df, failed = collect(args.limit, args.delay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} player rows; {len(failed)} attempted matches skipped.")


if __name__ == "__main__":
    main()
