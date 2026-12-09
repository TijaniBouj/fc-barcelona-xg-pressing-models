"""Download pinned StatsBomb open data and build tidy parquet tables.

Outputs (data/processed/):
  matches.parquet         every match in the open data, with flags
  shots.parquet           every men's shot, with event context
  freeze_frames.parquet   shot freeze-frames (one row per player)
  events.parquet          light event table for the men's 360 pool and the two 2019/20 Clasicos
  frames360.parquet       360 frames: every event in Barca 2020/21, Pressure events elsewhere
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from barca_analytics.config import PROCESSED, load_config  # noqa: E402
from barca_analytics.data import statsbomb as sb  # noqa: E402

CFG = load_config("sources")


def _job(args):
    mid, with_360, keep_events, all_frames = args
    out = sb.parse_match(mid, with_360=with_360, keep_events=keep_events)
    if "frames360" in out and not all_frames and len(out["frames360"]):
        press_ids = set(out["events"].loc[out["events"].type == "Pressure", "id"])
        out["frames360"] = out["frames360"][out["frames360"].id.isin(press_ids)]
    return out


def main():
    print("matches table ...", flush=True)
    m = sb.matches_table()
    m.to_parquet(PROCESSED / "matches.parquet", index=False)
    men = m[m.gender == "male"]
    test = CFG["statsbomb"]["barca_test_season"]
    barca_test = set(
        men[(men.competition_id == test["competition_id"]) & (men.season_id == test["season_id"]) & men.is_barca].match_id
    )
    clasicos = {x["statsbomb_id"] for x in CFG["skillcorner"]["matches"]}
    pool360 = set(men[men.has_360].match_id)
    print(f"men's matches: {len(men)}  | 360 pool: {len(pool360)} | Barca 20/21: {len(barca_test)}", flush=True)

    sb.prefetch([f"events/{i}.json" for i in men.match_id], desc="events")
    sb.prefetch([f"three-sixty/{i}.json" for i in pool360], workers=8, desc="360")

    jobs = [
        (int(i), i in pool360, (i in pool360) or (i in clasicos), i in barca_test)
        for i in men.match_id
    ]
    parts: dict[str, list] = {}
    with ProcessPoolExecutor(6) as ex:
        for k, out in enumerate(ex.map(_job, jobs, chunksize=4)):
            for name, df in out.items():
                if len(df):
                    parts.setdefault(name, []).append(df)
            if (k + 1) % 250 == 0:
                print(f"  parsed {k + 1}/{len(jobs)}", flush=True)

    for name, dfs in parts.items():
        df = pd.concat(dfs, ignore_index=True)
        df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows", flush=True)


if __name__ == "__main__":
    main()
