# Data

`dota_dataset.csv` is the original snapshot supplied with the project: 760 player-match rows, 19 columns, 76 complete matches, two teams of five per match. The CSV has 37 missing rank tiers and no missing values in the other recorded fields.

Source: OpenDota public API. The original collection queried `public_matches` in Explorer with `game_mode = 22`, `lobby_type = 7`, match duration 1500–3600 seconds, and average rank tier 51–72, then requested each match's player details. Some requests failed or were rate-limited. Rank tier is a categorical representation of medal/rank, not exact MMR; individual ranks can fall outside the match-average filter. The CSV does not retain the match-level query results, exact patch or retrieval timestamp, so those original filters cannot all be independently verified from this file.

| Fields | Meaning |
| --- | --- |
| match_id, hero_id | Match and hero identifiers |
| rank_tier, team_number | Recorded rank tier (may be missing), team |
| kills, deaths, assists | End-of-match combat counters |
| gold_per_min, xp_per_min | Economy/experience rates |
| net_worth, gold_spent | Final net worth and spent gold |
| hero_damage, tower_damage, hero_healing | Total damage and healing |
| last_hits, denies | Last-hit and deny counts |
| leaver_status, duration, win | Leaving status, match seconds, result |

The snapshot does not contain player account IDs, names, chat logs or verified sabotage labels; match IDs may still link back to publicly accessible match records. Do not equate any single statistic with intent. Review the provider's current data reuse terms and attribution requirements before any public redistribution. No new data license is asserted here.

The original snapshot is kept immutable. New collections default to a different file.
