# Data

`raw/zb_hourly_yahoo_2024-12-11_2026-12-08.csv` is the frozen input for every published number: hourly `ZB=F` bars from Yahoo Finance, downloaded 2026-12-09 and trimmed to whole sessions. Columns: `datetime_utc, open, high, low, close, volume`.

The file is unmodified vendor data. Cleaning (tick-grid snapping, splice exclusion) happens in code and is logged in `results/excluded_sessions.csv`.
