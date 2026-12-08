"""A small synthetic dataset in the raw file's exact format, so tests need no download.

Demand follows commute peaks on working days and a midday hump otherwise, scales with
temperature and drops in bad weather. Temperature follows the season, so a winter window
and a late-spring window drift apart the way the real data does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAYS = {pd.Timestamp("2011-01-17"), pd.Timestamp("2011-02-21"), pd.Timestamp("2011-05-30")}
WEATHER_FACTOR = np.array([0.0, 1.0, 0.85, 0.45, 0.2])


def make_raw(
    start: str = "2011-01-01", days: int = 181, seed: int = 7, gaps: int = 12
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h")
    n = len(ts)
    day = ts.normalize()
    hour = ts.hour.to_numpy()
    dow = ts.day_of_week.to_numpy()
    holiday = np.asarray(day.isin(list(HOLIDAYS)), dtype=bool)
    working = (dow < 5) & ~holiday

    doy = ts.day_of_year.to_numpy()
    temp = np.clip(
        0.5 - 0.3 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 0.05, n), 0.02, 1
    )
    atemp = np.clip(temp * 0.95 + rng.normal(0, 0.02, n), 0, 1)
    hum = np.clip(rng.normal(0.6, 0.15, n), 0, 1)
    windspeed = np.clip(rng.gamma(2.0, 0.08, n), 0, 1)
    weathersit = rng.choice([1, 2, 3, 4], p=[0.64, 0.27, 0.085, 0.005], size=n)

    commute = 300 * np.exp(-(((hour - 8) / 1.5) ** 2)) + 350 * np.exp(-(((hour - 17.5) / 2) ** 2))
    leisure = 260 * np.exp(-(((hour - 14) / 3.5) ** 2))
    base = 15 + np.where(working, commute, leisure) + 40 * np.exp(-(((hour - 13) / 4) ** 2))
    rate = base * (0.35 + 1.3 * temp) * WEATHER_FACTOR[weathersit]
    cnt = rng.poisson(rate)
    casual = rng.binomial(cnt, 0.2)

    frame = pd.DataFrame(
        {
            "dteday": day.strftime("%Y-%m-%d"),
            "season": ((ts.month.to_numpy() % 12) // 3) + 1,
            "yr": ts.year.to_numpy() - 2011,
            "mnth": ts.month.to_numpy(),
            "hr": hour,
            "holiday": holiday.astype("int64"),
            "weekday": (dow + 1) % 7,
            "workingday": working.astype("int64"),
            "weathersit": weathersit,
            "temp": temp.round(2),
            "atemp": atemp.round(4),
            "hum": hum.round(2),
            "windspeed": windspeed.round(4),
            "casual": casual,
            "registered": cnt - casual,
            "cnt": cnt,
        }
    )
    # Remove a few hours after the first week, like the gaps in the real file.
    drop = rng.choice(np.arange(24 * 8, n), size=gaps, replace=False)
    kept: pd.DataFrame = frame.drop(index=frame.index[drop]).reset_index(drop=True)
    kept.insert(0, "instant", np.arange(1, len(kept) + 1))
    return kept
