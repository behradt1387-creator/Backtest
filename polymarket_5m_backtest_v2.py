#!/usr/bin/env python3
"""
Polymarket 5-Minute Crypto Binary Contracts ($0.01 Passive Maker)
Phase 1.5 — Baseline-Killer Quantitative Research Pipeline (5-Share Native, Multi-Asset)

Upgrades over Phase 1:
  - Native share-based sizing (default: 5 shares @ $0.01 = $0.05/side).
  - Exact closed-form Student-t (df=3) fat-tail fair-value pricing + Binance/Chainlink
    basis buffer (eliminates premature Gaussian cancels that threw away 71.5% of wins).
  - Polymarket live trade-tape divergence signals (<= 4.5c pre-flush detector).
  - Dynamic Cancel + Re-Entry interval evaluation (B5).
  - Full Post-TWAP Win/Loss Autopsy of B0_Raw_Baseline by fill-second and adverse bps.
  - Combined multi-asset portfolio metrics + small-bankroll Monte Carlo ($25..$1,000).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import io
import json
import math
import os
import random
import statistics
import time
import zipfile
from array import array
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

# ==============================================================================
# Constants & Endpoints
# ==============================================================================
GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
DATA_API_V2_TRADES_URL = "https://data-api.polymarket.com/v2/trades"
BINANCE_VISION_ZIP_TMPL = (
    "https://data.binance.vision/data/spot/daily/klines/{symbol}/1s/{symbol}-1s-{date}.zip"
)
BINANCE_DATA_API_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"

ASSET_TO_BINANCE_SYMBOL = {
    "btc": "BTCUSDT",
    "eth": "ETHUSDT",
    "sol": "SOLUSDT",
    "xrp": "XRPUSDT",
}

CANDLE_SEC = 300
TWAP_WINDOW_SEC = 60
TWAP_START_SEC = CANDLE_SEC - TWAP_WINDOW_SEC  # 240
DEFAULT_TWAP_REGIME_DATE = "2026-08-14"

PRE_ORDER_WINDOW_SEC = 15
POST_CANDLE_GRACE_SEC = 5
LOW_PRICE_THRESHOLD = 0.0105
HIGH_PRICE_THRESHOLD = 0.9895
TAPE_WARN_LOW = 0.045
TAPE_WARN_HIGH = 0.955
IRST_OFFSET_SEC = 3 * 3600 + 30 * 60
LATENCIES_SEC = (2, 3)

CORE_STRATEGIES = [
    "B0_Raw_Baseline",
    "B1_Surgical_DeadLock_Cancel",
    "B2_TWAP_LockIn_Aggressive",
    "B3_TapeDivergence_Sniper",
    "B4_Asymmetric_Blowout_Guard",
    "B5_Dynamic_Cancel_ReEntry",
]

AUTOPSY_TIME_BINS = [
    ("000-060s", 0.0, 60.0),
    ("060-120s", 60.0, 120.0),
    ("120-180s", 120.0, 180.0),
    ("180-240s", 180.0, 240.0),
    ("240-260s", 240.0, 260.0),
    ("260-280s", 260.0, 280.0),
    ("280-290s", 280.0, 290.0),
    ("290-305s", 290.0, 306.0),
]

AUTOPSY_BPS_BINS = [
    ("<=05bps", -1e9, 5.0),
    ("05-12bps", 5.0, 12.0),
    ("12-20bps", 12.0, 20.0),
    ("20-35bps", 20.0, 35.0),
    ("35-60bps", 35.0, 60.0),
    (">60bps", 60.0, 1e9),
]

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SQRT_2 = math.sqrt(2.0)
SQRT_3 = math.sqrt(3.0)
INV_PI = 1.0 / math.pi


def student_t3_cdf(z: float) -> float:
    """
    Exact closed-form CDF of unit-variance Student-t (df=3) fat-tail distribution.
    For standardized z (sigma=1), scale x = z * sqrt(3) so Var(X)=1 while preserving df=3 tails.
    """
    x = z * SQRT_3
    return 0.5 + INV_PI * (math.atan(x / SQRT_3) + (x * SQRT_3) / (3.0 + x * x))


def two_sided_p_from_t(t_stat: float) -> float:
    return math.erfc(abs(t_stat) / SQRT_2)


def safe_json_list(val: Any) -> List[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def parse_timestamp_sec(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        if v >= 1e14:
            return v / 1_000_000.0
        if v >= 1e11:
            return v / 1_000.0
        return v
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return parse_timestamp_sec(float(s))
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None
    return None


def map_outcome_side(label: str) -> Optional[str]:
    low = label.strip().lower()
    if low in ("up", "yes", "higher", "long", "above") or "up" in low:
        return "UP"
    if low in ("down", "no", "lower", "short", "below") or "down" in low:
        return "DOWN"
    return None


def bin_label(val: float, bins: List[Tuple[str, float, float]]) -> str:
    for name, lo, hi in bins:
        if lo <= val < hi:
            return name
    return bins[-1][0]


# ==============================================================================
# Resilient Async HTTP Client (HTTP/1.1, Exponential Backoff + Jitter)
# ==============================================================================
class AsyncHTTPClient:
    def __init__(self, concurrency: int = 10, timeout_sec: int = 25):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.connector = aiohttp.TCPConnector(
            limit=max(20, concurrency * 3),
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
        self.session: Optional[aiohttp.ClientSession] = None
        self.stats = defaultdict(int)

    async def __aenter__(self) -> "AsyncHTTPClient":
        self.session = aiohttp.ClientSession(
            connector=self.connector,
            timeout=self.timeout,
            headers={
                "User-Agent": "PolymarketQuantResearch/2.0",
                "Accept": "application/json",
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self.session:
            await self.session.close()

    async def get_json(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        max_retries: int = 6,
    ) -> Tuple[int, Optional[Any]]:
        assert self.session is not None
        for attempt in range(max_retries):
            try:
                async with self.semaphore:
                    async with self.session.get(url, params=params) as resp:
                        status = resp.status
                        if status == 200:
                            data = await resp.json(content_type=None)
                            return status, data
                        if status in (400, 404, 410):
                            self.stats[f"http_{status}"] += 1
                            return status, None
                        if status == 429 or status >= 500:
                            self.stats[f"retry_{status}"] += 1
                            retry_after = resp.headers.get("Retry-After")
                            if retry_after:
                                try:
                                    wait = float(retry_after)
                                except ValueError:
                                    wait = (1.6 ** attempt) + random.uniform(0.2, 0.9)
                            else:
                                wait = min(30.0, (1.7 ** attempt) + random.uniform(0.2, 1.0))
                            await asyncio.sleep(wait)
                            continue
                        self.stats[f"http_{status}"] += 1
                        return status, None
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                self.stats["net_retry"] += 1
                wait = min(25.0, (1.6 ** attempt) + random.uniform(0.2, 0.9))
                await asyncio.sleep(wait)
        self.stats["failed_after_retries"] += 1
        return 0, None

    async def get_bytes(self, url: str, max_retries: int = 4) -> Tuple[int, Optional[bytes]]:
        assert self.session is not None
        for attempt in range(max_retries):
            try:
                async with self.semaphore:
                    async with self.session.get(url) as resp:
                        status = resp.status
                        if status == 200:
                            return status, await resp.read()
                        if status == 404:
                            return 404, None
                        if status == 429 or status >= 500:
                            await asyncio.sleep(min(20.0, (1.6 ** attempt) + random.uniform(0.2, 0.8)))
                            continue
                        return status, None
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                await asyncio.sleep(min(20.0, (1.6 ** attempt) + random.uniform(0.2, 0.8)))
        return 0, None


# ==============================================================================
# Binance Vision 1s Spot Data Loader
# ==============================================================================
class DaySpotData:
    __slots__ = ("day_start_ts", "opens", "closes", "source")

    def __init__(self, day_start_ts: int, source: str):
        self.day_start_ts = day_start_ts
        self.opens = array("d", [math.nan] * 86400)
        self.closes = array("d", [math.nan] * 86400)
        self.source = source

    def forward_fill(self) -> int:
        filled = 0
        first_valid = math.nan
        for i in range(86400):
            if not math.isnan(self.closes[i]):
                first_valid = self.opens[i] if not math.isnan(self.opens[i]) else self.closes[i]
                break
        if math.isnan(first_valid):
            return 0
        last_c = first_valid
        for i in range(86400):
            if math.isnan(self.closes[i]):
                self.opens[i] = last_c
                self.closes[i] = last_c
            else:
                last_c = self.closes[i]
                filled += 1
        return filled


async def fetch_binance_day_spot(
    client: AsyncHTTPClient, symbol: str, day_dt: datetime
) -> Optional[DaySpotData]:
    date_str = day_dt.strftime("%Y-%m-%d")
    day_start_ts = int(day_dt.timestamp())
    zip_url = BINANCE_VISION_ZIP_TMPL.format(symbol=symbol, date=date_str)

    status, raw = await client.get_bytes(zip_url)
    if status == 200 and raw:
        try:
            spot = DaySpotData(day_start_ts, source="vision_1s_zip")
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline=""))
                    for row in reader:
                        if not row or row[0] == "open_time":
                            continue
                        ts_raw = int(row[0])
                        ts_sec = (
                            ts_raw // 1_000_000
                            if ts_raw >= 10**14
                            else (ts_raw // 1_000 if ts_raw >= 10**11 else ts_raw)
                        )
                        idx = ts_sec - day_start_ts
                        if 0 <= idx < 86400:
                            spot.opens[idx] = float(row[1])
                            spot.closes[idx] = float(row[4])
            if spot.forward_fill() > 1000:
                return spot
        except Exception:
            pass

    # Fallback: data-api.binance.vision 1m klines (fast, zero 451 on US runners)
    spot_1m = DaySpotData(day_start_ts, source="rest_1m_fallback")
    for chunk_start in (day_start_ts, day_start_ts + 43200):
        st, rows = await client.get_json(
            BINANCE_DATA_API_KLINES_URL,
            params={
                "symbol": symbol,
                "interval": "1m",
                "startTime": chunk_start * 1000,
                "endTime": (chunk_start + 43199) * 1000,
                "limit": 1000,
            },
            max_retries=4,
        )
        if st == 200 and isinstance(rows, list):
            for row in rows:
                ts_sec = int(row[0]) // 1000
                o, c = float(row[1]), float(row[4])
                base_idx = ts_sec - day_start_ts
                for offset in range(60):
                    idx = base_idx + offset
                    if 0 <= idx < 86400:
                        interp = o + (c - o) * ((offset + 1) / 60.0)
                        spot_1m.opens[idx] = o if offset == 0 else interp
                        spot_1m.closes[idx] = interp
    return spot_1m if spot_1m.forward_fill() > 0 else None


class SpotWindowHelper:
    LOOKBACK_SEC = 3600  # 1 hour prior to UTC midnight (sufficient for 15m/30m RV)

    def __init__(self, prev_day: Optional[DaySpotData], cur_day: DaySpotData):
        self.base_ts = cur_day.day_start_ts - self.LOOKBACK_SEC
        total_len = self.LOOKBACK_SEC + 86400
        self.opens = array("d", [0.0] * total_len)
        self.closes = array("d", [0.0] * total_len)

        if prev_day is not None:
            src_start = 86400 - self.LOOKBACK_SEC
            for i in range(self.LOOKBACK_SEC):
                self.opens[i] = prev_day.opens[src_start + i]
                self.closes[i] = prev_day.closes[src_start + i]
        else:
            p0 = cur_day.opens[0]
            for i in range(self.LOOKBACK_SEC):
                self.opens[i] = p0
                self.closes[i] = p0

        off = self.LOOKBACK_SEC
        for i in range(86400):
            self.opens[off + i] = cur_day.opens[i]
            self.closes[off + i] = cur_day.closes[i]

        self.pref_r = array("d", [0.0] * total_len)
        self.pref_r2 = array("d", [0.0] * total_len)
        acc_r = 0.0
        acc_r2 = 0.0
        for i in range(1, total_len):
            c0, c1 = self.closes[i - 1], self.closes[i]
            r = math.log(c1 / c0) if (c0 > 0.0 and c1 > 0.0) else 0.0
            acc_r += r
            acc_r2 += r * r
            self.pref_r[i] = acc_r
            self.pref_r2[i] = acc_r2

    def realized_vol_1s(self, end_idx: int, window_sec: int) -> float:
        lo = max(0, end_idx - window_sec)
        n = end_idx - lo
        if n < 5:
            return 2.5e-5
        sr = self.pref_r[end_idx] - self.pref_r[lo]
        sr2 = self.pref_r2[end_idx] - self.pref_r2[lo]
        mean = sr / n
        var = max(0.0, (sr2 / n) - (mean * mean))
        return max(1e-5, math.sqrt(var))


# ==============================================================================
# Polymarket Gamma + Data API v2 Fetcher (with $0.01/$0.99 Dedup + Tape Warn)
# ==============================================================================
async def fetch_polymarket_candle(
    client: AsyncHTTPClient, asset: str, start_ts: int
) -> Optional[Dict[str, Any]]:
    slug = f"{asset}-updown-5m-{start_ts}"
    st, events = await client.get_json(GAMMA_EVENTS_URL, params={"slug": slug})
    if st != 200 or not isinstance(events, list) or not events:
        return None

    markets = events[0].get("markets") or []
    if not markets:
        return None
    mkt = markets[0]
    condition_id = mkt.get("conditionId") or mkt.get("condition_id")
    if not condition_id:
        return None

    outcomes = [str(x) for x in safe_json_list(mkt.get("outcomes"))]
    token_ids = [str(x) for x in safe_json_list(mkt.get("clobTokenIds"))]
    prices_raw = safe_json_list(mkt.get("outcomePrices"))
    if len(outcomes) != 2 or len(token_ids) != 2:
        return None

    side_by_idx = []
    for i, out in enumerate(outcomes):
        m = map_outcome_side(out)
        side_by_idx.append(m if m else ("UP" if i == 0 else "DOWN"))
    if set(side_by_idx) != {"UP", "DOWN"}:
        side_by_idx = ["UP", "DOWN"]
    token_to_side = {token_ids[0]: side_by_idx[0], token_ids[1]: side_by_idx[1]}

    winner: Optional[str] = None
    if len(prices_raw) == 2:
        try:
            p0, p1 = float(prices_raw[0]), float(prices_raw[1])
            if p0 >= 0.95 and p1 <= 0.05:
                winner = side_by_idx[0]
            elif p1 >= 0.95 and p0 <= 0.05:
                winner = side_by_idx[1]
        except Exception:
            winner = None
    if winner is None:
        return {"status": "unresolved", "start_ts": start_ts, "asset": asset}

    events_by_side: Dict[str, List[Tuple[float, float]]] = {"UP": [], "DOWN": []}
    tape_warn_sec: Dict[str, set] = {"UP": set(), "DOWN": set()}
    seen_keys = set()
    cursor: Optional[str] = None
    total_trades_raw = 0
    end_ts = start_ts + CANDLE_SEC

    for _page in range(50):
        params: Dict[str, Any] = {"condition_id": condition_id, "limit": 500}
        if cursor:
            params["cursor"] = cursor
        t_st, payload = await client.get_json(DATA_API_V2_TRADES_URL, params=params)
        if t_st != 200 or payload is None:
            break

        if isinstance(payload, list):
            trades = payload
            next_cursor = None
        elif isinstance(payload, dict):
            trades = payload.get("data")
            if trades is None:
                trades = payload.get("trades") or []
            pag = payload.get("pagination") or {}
            next_cursor = pag.get("next_cursor") or payload.get("next_cursor")
        else:
            break

        if not trades:
            break

        total_trades_raw += len(trades)
        for tr in trades:
            if not isinstance(tr, dict):
                continue
            try:
                price = float(tr.get("price"))
            except (TypeError, ValueError):
                continue

            is_low_01 = price <= LOW_PRICE_THRESHOLD
            is_high_99 = price >= HIGH_PRICE_THRESHOLD
            is_warn_low = LOW_PRICE_THRESHOLD < price <= TAPE_WARN_LOW
            is_warn_high = TAPE_WARN_HIGH <= price < HIGH_PRICE_THRESHOLD

            if not (is_low_01 or is_high_99 or is_warn_low or is_warn_high):
                continue

            ts = parse_timestamp_sec(
                tr.get("timestamp")
                or tr.get("match_time")
                or tr.get("created_at")
                or tr.get("createdAt")
            )
            if ts is None or ts < (start_ts - PRE_ORDER_WINDOW_SEC) or ts > (end_ts + POST_CANDLE_GRACE_SEC):
                continue

            tok = str(
                tr.get("asset")
                or tr.get("asset_id")
                or tr.get("token_id")
                or tr.get("tokenId")
                or ""
            )
            rep_side = token_to_side.get(tok)
            if rep_side is None and tr.get("outcome") is not None:
                rep_side = map_outcome_side(str(tr.get("outcome")))
            if rep_side is None and tr.get("outcomeIndex") is not None:
                try:
                    oi = int(tr.get("outcomeIndex"))
                    if oi in (0, 1):
                        rep_side = side_by_idx[oi]
                except Exception:
                    pass
            if rep_side is None:
                continue

            rel_t = max(0.0, ts - start_ts)

            # Live pre-flush warning tape (<= 4.5c on side or >= 95.5c on opposite)
            if is_warn_low or is_warn_high:
                warn_side = rep_side if is_warn_low else ("DOWN" if rep_side == "UP" else "UP")
                sec_int = int(rel_t)
                if 0 <= sec_int < CANDLE_SEC:
                    tape_warn_sec[warn_side].add(sec_int)
                continue

            # Complementary $0.01 / $0.99 fill detection with deduplication
            target_side = rep_side if is_low_01 else ("DOWN" if rep_side == "UP" else "UP")
            try:
                size = float(tr.get("size") or tr.get("amount") or 0.0)
            except (TypeError, ValueError):
                size = 0.0
            tx_hash = str(
                tr.get("transactionHash")
                or tr.get("transaction_hash")
                or tr.get("tx_hash")
                or ""
            )
            dk = (target_side, tx_hash, int(ts), round(size, 4))
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            events_by_side[target_side].append((rel_t, size))

        if not next_cursor or next_cursor == cursor:
            break
        cursor = str(next_cursor)

    events_by_side["UP"].sort(key=lambda x: x[0])
    events_by_side["DOWN"].sort(key=lambda x: x[0])

    return {
        "status": "resolved",
        "start_ts": start_ts,
        "asset": asset,
        "winner": winner,
        "raw_trades": total_trades_raw,
        "events_up": events_by_side["UP"],
        "events_down": events_by_side["DOWN"],
        "tape_warn_up": tape_warn_sec["UP"],
        "tape_warn_down": tape_warn_sec["DOWN"],
    }


# ==============================================================================
# Baseline-Killer Strategy Engine (Fat-Tail Student-t + Basis Buffer + Re-Entry)
# ==============================================================================
def eval_intervals_on_events(
    side_evs: List[Tuple[float, float]],
    intervals: List[Tuple[float, float]],
    queue_stress_shares: float,
) -> Tuple[bool, bool]:
    """
    Checks if passive $0.01 order gets filled (Touch and HeavyQueue) during any
    active [start_t, end_t] quoting interval.
    """
    if not side_evs or not intervals:
        return False, False
    touched = False
    active_vol = 0.0
    for ev_t, ev_sz in side_evs:
        for lo, hi in intervals:
            if lo <= ev_t <= hi:
                touched = True
                active_vol += ev_sz
                break
    return touched, (touched and active_vol >= queue_stress_shares)


def evaluate_strategies_on_candle(
    spot_helper: SpotWindowHelper,
    candle: Dict[str, Any],
    stake_usd: float,
    queue_stress_shares: float,
    twap_regime_ts: int,
) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str, int]]]:
    """
    Evaluates B0..B5 simultaneously on identical candle & 1s spot path.
    Also returns raw B0 autopsy observations: list of (time_bin, adv_bps_bin, won_int).
    """
    start_ts = candle["start_ts"]
    winner = candle["winner"]
    is_twap = start_ts >= twap_regime_ts
    events = {"UP": candle["events_up"], "DOWN": candle["events_down"]}
    tape_warn = {"UP": candle["tape_warn_up"], "DOWN": candle["tape_warn_down"]}

    idx0 = start_ts - spot_helper.base_ts
    prev_idx = max(1, idx0 - 1)
    s0 = spot_helper.opens[idx0]
    sigma_15m = spot_helper.realized_vol_1s(prev_idx, 900)
    closes = spot_helper.closes

    # Single-cancel trigger times for B1..B4
    trig: Dict[str, Dict[str, Optional[int]]] = {
        s: {"UP": None, "DOWN": None}
        for s in (
            "B1_Surgical_DeadLock_Cancel",
            "B2_TWAP_LockIn_Aggressive",
            "B3_TapeDivergence_Sniper",
            "B4_Asymmetric_Blowout_Guard",
        )
    }

    # Dynamic Cancel + Re-Entry state machine for B5 (per latency)
    b5_state: Dict[str, Dict[int, Any]] = {
        "UP": {lat: {"on": True, "open_t": 0.0, "intervals": []} for lat in LATENCIES_SEC},
        "DOWN": {lat: {"on": True, "open_t": 0.0, "intervals": []} for lat in LATENCIES_SEC},
    }

    # Store per-second adverse bps (effective) for exact B0 fill autopsy
    eff_d_bps_by_sec = array("d", [0.0] * CANDLE_SEC)

    twap_sum = 0.0
    twap_k = 0
    basis_buf_12 = 0.0012  # 12 bps Binance/Chainlink basis buffer
    basis_buf_10 = 0.0010  # 10 bps buffer

    for t in range(CANDLE_SEC):
        p_t = closes[idx0 + t]
        d_spot = math.log(p_t / s0) if (p_t > 0.0 and s0 > 0.0) else 0.0

        if is_twap:
            if t < TWAP_START_SEC:
                d_eff = d_spot
                tau_eff = (TWAP_START_SEC - t) + (TWAP_WINDOW_SEC / 3.0)
            else:
                twap_sum += p_t
                twap_k += 1
                r = TWAP_WINDOW_SEC - twap_k
                exp_a60 = (twap_sum + r * p_t) / float(TWAP_WINDOW_SEC)
                d_eff = math.log(exp_a60 / s0) if (exp_a60 > 0.0 and s0 > 0.0) else 0.0
                if r > 0:
                    tau_eff = (r * (r + 1) * (2 * r + 1)) / (6.0 * TWAP_WINDOW_SEC * TWAP_WINDOW_SEC)
                else:
                    tau_eff = 1e-6
        else:
            d_eff = d_spot
            tau_eff = float(CANDLE_SEC - t)

        eff_d_bps_by_sec[t] = d_eff * 10000.0
        sig_rem = max(1e-6, sigma_15m * math.sqrt(tau_eff))

        # Evaluate UP and DOWN symmetrically using exact Student-t (df=3) + basis buffer
        for side, sign in (("UP", 1.0), ("DOWN", -1.0)):
            # Positive adv_log means price/TWAP has moved AGAINST this side
            adv_log = -sign * d_eff
            adv_bps = adv_log * 10000.0

            # Buffered adverse z-score (ignores tiny Binance/Chainlink basis noise)
            adv_excess_12 = max(0.0, adv_log - basis_buf_12)
            adv_excess_10 = max(0.0, adv_log - basis_buf_10)

            p_t3_buf12 = 1.0 - student_t3_cdf(adv_excess_12 / sig_rem) if adv_excess_12 > 0 else 0.5
            p_t3_buf10 = 1.0 - student_t3_cdf(adv_excess_10 / sig_rem) if adv_excess_10 > 0 else 0.5

            # B1: Surgical Dead-Lock Cancel (keeps nearly all wins, kills guaranteed late losses)
            if trig["B1_Surgical_DeadLock_Cancel"][side] is None:
                if t < TWAP_START_SEC:
                    if adv_bps >= 35.0 and p_t3_buf12 < 0.005:
                        trig["B1_Surgical_DeadLock_Cancel"][side] = t
                else:
                    if (adv_bps >= 15.0 and p_t3_buf12 < 0.006) or (t >= 292 and adv_bps >= 6.0):
                        trig["B1_Surgical_DeadLock_Cancel"][side] = t

            # B2: Tighter TWAP Lock-In (higher WR / lower MDD target)
            if trig["B2_TWAP_LockIn_Aggressive"][side] is None:
                if t < TWAP_START_SEC:
                    if adv_bps >= 28.0 and p_t3_buf10 < 0.009:
                        trig["B2_TWAP_LockIn_Aggressive"][side] = t
                else:
                    if (adv_bps >= 10.0 and p_t3_buf10 < 0.012) or (t >= 285 and adv_bps >= 4.0):
                        trig["B2_TWAP_LockIn_Aggressive"][side] = t

            # B3: Polymarket Tape Divergence Sniper (live <=4.5c tape + fat-tail check)
            if trig["B3_TapeDivergence_Sniper"][side] is None:
                tape_hit = t in tape_warn[side]
                if tape_hit and adv_bps >= 12.0 and p_t3_buf10 < 0.008:
                    trig["B3_TapeDivergence_Sniper"][side] = t
                elif t >= TWAP_START_SEC and adv_bps >= 16.0 and p_t3_buf12 < 0.005:
                    trig["B3_TapeDivergence_Sniper"][side] = t
                elif t >= 290 and adv_bps >= 6.0:
                    trig["B3_TapeDivergence_Sniper"][side] = t

            # B4: Asymmetric Blowout Guard (kills dead side after 180s, leaves winner side open)
            if trig["B4_Asymmetric_Blowout_Guard"][side] is None:
                if (t >= 180 and adv_bps >= 22.0 and p_t3_buf12 < 0.008) or (
                    t >= 275 and adv_bps >= 10.0 and p_t3_buf10 < 0.010
                ):
                    trig["B4_Asymmetric_Blowout_Guard"][side] = t

            # B5: Dynamic Cancel & Re-Entry (cancels on runaway move, re-posts if spot snaps back!)
            for lat in LATENCIES_SEC:
                st5 = b5_state[side][lat]
                if st5["on"]:
                    kill_now = (
                        (t < TWAP_START_SEC and adv_bps >= 24.0 and p_t3_buf10 < 0.010)
                        or (t >= TWAP_START_SEC and adv_bps >= 12.0 and p_t3_buf10 < 0.010)
                        or (t >= 288 and adv_bps >= 5.0)
                    )
                    if kill_now:
                        end_t = float(t + lat)
                        if end_t >= st5["open_t"]:
                            st5["intervals"].append((st5["open_t"], end_t))
                        st5["on"] = False
                else:
                    # Re-enter only if price snaps back near strike before t=260s
                    if t <= 260 and adv_bps <= 10.0 and p_t3_buf10 >= 0.08:
                        st5["on"] = True
                        st5["open_t"] = float(t + lat)

    # Close any open B5 intervals at candle end
    for side in ("UP", "DOWN"):
        for lat in LATENCIES_SEC:
            st5 = b5_state[side][lat]
            if st5["on"]:
                st5["intervals"].append((st5["open_t"], 305.0))

    # Build raw B0 autopsy observations (first fill moment per side)
    autopsy_obs: List[Tuple[str, str, int]] = []
    for side, sign in (("UP", 1.0), ("DOWN", -1.0)):
        side_evs = events[side]
        if side_evs:
            first_t = side_evs[0][0]
            sec_idx = max(0, min(CANDLE_SEC - 1, int(first_t)))
            adv_bps_at_fill = -sign * eff_d_bps_by_sec[sec_idx]
            t_bin = bin_label(first_t, AUTOPSY_TIME_BINS)
            b_bin = bin_label(adv_bps_at_fill, AUTOPSY_BPS_BINS)
            won = 1 if (winner == side) else 0
            autopsy_obs.append((t_bin, b_bin, won))

    # Evaluate all 6 core strategies at +2s and +3s under Touch & HeavyQueue
    results: Dict[str, Dict[str, Any]] = {}
    for strat in CORE_STRATEGIES:
        strat_rec: Dict[str, Any] = {"placed": 2, "stake": stake_usd, "lat": {}}
        any_fill = False

        for lat in LATENCIES_SEC:
            t_fills = t_wins = hq_fills = hq_wins = 0
            t_pnl = hq_pnl = 0.0

            for side in ("UP", "DOWN"):
                side_evs = events[side]
                if not side_evs:
                    continue

                if strat == "B0_Raw_Baseline":
                    ivs = [(0.0, 305.0)]
                elif strat == "B5_Dynamic_Cancel_ReEntry":
                    ivs = b5_state[side][lat]["intervals"]
                else:
                    tr_t = trig[strat][side]
                    ivs = [(0.0, 305.0 if tr_t is None else float(tr_t + lat))]

                touched, hq_hit = eval_intervals_on_events(side_evs, ivs, queue_stress_shares)
                if touched:
                    any_fill = True
                    won = 1 if (winner == side) else 0
                    pnl = stake_usd * (99.0 if won else -1.0)
                    t_fills += 1
                    t_wins += won
                    t_pnl += pnl
                    if hq_hit:
                        hq_fills += 1
                        hq_wins += won
                        hq_pnl += pnl

            strat_rec["lat"][str(lat)] = [
                t_fills,
                t_wins,
                round(t_pnl, 5),
                hq_fills,
                hq_wins,
                round(hq_pnl, 5),
            ]

        strat_rec["has_fill"] = any_fill
        results[strat] = strat_rec

    return results, autopsy_obs


# ==============================================================================
# Shard Runner (Mode: shard)
# ==============================================================================
async def run_shard(args: argparse.Namespace) -> None:
    stagger_sec = (args.shard_index % 18) * 1.2
    if stagger_sec > 0:
        await asyncio.sleep(stagger_sec)

    end_dt = datetime.strptime(args.end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start_dt = end_dt - timedelta(days=args.days)
    twap_dt = datetime.strptime(args.twap_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    twap_ts = int(twap_dt.timestamp())

    all_days = [start_dt + timedelta(days=i) for i in range(args.days)]
    shard_days = [
        d for idx, d in enumerate(all_days)
        if (idx * args.total_shards) // args.days == args.shard_index
    ]

    assets = [a.strip().lower() for a in args.assets.split(",") if a.strip()]
    for a in assets:
        if a not in ASSET_TO_BINANCE_SYMBOL:
            raise ValueError(f"Unsupported asset: {a}")

    stake_usd = round(args.shares * 0.01, 6)

    meta = {
        "shard_index": args.shard_index,
        "total_shards": args.total_shards,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "twap_date": args.twap_date,
        "days_total": args.days,
        "assets": assets,
        "shares_per_side": args.shares,
        "base_stake": stake_usd,
        "queue_stress_shares": args.queue_stress,
        "slots_checked": 0,
        "markets_found": 0,
        "markets_resolved": 0,
        "markets_resolved_pre_twap": 0,
        "markets_resolved_post_twap": 0,
        "raw_trades_scanned": 0,
        "spot_sources": defaultdict(int),
        "spot_missing_days": 0,
        "elapsed_sec": 0.0,
    }

    placed_counts: Dict[str, int] = defaultdict(int)
    eligible_candles: Dict[str, int] = defaultdict(int)
    asset_candles: Dict[str, int] = defaultdict(int)
    filled_records: List[Any] = []

    # Post-TWAP B0 Autopsy accumulators: bin -> [fills, wins]
    autopsy_time: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_bps: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_grid: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    t0_wall = time.monotonic()

    async with AsyncHTTPClient(concurrency=args.concurrency) as client:
        for asset in assets:
            symbol = ASSET_TO_BINANCE_SYMBOL[asset]
            prev_day_spot: Optional[DaySpotData] = None
            prev_day_loaded_date: Optional[str] = None

            for day_dt in shard_days:
                day_str = day_dt.strftime("%Y-%m-%d")
                prev_dt = day_dt - timedelta(days=1)
                prev_str = prev_dt.strftime("%Y-%m-%d")

                if prev_day_loaded_date != prev_str:
                    prev_day_spot = await fetch_binance_day_spot(client, symbol, prev_dt)
                    if prev_day_spot:
                        meta["spot_sources"][prev_day_spot.source] += 1

                cur_day_spot = await fetch_binance_day_spot(client, symbol, day_dt)
                if cur_day_spot is None:
                    meta["spot_missing_days"] += 1
                    prev_day_spot = None
                    prev_day_loaded_date = day_str
                    continue

                meta["spot_sources"][cur_day_spot.source] += 1
                spot_helper = SpotWindowHelper(prev_day_spot, cur_day_spot)

                day_start_ts = int(day_dt.timestamp())
                candle_ts_list = [day_start_ts + k * CANDLE_SEC for k in range(288)]
                meta["slots_checked"] += len(candle_ts_list)

                candles = await asyncio.gather(
                    *(fetch_polymarket_candle(client, asset, ts) for ts in candle_ts_list)
                )

                for candle in candles:
                    if candle is None:
                        continue
                    meta["markets_found"] += 1
                    if candle["status"] != "resolved":
                        continue

                    meta["markets_resolved"] += 1
                    is_post = candle["start_ts"] >= twap_ts
                    if is_post:
                        meta["markets_resolved_post_twap"] += 1
                    else:
                        meta["markets_resolved_pre_twap"] += 1

                    meta["raw_trades_scanned"] += candle["raw_trades"]
                    asset_candles[asset] += 1

                    strat_res, obs = evaluate_strategies_on_candle(
                        spot_helper=spot_helper,
                        candle=candle,
                        stake_usd=stake_usd,
                        queue_stress_shares=args.queue_stress,
                        twap_regime_ts=twap_ts,
                    )

                    if is_post:
                        for t_bin, b_bin, won in obs:
                            autopsy_time[t_bin][0] += 1
                            autopsy_time[t_bin][1] += won
                            autopsy_bps[b_bin][0] += 1
                            autopsy_bps[b_bin][1] += won
                            gk = f"{t_bin}|{b_bin}"
                            autopsy_grid[gk][0] += 1
                            autopsy_grid[gk][1] += won

                    compact_fills: Dict[str, Any] = {}
                    for strat, rec in strat_res.items():
                        eligible_candles[strat] += 1
                        placed_counts[strat] += rec["placed"]
                        if rec["has_fill"]:
                            compact_fills[strat] = [rec["stake"], rec["lat"]["2"], rec["lat"]["3"]]

                    if compact_fills:
                        filled_records.append([candle["start_ts"], asset, compact_fills])

                prev_day_spot = cur_day_spot
                prev_day_loaded_date = day_str
                print(
                    f"[Shard {args.shard_index}] {asset.upper()} {day_str} done | "
                    f"resolved={meta['markets_resolved']} | filled={len(filled_records)}",
                    flush=True,
                )

        meta["http_stats"] = dict(client.stats)

    meta["elapsed_sec"] = round(time.monotonic() - t0_wall, 2)
    meta["spot_sources"] = dict(meta["spot_sources"])

    payload = {
        "meta": meta,
        "placed_counts": dict(placed_counts),
        "eligible_candles": dict(eligible_candles),
        "asset_candles": dict(asset_candles),
        "autopsy_time_post": dict(autopsy_time),
        "autopsy_bps_post": dict(autopsy_bps),
        "autopsy_grid_post": dict(autopsy_grid),
        "filled_records": filled_records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[Shard {args.shard_index}] Saved {out_path} in {meta['elapsed_sec']}s", flush=True)


# ==============================================================================
# Statistical Metrics, Autopsy, Regime Split & Monte Carlo (Mode: merge)
# ==============================================================================
def compute_series_metrics(
    events: List[Tuple[int, int, int, float, float]],
    months_span: float,
    base_stake: float,
) -> Dict[str, Any]:
    total_fills = sum(e[1] for e in events)
    total_wins = sum(e[2] for e in events)
    total_pnl = sum(e[3] for e in events)
    total_staked = sum(e[4] for e in events)

    win_rate = (total_wins / total_fills * 100.0) if total_fills > 0 else 0.0
    roi_pct = (total_pnl / total_staked * 100.0) if total_staked > 0 else 0.0
    monthly_pnl = (total_pnl / months_span) if months_span > 1e-6 else 0.0

    per_fill_pnls: List[float] = []
    for _ts, fills, wins, _pnl, stake_sum in events:
        if fills <= 0:
            continue
        unit_stake = stake_sum / fills
        for _ in range(fills - wins):
            per_fill_pnls.append(-unit_stake)
        for _ in range(wins):
            per_fill_pnls.append(unit_stake * 99.0)

    equity = peak = mdd = 0.0
    cur_streak = max_streak = 0
    for x in per_fill_pnls:
        equity += x
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > mdd:
            mdd = dd
        if x < 0:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    n = len(per_fill_pnls)
    if n >= 2:
        mean_x = statistics.fmean(per_fill_pnls)
        std_x = statistics.stdev(per_fill_pnls)
        t_stat = (mean_x / (std_x / math.sqrt(n))) if std_x > 0 else 0.0
        p_val = two_sided_p_from_t(t_stat)
    else:
        t_stat, p_val = 0.0, 1.0

    shares_for_1k = (
        round((base_stake / 0.01) * (1000.0 / monthly_pnl), 1) if monthly_pnl > 0 else None
    )
    p_est = (total_wins / total_fills) if total_fills > 0 else 0.0
    kelly_full = max(0.0, p_est - (1.0 - p_est) / 99.0)

    return {
        "fills": total_fills,
        "wins": total_wins,
        "win_rate_pct": round(win_rate, 3),
        "roi_pct": round(roi_pct, 2),
        "total_pnl": round(total_pnl, 2),
        "monthly_pnl": round(monthly_pnl, 2),
        "mdd_usd": round(mdd, 2),
        "max_loss_streak": max_streak,
        "t_stat": round(t_stat, 3),
        "p_value": round(p_val, 5),
        "shares_for_1k_mo": shares_for_1k,
        "kelly_full_pct": round(kelly_full * 100.0, 3),
        "kelly_quarter_pct": round(kelly_full * 25.0, 3),
        "_per_fill_pnls": per_fill_pnls,
    }


def run_monte_carlo(
    per_fill_pnls: List[float],
    fills_per_month: float,
    bankrolls: List[float],
    targets: List[float],
    n_paths: int = 5000,
    horizon_months: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    n_pool = len(per_fill_pnls)
    steps = max(1, int(round(fills_per_month * horizon_months)))
    if n_pool < 5 or fills_per_month <= 0:
        return {"skipped": True, "reason": "insufficient_fills"}

    out: Dict[str, Any] = {
        "paths": n_paths,
        "horizon_months": horizon_months,
        "fills_per_month": round(fills_per_month, 1),
        "bankrolls": {},
    }

    for b0 in bankrolls:
        ruin_cnt = profit_cnt = 0
        finals: List[float] = []
        target_hits = {t: 0 for t in targets}
        target_months: Dict[float, List[float]] = {t: [] for t in targets}

        for _ in range(n_paths):
            eq = b0
            ruined = False
            hit_flags = {t: (eq >= t) for t in targets}
            for t in targets:
                if hit_flags[t]:
                    target_hits[t] += 1
                    target_months[t].append(0.0)

            for step_i in range(1, steps + 1):
                eq += per_fill_pnls[rng.randrange(n_pool)]
                if eq <= 0.0:
                    eq = 0.0
                    ruined = True
                    break
                for t in targets:
                    if not hit_flags[t] and eq >= t:
                        hit_flags[t] = True
                        target_hits[t] += 1
                        target_months[t].append(step_i / max(fills_per_month, 1e-6))

            if ruined:
                ruin_cnt += 1
            if eq > b0:
                profit_cnt += 1
            finals.append(eq)

        finals.sort()
        out["bankrolls"][str(int(b0))] = {
            "ruin_prob_pct": round(ruin_cnt / n_paths * 100.0, 2),
            "profit_prob_pct": round(profit_cnt / n_paths * 100.0, 2),
            "p5_final": round(finals[int(0.05 * n_paths)], 2),
            "median_final": round(finals[int(0.50 * n_paths)], 2),
            "p95_final": round(finals[int(0.95 * n_paths)], 2),
            "targets": {
                str(int(t)): {
                    "prob_pct": round(target_hits[t] / n_paths * 100.0, 2),
                    "median_months": (
                        round(statistics.median(target_months[t]), 2)
                        if target_months[t]
                        else None
                    ),
                }
                for t in targets
            },
        }
    return out


def merge_and_report(args: argparse.Namespace) -> None:
    in_dir = Path(args.input_dir)
    shard_files = sorted(list(in_dir.rglob("*.json.gz")) + list(in_dir.rglob("*.json")))
    if not shard_files:
        raise FileNotFoundError(f"No shard files found in {in_dir}")

    all_records: List[Any] = []
    autopsy_time: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_bps: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_grid: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    shard_indices_found: List[int] = []

    agg_meta: Dict[str, Any] = {
        "shards_loaded": 0,
        "expected_shards": 0,
        "missing_shards": [],
        "start_date": None,
        "end_date": None,
        "twap_date": args.twap_date,
        "days_total": 0,
        "assets": [],
        "shares_per_side": args.shares,
        "base_stake": round(args.shares * 0.01, 6),
        "queue_stress_shares": 1000.0,
        "slots_checked": 0,
        "markets_found": 0,
        "markets_resolved": 0,
        "markets_resolved_pre_twap": 0,
        "markets_resolved_post_twap": 0,
        "raw_trades_scanned": 0,
        "spot_missing_days": 0,
        "spot_sources": defaultdict(int),
    }

    for sf in shard_files:
        opener = gzip.open if str(sf).endswith(".gz") else open
        with opener(sf, "rt", encoding="utf-8") as f:
            data = json.load(f)

        m = data["meta"]
        agg_meta["shards_loaded"] += 1
        agg_meta["expected_shards"] = max(agg_meta["expected_shards"], m.get("total_shards", 0))
        shard_indices_found.append(m.get("shard_index", -1))
        agg_meta["start_date"] = m["start_date"]
        agg_meta["end_date"] = m["end_date"]
        agg_meta["twap_date"] = m.get("twap_date", args.twap_date)
        agg_meta["days_total"] = m["days_total"]
        agg_meta["assets"] = m["assets"]
        agg_meta["shares_per_side"] = m["shares_per_side"]
        agg_meta["base_stake"] = m["base_stake"]
        agg_meta["queue_stress_shares"] = m["queue_stress_shares"]
        agg_meta["slots_checked"] += m.get("slots_checked", 0)
        agg_meta["markets_found"] += m.get("markets_found", 0)
        agg_meta["markets_resolved"] += m.get("markets_resolved", 0)
        agg_meta["markets_resolved_pre_twap"] += m.get("markets_resolved_pre_twap", 0)
        agg_meta["markets_resolved_post_twap"] += m.get("markets_resolved_post_twap", 0)
        agg_meta["raw_trades_scanned"] += m.get("raw_trades_scanned", 0)
        agg_meta["spot_missing_days"] += m.get("spot_missing_days", 0)
        for k, v in (m.get("spot_sources") or {}).items():
            agg_meta["spot_sources"][k] += v

        for k, pair in (data.get("autopsy_time_post") or {}).items():
            autopsy_time[k][0] += pair[0]
            autopsy_time[k][1] += pair[1]
        for k, pair in (data.get("autopsy_bps_post") or {}).items():
            autopsy_bps[k][0] += pair[0]
            autopsy_bps[k][1] += pair[1]
        for k, pair in (data.get("autopsy_grid_post") or {}).items():
            autopsy_grid[k][0] += pair[0]
            autopsy_grid[k][1] += pair[1]

        all_records.extend(data.get("filled_records") or [])

    agg_meta["missing_shards"] = sorted(
        set(range(agg_meta["expected_shards"])) - set(shard_indices_found)
    )
    agg_meta["spot_sources"] = dict(agg_meta["spot_sources"])
    all_records.sort(key=lambda r: (r[0], r[1]))

    start_dt = datetime.strptime(agg_meta["start_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(agg_meta["end_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    twap_dt = datetime.strptime(agg_meta["twap_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    twap_ts = int(twap_dt.timestamp())

    pre_days = max(0, (min(end_dt, twap_dt) - start_dt).days)
    post_days = max(0, (end_dt - max(start_dt, twap_dt)).days)
    agg_meta["pre_twap_days"] = pre_days
    agg_meta["post_twap_days"] = post_days

    months_total = agg_meta["days_total"] / 30.0
    months_half = months_total / 2.0
    pre_months = pre_days / 30.0
    post_months = post_days / 30.0
    split_ts = int((start_dt + timedelta(days=agg_meta["days_total"] // 2)).timestamp())

    post_start_dt = max(start_dt, twap_dt)
    post_split_ts = int((post_start_dt + timedelta(days=post_days // 2)).timestamp())
    post_half_months = (post_days / 2.0) / 30.0 if post_days > 0 else 0.0
    base_stake = agg_meta["base_stake"]

    streams: Dict[str, Dict[str, Dict[str, List[Tuple[int, int, int, float, float]]]]] = {
        s: {"2": {"touch": [], "hq": []}, "3": {"touch": [], "hq": []}}
        for s in CORE_STRATEGIES
    }
    per_asset_streams: Dict[str, Dict[str, List[Tuple[int, int, int, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for ts, asset, strat_map in all_records:
        for strat, payload in strat_map.items():
            if strat not in streams:
                continue
            stake, lat2, lat3 = payload[0], payload[1], payload[2]
            for lat_str, arr in (("2", lat2), ("3", lat3)):
                t_f, t_w, t_p, hq_f, hq_w, hq_p = arr
                if t_f > 0:
                    ev = (ts, t_f, t_w, t_p, stake * t_f)
                    streams[strat][lat_str]["touch"].append(ev)
                    if lat_str == "2":
                        per_asset_streams[asset][strat].append(ev)
                if hq_f > 0:
                    streams[strat][lat_str]["hq"].append((ts, hq_f, hq_w, hq_p, stake * hq_f))

    # Build B6_B1_WalkForward_Pruned (drop only strictly losing Train hours on B1)
    tr_hr_pnl = defaultdict(float)
    for ts, _f, _w, pnl, _stk in streams["B1_Surgical_DeadLock_Cancel"]["2"]["touch"]:
        if ts < split_ts:
            tr_hr_pnl[datetime.fromtimestamp(ts, tz=timezone.utc).hour] += pnl
    wf_hours = sorted(h for h in range(24) if tr_hr_pnl[h] >= 0.0)
    if len(wf_hours) < 8:
        wf_hours = sorted(sorted(range(24), key=lambda h: tr_hr_pnl[h], reverse=True)[:18])
    wf_set = set(wf_hours)

    all_strategies = CORE_STRATEGIES + ["B6_B1_WalkForward_Pruned"]
    streams["B6_B1_WalkForward_Pruned"] = {"2": {"touch": [], "hq": []}, "3": {"touch": [], "hq": []}}
    for lat_str in ("2", "3"):
        for qm in ("touch", "hq"):
            streams["B6_B1_WalkForward_Pruned"][lat_str][qm] = [
                ev
                for ev in streams["B1_Surgical_DeadLock_Cancel"][lat_str][qm]
                if datetime.fromtimestamp(ev[0], tz=timezone.utc).hour in wf_set
            ]

    # Compute Strategy Metrics + Small-Bankroll Monte Carlo ($25..$1,000 for 5-share sizing)
    strategy_summary: Dict[str, Any] = {}
    monthly_breakdown: Dict[str, Dict[str, Any]] = {}
    monte_carlo_post: Dict[str, Any] = {}
    bankrolls = [25.0, 50.0, 100.0, 250.0, 500.0, 1000.0]
    targets = [250.0, 1000.0, 5000.0]

    for idx_s, strat in enumerate(all_strategies):
        ev2 = streams[strat]["2"]["touch"]
        ev2_hq = streams[strat]["2"]["hq"]
        ev3 = streams[strat]["3"]["touch"]

        m_full = compute_series_metrics(ev2, months_total, base_stake)
        m_hq = compute_series_metrics(ev2_hq, months_total, base_stake)
        m_l3 = compute_series_metrics(ev3, months_total, base_stake)
        m_tr = compute_series_metrics([e for e in ev2 if e[0] < split_ts], months_half, base_stake)
        m_oos = compute_series_metrics([e for e in ev2 if e[0] >= split_ts], months_half, base_stake)

        ev_pre = [e for e in ev2 if e[0] < twap_ts]
        ev_post = [e for e in ev2 if e[0] >= twap_ts]
        m_pre = compute_series_metrics(ev_pre, pre_months, base_stake)
        m_post = compute_series_metrics(ev_post, post_months, base_stake)
        m_post_hq = compute_series_metrics([e for e in ev2_hq if e[0] >= twap_ts], post_months, base_stake)
        m_post_l3 = compute_series_metrics([e for e in ev3 if e[0] >= twap_ts], post_months, base_stake)
        m_post_tr = compute_series_metrics([e for e in ev_post if e[0] < post_split_ts], post_half_months, base_stake)
        m_post_oos = compute_series_metrics([e for e in ev_post if e[0] >= post_split_ts], post_half_months, base_stake)

        monte_carlo_post[strat] = run_monte_carlo(
            per_fill_pnls=m_post["_per_fill_pnls"],
            fills_per_month=(m_post["fills"] / post_months) if post_months > 1e-6 else 0.0,
            bankrolls=bankrolls,
            targets=targets,
            n_paths=5000,
            horizon_months=6,
            seed=200 + idx_s,
        )

        by_ym = defaultdict(list)
        for ev in ev2:
            by_ym[datetime.fromtimestamp(ev[0], tz=timezone.utc).strftime("%Y-%m")].append(ev)
        monthly_breakdown[strat] = {}
        for ym in sorted(by_ym.keys()):
            mm = compute_series_metrics(by_ym[ym], 1.0, base_stake)
            mm.pop("_per_fill_pnls", None)
            monthly_breakdown[strat][ym] = mm

        for d in (m_full, m_hq, m_l3, m_tr, m_oos, m_pre, m_post, m_post_hq, m_post_l3, m_post_tr, m_post_oos):
            d.pop("_per_fill_pnls", None)

        strategy_summary[strat] = {
            "full_touch_2s": m_full,
            "full_hq_2s": m_hq,
            "full_touch_3s": m_l3,
            "train_90d": m_tr,
            "oos_90d": m_oos,
            "pre_twap": m_pre,
            "post_twap": m_post,
            "post_twap_hq": m_post_hq,
            "post_twap_3s": m_post_l3,
            "post_twap_train": m_post_tr,
            "post_twap_oos": m_post_oos,
        }

    # Per-Asset Post-TWAP breakdown
    per_asset_summary: Dict[str, Any] = {}
    for asset in agg_meta["assets"]:
        per_asset_summary[asset] = {}
        for strat in CORE_STRATEGIES:
            evs_post = [e for e in per_asset_streams[asset][strat] if e[0] >= twap_ts]
            mp = compute_series_metrics(evs_post, post_months, base_stake)
            mp.pop("_per_fill_pnls", None)
            per_asset_summary[asset][strat] = mp

    report_json = {
        "meta": agg_meta,
        "wf_hours": wf_hours,
        "strategies": strategy_summary,
        "per_asset_post_twap": per_asset_summary,
        "autopsy_post_twap": {
            "by_time": dict(autopsy_time),
            "by_adverse_bps": dict(autopsy_bps),
            "grid": dict(autopsy_grid),
        },
        "monthly_breakdown": monthly_breakdown,
        "monte_carlo_post_twap": monte_carlo_post,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)

    txt = render_text_report(report_json)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write(txt)

    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with open(summary_env, "a", encoding="utf-8") as sf:
            sf.write(render_step_summary(report_json))

    print(f"Done: {args.out_txt} & {args.out_json}", flush=True)


def render_text_report(data: Dict[str, Any]) -> str:
    m = data["meta"]
    strats = data["strategies"]
    stake = m["base_stake"]
    lines = [
        "=" * 124,
        "POLYMARKET 5m ($0.01 MAKER) — PHASE 1.5 BASELINE-KILLER REPORT (5-SHARE NATIVE & MULTI-ASSET)",
        "=" * 124,
        f"Window: {m['start_date']} to {m['end_date']} (Pre-TWAP={m['pre_twap_days']}d | Post-TWAP={m['post_twap_days']}d >= {m['twap_date']})",
        f"Assets: {', '.join(a.upper() for a in m['assets'])} | Sizing: {m['shares_per_side']} sh/side (${stake:.2f}/side) | HeavyQueue: {m['queue_stress_shares']:.0f} sh",
        f"Shards: {m['shards_loaded']}/{m['expected_shards']} (Missing: {m['missing_shards'] or 'None'}) | Resolved: {m['markets_resolved']:,} (Post-TWAP: {m['markets_resolved_post_twap']:,})",
        f"Walk-Forward (B6) Allowed UTC Hours: {data['wf_hours']}",
        "",
        "-" * 124,
        f"1. CURRENT LIVE REGIME (POST-TWAP >= {m['twap_date']}) — PORTFOLIO TOTAL ({', '.join(a.upper() for a in m['assets'])}) AT {m['shares_per_side']} SHARES (${stake:.2f}/side)",
        "-" * 124,
    ]
    h1 = (
        f"{'Strategy':<28} {'Fills':>7} {'Wins':>5} {'WR%':>6} {'ROI%':>7} "
        f"{'MoPnL($)':>9} {'MDD($)':>7} {'MaxLS':>5} {'t-stat':>6} | "
        f"{'OOS_WR%':>7} {'OOS_Mo$':>8} | {'HQ_WR%':>6} {'+3sMo$':>8} | {'Sh@1k$':>6}"
    )
    lines.append(h1)
    lines.append("-" * len(h1))
    b0_post_mo = strats["B0_Raw_Baseline"]["post_twap"]["monthly_pnl"]
    for name, b in strats.items():
        p, oos, hq, l3 = b["post_twap"], b["post_twap_oos"], b["post_twap_hq"], b["post_twap_3s"]
        sh1k = f"{p['shares_for_1k_mo']:.0f}" if p["shares_for_1k_mo"] is not None else "N/A"
        beat = "*" if (name != "B0_Raw_Baseline" and p["monthly_pnl"] > b0_post_mo) else " "
        lines.append(
            f"{beat}{name:<27} {p['fills']:>7} {p['wins']:>5} {p['win_rate_pct']:>6.2f} {p['roi_pct']:>7.1f} "
            f"{p['monthly_pnl']:>9.2f} {p['mdd_usd']:>7.2f} {p['max_loss_streak']:>5} {p['t_stat']:>6.2f} | "
            f"{oos['win_rate_pct']:>7.2f} {oos['monthly_pnl']:>8.2f} | "
            f"{hq['win_rate_pct']:>6.2f} {l3['monthly_pnl']:>8.2f} | {sh1k:>6}"
        )
    lines.append("  (* indicates strategy beats B0_Raw_Baseline on Net Monthly PnL in Post-TWAP regime)")
    lines.append("")

    # 2. Full 6-Month Summary + Pre vs Post TWAP
    lines.append("-" * 124)
    lines.append("2. FULL 6-MONTH SUMMARY & PRE-TWAP vs POST-TWAP COMPARISON (Touch @ +2s)")
    lines.append("-" * 124)
    h2 = (
        f"{'Strategy':<28} | {'FullWR%':>7} {'FullMo$':>8} {'Full_t':>6} | "
        f"{'PreWR%':>6} {'PreMo$':>8} | {'PstWR%':>6} {'PstMo$':>8} | {'PstTr$':>8} {'PstOOS$':>8}"
    )
    lines.append(h2)
    lines.append("-" * len(h2))
    for name, b in strats.items():
        f6, pr, po = b["full_touch_2s"], b["pre_twap"], b["post_twap"]
        ptr, poos = b["post_twap_train"], b["post_twap_oos"]
        lines.append(
            f"{name:<28} | {f6['win_rate_pct']:>7.2f} {f6['monthly_pnl']:>8.2f} {f6['t_stat']:>6.2f} | "
            f"{pr['win_rate_pct']:>6.2f} {pr['monthly_pnl']:>8.2f} | "
            f"{po['win_rate_pct']:>6.2f} {po['monthly_pnl']:>8.2f} | "
            f"{ptr['monthly_pnl']:>8.2f} {poos['monthly_pnl']:>8.2f}"
        )
    lines.append("")

    # 3. Per-Asset Post-TWAP Breakdown
    lines.append("-" * 124)
    lines.append(f"3. PER-ASSET BREAKDOWN (POST-TWAP >= {m['twap_date']}, {m['shares_per_side']} sh = ${stake:.2f}/side)")
    lines.append("-" * 124)
    for asset, smap in data["per_asset_post_twap"].items():
        lines.append(f"  [{asset.upper()}]")
        for strat, sm in smap.items():
            lines.append(
                f"    {strat:<28} Fills={sm['fills']:>6} | Wins={sm['wins']:>4} | "
                f"WR={sm['win_rate_pct']:>6.2f}% | MoPnL=${sm['monthly_pnl']:>7.2f} | "
                f"MDD=${sm['mdd_usd']:>6.2f} | t={sm['t_stat']:>5.2f}"
            )
    lines.append("")

    # 4. B0_Raw_Baseline Post-TWAP Win/Loss Autopsy
    aut = data["autopsy_post_twap"]
    lines.append("-" * 124)
    lines.append("4. B0_RAW_BASELINE POST-TWAP WIN/LOSS AUTOPSY (EXACT FILL SECOND & ADVERSE SPOT/TWAP DISTANCE)")
    lines.append("-" * 124)
    lines.append("  [4A. By Fill Time Inside 5m Candle]")
    lines.append(f"    {'TimeBin':<12} {'Fills':>8} {'Wins':>6} {'WR%':>7} {'NetPnL($)':>10}")
    for bname, _, _ in AUTOPSY_TIME_BINS:
        f_cnt, w_cnt = aut["by_time"].get(bname, [0, 0])
        wr = (w_cnt / f_cnt * 100.0) if f_cnt else 0.0
        pnl = (w_cnt * 99.0 - (f_cnt - w_cnt)) * stake
        lines.append(f"    {bname:<12} {f_cnt:>8} {w_cnt:>6} {wr:>7.2f} {pnl:>10.2f}")

    lines.append("")
    lines.append("  [4B. By Adverse Spot/TWAP Distance at Exact Fill Second]")
    lines.append(f"    {'AdvDistBin':<12} {'Fills':>8} {'Wins':>6} {'WR%':>7} {'NetPnL($)':>10}")
    for bname, _, _ in AUTOPSY_BPS_BINS:
        f_cnt, w_cnt = aut["by_adverse_bps"].get(bname, [0, 0])
        wr = (w_cnt / f_cnt * 100.0) if f_cnt else 0.0
        pnl = (w_cnt * 99.0 - (f_cnt - w_cnt)) * stake
        lines.append(f"    {bname:<12} {f_cnt:>8} {w_cnt:>6} {wr:>7.2f} {pnl:>10.2f}")

    lines.append("")
    lines.append("  [4C. Time x Adverse Distance Grid (Format: WR%/NetPnL$)]")
    gh = f"    {'TimeBin':<10} " + " ".join(f"{bn:>14}" for bn, _, _ in AUTOPSY_BPS_BINS)
    lines.append(gh)
    for tname, _, _ in AUTOPSY_TIME_BINS:
        cells = []
        for bname, _, _ in AUTOPSY_BPS_BINS:
            fc, wc = aut["grid"].get(f"{tname}|{bname}", [0, 0])
            wr = (wc / fc * 100.0) if fc else 0.0
            pnl = (wc * 99.0 - (fc - wc)) * stake
            cells.append(f"{wr:>4.1f}%/{pnl:>7.1f}")
        lines.append(f"    {tname:<10} " + " ".join(f"{c:>14}" for c in cells))
    lines.append("")

    # 5. Small-Bankroll Monte Carlo (Post-TWAP, 5-Share Native)
    lines.append("-" * 124)
    lines.append(f"5. MONTE CARLO — POST-TWAP LIVE REGIME (5,000 Paths, 6m Horizon, {m['shares_per_side']} sh = ${stake:.2f}/side)")
    lines.append("-" * 124)
    for strat, mc in data["monte_carlo_post_twap"].items():
        if mc.get("skipped"):
            continue
        p = strats[strat]["post_twap"]
        lines.append(
            f"  [{strat}] Fills/Mo={mc['fills_per_month']} | FullKelly={p['kelly_full_pct']}% | QuarterKelly={p['kelly_quarter_pct']}%"
        )
        lines.append(
            f"    {'Start$':>7} {'Ruin%':>7} {'Prof%':>7} {'P5($)':>8} {'Med($)':>8} {'P95($)':>8} | "
            f"{'Hit$250(m)':>13} {'Hit$1k(m)':>13} {'Hit$5k(m)':>13}"
        )
        for b_str, st in mc["bankrolls"].items():
            def ft(key: str) -> str:
                td = st["targets"][key]
                ms = f"{td['median_months']:.1f}m" if td["median_months"] is not None else "-"
                return f"{td['prob_pct']:>5.1f}%({ms})"

            lines.append(
                f"    ${int(b_str):>6} {st['ruin_prob_pct']:>6.2f}% {st['profit_prob_pct']:>6.2f}% "
                f"{st['p5_final']:>8.1f} {st['median_final']:>8.1f} {st['p95_final']:>8.1f} | "
                f"{ft('250'):>13} {ft('1000'):>13} {ft('5000'):>13}"
            )
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"


def render_step_summary(data: Dict[str, Any]) -> str:
    m = data["meta"]
    out = [
        f"## Polymarket 5m ($0.01 Maker) — Phase 1.5 Baseline-Killer Summary ({m['shares_per_side']} shares = ${m['base_stake']:.2f}/side)",
        f"- **Assets:** `{','.join(m['assets'])}` | **Window:** `{m['start_date']}` to `{m['end_date']}` | **Post-TWAP Resolved:** `{m['markets_resolved_post_twap']:,}`",
        "",
        "| Strategy | Post Fills | Post WR% | **Post Mo PnL ($)** | Post MDD ($) | Post t-stat | Post-OOS Mo ($) | +3s Mo ($) | Shares for $1k/mo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, b in data["strategies"].items():
        p, oos, l3 = b["post_twap"], b["post_twap_oos"], b["post_twap_3s"]
        sh1k = f"{p['shares_for_1k_mo']:.0f}" if p["shares_for_1k_mo"] is not None else "N/A"
        out.append(
            f"| `{name}` | {p['fills']:,} | {p['win_rate_pct']:.2f}% | **${p['monthly_pnl']:.2f}** | "
            f"${p['mdd_usd']:.2f} | {p['t_stat']:.2f} | ${oos['monthly_pnl']:.2f} | ${l3['monthly_pnl']:.2f} | {sh1k} |"
        )
    out.append("\nDownload full `.txt` (includes **Win/Loss Autopsy Grid**) and `.json` from **Artifacts**.")
    return "\n".join(out) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Polymarket 5m Phase 1.5 Baseline-Killer Backtest")
    p.add_argument("--mode", required=True, choices=["shard", "merge"])
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--total-shards", type=int, default=18)
    p.add_argument("--days", type=int, default=180)
    p.add_argument(
        "--end-date",
        type=str,
        default=(datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d"),
    )
    p.add_argument("--twap-date", type=str, default=DEFAULT_TWAP_REGIME_DATE)
    p.add_argument("--assets", type=str, default="btc,eth,sol,xrp")
    p.add_argument("--shares", type=float, default=5.0, help="Shares per side at $0.01 (5 shares = $0.05)")
    p.add_argument("--queue-stress", type=float, default=1000.0)
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--out", type=str, default="shard_0.json.gz")
    p.add_argument("--input-dir", type=str, default="./shards")
    p.add_argument("--out-txt", type=str, default="polymarket_v2_report.txt")
    p.add_argument("--out-json", type=str, default="polymarket_v2_report.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "shard":
        asyncio.run(run_shard(args))
    else:
        merge_and_report(args)


if __name__ == "__main__":
    main()
