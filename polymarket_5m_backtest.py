#!/usr/bin/env python3
"""
Polymarket 5-Minute Crypto Binary Contracts ($0.01 Passive Maker)
Unified 6-Month Parallel Backtest & Quantitative Research Pipeline (Phase 1)
Includes Regime-Aware Chainlink 60-Second TWAP (Asian Option) Settlement Modeling
and Pre-TWAP (< 2026-08-14) vs Post-TWAP (>= 2026-08-14) Structural Analysis.

Modes:
  --mode shard : Downloads real Polymarket Gamma + Data API v2 trades and
                 Binance Vision 1s spot klines for an assigned shard of days,
                 evaluates Raw Baseline + 7 live-data strategies simultaneously
                 at +2s and +3s cancel latencies (Touch & HeavyQueue), using
                 exact European pricing pre-TWAP and exact 60s Asian TWAP
                 pricing post-TWAP.
  --mode merge : Merges all shard outputs, computes Full, Pre-TWAP vs Post-TWAP,
                 Full Train/OOS & Post-TWAP-only Train/OOS splits, Walk-Forward
                 time-filtered strategy (S8), UTC & IRST (UTC+3:30) hourly/daily
                 maps (Full & Post-TWAP), month-by-month stability, MDD, losing
                 streaks, t-stats, and dual 5,000-path Monte Carlo simulations
                 (Full & Post-TWAP) into unified .txt and .json reports.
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
# Constants & API Endpoints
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
IRST_OFFSET_SEC = 3 * 3600 + 30 * 60  # UTC+3:30 (fixed, no DST in Iran)
LATENCIES_SEC = (2, 3)

CORE_STRATEGIES = [
    "S0_Raw_Baseline",
    "S1_TimeDecay_Cutoff_180s",
    "S2_LiveBS_FairValue_Shield",
    "S3_VolRegime_JumpSnipe",
    "S4_MeanReversion_Exhaustion",
    "S5_AntiDrift_KER_KillSwitch",
    "S6_Hybrid_Quant_Ensemble",
    "S7_TWAP_Mispricing_Shield",
]

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SQRT_2 = math.sqrt(2.0)


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / SQRT_2)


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


# ==============================================================================
# Resilient Async HTTP Client (HTTP/1.1, Exponential Backoff + Jitter)
# ==============================================================================
class AsyncHTTPClient:
    def __init__(self, concurrency: int = 8, timeout_sec: int = 25):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self.connector = aiohttp.TCPConnector(
            limit=max(16, concurrency * 3),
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
                "User-Agent": "PolymarketQuantResearch/1.1",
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

    async def get_bytes(
        self,
        url: str,
        max_retries: int = 4,
    ) -> Tuple[int, Optional[bytes]]:
        assert self.session is not None
        for attempt in range(max_retries):
            try:
                async with self.semaphore:
                    async with self.session.get(url) as resp:
                        status = resp.status
                        if status == 200:
                            raw = await resp.read()
                            return status, raw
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
# Binance Vision 1s Spot Data Loader (Daily Zip + data-api.binance.vision Fallback)
# ==============================================================================
class DaySpotData:
    """Compact O(1) indexed 1-second spot prices for a single UTC day."""

    __slots__ = ("day_start_ts", "opens", "highs", "lows", "closes", "source")

    def __init__(self, day_start_ts: int, source: str):
        self.day_start_ts = day_start_ts
        self.opens = array("d", [math.nan] * 86400)
        self.highs = array("d", [math.nan] * 86400)
        self.lows = array("d", [math.nan] * 86400)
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
                self.highs[i] = last_c
                self.lows[i] = last_c
                self.closes[i] = last_c
            else:
                last_c = self.closes[i]
                filled += 1
        return filled


async def fetch_binance_day_spot(
    client: AsyncHTTPClient,
    symbol: str,
    day_dt: datetime,
) -> Optional[DaySpotData]:
    date_str = day_dt.strftime("%Y-%m-%d")
    day_start_ts = int(day_dt.timestamp())
    zip_url = BINANCE_VISION_ZIP_TMPL.format(symbol=symbol, date=date_str)

    status, raw = await client.get_bytes(zip_url)
    if status == 200 and raw:
        try:
            spot = DaySpotData(day_start_ts, source="vision_1s_zip")
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    text = io.TextIOWrapper(f, encoding="utf-8", newline="")
                    reader = csv.reader(text)
                    for row in reader:
                        if not row or row[0] == "open_time":
                            continue
                        ts_raw = int(row[0])
                        if ts_raw >= 10**14:
                            ts_sec = ts_raw // 1_000_000
                        elif ts_raw >= 10**11:
                            ts_sec = ts_raw // 1_000
                        else:
                            ts_sec = ts_raw
                        idx = ts_sec - day_start_ts
                        if 0 <= idx < 86400:
                            spot.opens[idx] = float(row[1])
                            spot.highs[idx] = float(row[2])
                            spot.lows[idx] = float(row[3])
                            spot.closes[idx] = float(row[4])
            if spot.forward_fill() > 1000:
                return spot
        except Exception:
            pass

    # Fallback 1: data-api.binance.vision 1s klines
    spot = DaySpotData(day_start_ts, source="rest_1s_fallback")
    ok_chunks = 0
    for chunk_start in range(day_start_ts, day_start_ts + 86400, 1000):
        chunk_end = min(day_start_ts + 86399, chunk_start + 999)
        st, rows = await client.get_json(
            BINANCE_DATA_API_KLINES_URL,
            params={
                "symbol": symbol,
                "interval": "1s",
                "startTime": chunk_start * 1000,
                "endTime": chunk_end * 1000,
                "limit": 1000,
            },
            max_retries=4,
        )
        if st == 200 and isinstance(rows, list) and rows:
            ok_chunks += 1
            for row in rows:
                ts_sec = int(row[0]) // 1000
                idx = ts_sec - day_start_ts
                if 0 <= idx < 86400:
                    spot.opens[idx] = float(row[1])
                    spot.highs[idx] = float(row[2])
                    spot.lows[idx] = float(row[3])
                    spot.closes[idx] = float(row[4])
        elif ok_chunks == 0 and chunk_start == day_start_ts:
            break

    if spot.forward_fill() > 1000:
        return spot

    # Fallback 2: data-api.binance.vision 1m klines
    spot_1m = DaySpotData(day_start_ts, source="rest_1m_fallback")
    for chunk_start in (day_start_ts, day_start_ts + 43200):
        chunk_end = chunk_start + 43199
        st, rows = await client.get_json(
            BINANCE_DATA_API_KLINES_URL,
            params={
                "symbol": symbol,
                "interval": "1m",
                "startTime": chunk_start * 1000,
                "endTime": chunk_end * 1000,
                "limit": 1000,
            },
            max_retries=4,
        )
        if st == 200 and isinstance(rows, list):
            for row in rows:
                ts_sec = int(row[0]) // 1000
                o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                base_idx = ts_sec - day_start_ts
                for offset in range(60):
                    idx = base_idx + offset
                    if 0 <= idx < 86400:
                        frac = (offset + 1) / 60.0
                        interp = o + (c - o) * frac
                        spot_1m.opens[idx] = o if offset == 0 else interp
                        spot_1m.highs[idx] = h
                        spot_1m.lows[idx] = l
                        spot_1m.closes[idx] = interp
    if spot_1m.forward_fill() > 0:
        return spot_1m
    return None


class SpotWindowHelper:
    """
    Combines previous day's tail (4 hours) + current day (24 hours) into an O(1)
    prefix-sum structure so pre-candle features are strictly causal (zero look-ahead).
    """

    LOOKBACK_SEC = 14400

    def __init__(self, prev_day: Optional[DaySpotData], cur_day: DaySpotData):
        self.day_start_ts = cur_day.day_start_ts
        self.base_ts = cur_day.day_start_ts - self.LOOKBACK_SEC
        total_len = self.LOOKBACK_SEC + 86400

        self.opens = array("d", [0.0] * total_len)
        self.highs = array("d", [0.0] * total_len)
        self.lows = array("d", [0.0] * total_len)
        self.closes = array("d", [0.0] * total_len)

        if prev_day is not None:
            src_start = 86400 - self.LOOKBACK_SEC
            for i in range(self.LOOKBACK_SEC):
                self.opens[i] = prev_day.opens[src_start + i]
                self.highs[i] = prev_day.highs[src_start + i]
                self.lows[i] = prev_day.lows[src_start + i]
                self.closes[i] = prev_day.closes[src_start + i]
        else:
            p0 = cur_day.opens[0]
            for i in range(self.LOOKBACK_SEC):
                self.opens[i] = p0
                self.highs[i] = p0
                self.lows[i] = p0
                self.closes[i] = p0

        off = self.LOOKBACK_SEC
        for i in range(86400):
            self.opens[off + i] = cur_day.opens[i]
            self.highs[off + i] = cur_day.highs[i]
            self.lows[off + i] = cur_day.lows[i]
            self.closes[off + i] = cur_day.closes[i]

        self.pref_r = array("d", [0.0] * total_len)
        self.pref_r2 = array("d", [0.0] * total_len)
        acc_r = 0.0
        acc_r2 = 0.0
        for i in range(1, total_len):
            c0 = self.closes[i - 1]
            c1 = self.closes[i]
            r = math.log(c1 / c0) if (c0 > 0.0 and c1 > 0.0) else 0.0
            acc_r += r
            acc_r2 += r * r
            self.pref_r[i] = acc_r
            self.pref_r2[i] = acc_r2

    def realized_vol_1s(self, end_idx: int, window_sec: int) -> float:
        lo = max(0, end_idx - window_sec)
        n = end_idx - lo
        if n < 5:
            return 2e-5
        sr = self.pref_r[end_idx] - self.pref_r[lo]
        sr2 = self.pref_r2[end_idx] - self.pref_r2[lo]
        mean = sr / n
        var = max(0.0, (sr2 / n) - (mean * mean))
        return max(1e-5, math.sqrt(var))

    def extract_pre_candle_features(self, candle_start_ts: int) -> Dict[str, float]:
        idx0 = candle_start_ts - self.base_ts
        prev_idx = max(1, idx0 - 1)  # strictly before candle start

        s0 = self.opens[idx0]
        s_prev = self.closes[prev_idx]
        s_5m_ago = self.closes[max(0, prev_idx - 300)]

        sigma_15m = self.realized_vol_1s(prev_idx, 900)
        sigma_30m = self.realized_vol_1s(prev_idx, 1800)
        sigma_4h = self.realized_vol_1s(prev_idx, 14400)

        vol_ratio = sigma_15m / max(sigma_4h, 1e-6)
        rv_30m_bps = sigma_30m * math.sqrt(CANDLE_SEC) * 10000.0

        ret_5m = math.log(s_prev / s_5m_ago) if (s_prev > 0 and s_5m_ago > 0) else 0.0
        z_pre_5m = ret_5m / max(sigma_15m * math.sqrt(CANDLE_SEC), 1e-6)

        hi = max(self.highs[max(0, prev_idx - 300) : prev_idx + 1])
        lo = min(self.lows[max(0, prev_idx - 300) : prev_idx + 1])
        prev_range_bps = ((hi - lo) / s_prev * 10000.0) if s_prev > 0 else 0.0

        return {
            "idx0": idx0,
            "s0": s0,
            "sigma_15m": sigma_15m,
            "sigma_30m": sigma_30m,
            "sigma_4h": sigma_4h,
            "vol_ratio": vol_ratio,
            "rv_30m_bps": rv_30m_bps,
            "z_pre_5m": z_pre_5m,
            "prev_range_bps": prev_range_bps,
        }


# ==============================================================================
# Polymarket Gamma + Data API v2 Fetcher (with Complementary $0.01/$0.99 Dedup)
# ==============================================================================
async def fetch_polymarket_candle(
    client: AsyncHTTPClient,
    asset: str,
    start_ts: int,
) -> Optional[Dict[str, Any]]:
    slug = f"{asset}-updown-5m-{start_ts}"
    st, events = await client.get_json(GAMMA_EVENTS_URL, params={"slug": slug})
    if st != 200 or not isinstance(events, list) or not events:
        return None

    event = events[0]
    markets = event.get("markets") or []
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

    side_by_idx: List[str] = []
    for i, out in enumerate(outcomes):
        mapped = map_outcome_side(out)
        if mapped is None:
            mapped = "UP" if i == 0 else "DOWN"
        side_by_idx.append(mapped)

    if set(side_by_idx) != {"UP", "DOWN"}:
        side_by_idx = ["UP", "DOWN"]

    token_to_side = {
        token_ids[0]: side_by_idx[0],
        token_ids[1]: side_by_idx[1],
    }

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
            pagination = payload.get("pagination") or {}
            next_cursor = pagination.get("next_cursor") or payload.get("next_cursor")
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

            is_low = price <= LOW_PRICE_THRESHOLD
            is_high = price >= HIGH_PRICE_THRESHOLD
            if not (is_low or is_high):
                continue

            ts = parse_timestamp_sec(
                tr.get("timestamp")
                or tr.get("match_time")
                or tr.get("created_at")
                or tr.get("createdAt")
            )
            if ts is None:
                continue
            if ts < (start_ts - PRE_ORDER_WINDOW_SEC) or ts > (end_ts + POST_CANDLE_GRACE_SEC):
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

            # Complementary matching: $0.01 on S OR $0.99 on opposite(S) fills passive $0.01 bid on S
            target_side = rep_side if is_low else ("DOWN" if rep_side == "UP" else "UP")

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
            dedup_key = (target_side, tx_hash, int(ts), round(size, 4))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            rel_t = max(0.0, ts - start_ts)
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
    }


# ==============================================================================
# Live-Data Strategy Engine (Strictly Causal + Exact 60s TWAP Asian Pricing)
# ==============================================================================
def evaluate_strategies_on_candle(
    spot_helper: SpotWindowHelper,
    candle: Dict[str, Any],
    base_stake: float,
    queue_stress_shares: float,
    twap_regime_ts: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Runs all 8 core strategies simultaneously on the exact same candle & 1s spot path.
    Automatically applies:
      - European spot digital fair-value model for start_ts < twap_regime_ts
      - Exact Chainlink 60s TWAP Asian digital fair-value model for start_ts >= twap_regime_ts
    Evaluates fills at both +2s and +3s cancel latencies under Touch and HeavyQueue.
    """
    start_ts = candle["start_ts"]
    winner = candle["winner"]
    is_twap_regime = start_ts >= twap_regime_ts
    events = {"UP": candle["events_up"], "DOWN": candle["events_down"]}

    feat = spot_helper.extract_pre_candle_features(start_ts)
    idx0 = feat["idx0"]
    s0 = feat["s0"]
    sigma_15m = feat["sigma_15m"]
    vol_ratio = feat["vol_ratio"]
    rv_30m_bps = feat["rv_30m_bps"]
    z_pre_5m = feat["z_pre_5m"]
    prev_range_bps = feat["prev_range_bps"]

    active_cfg: Dict[str, Tuple[Tuple[str, ...], float]] = {
        "S0_Raw_Baseline": (("UP", "DOWN"), 1.0),
        "S1_TimeDecay_Cutoff_180s": (("UP", "DOWN"), 1.0),
        "S2_LiveBS_FairValue_Shield": (("UP", "DOWN"), 1.0),
        "S5_AntiDrift_KER_KillSwitch": (("UP", "DOWN"), 1.0),
        "S7_TWAP_Mispricing_Shield": (("UP", "DOWN"), 1.0),
    }

    # S3: Pre-candle Volatility Expansion Gate
    if rv_30m_bps >= 8.0 and (vol_ratio >= 1.18 or prev_range_bps >= 18.0):
        active_cfg["S3_VolRegime_JumpSnipe"] = (("UP", "DOWN"), 1.0)
    else:
        active_cfg["S3_VolRegime_JumpSnipe"] = ((), 1.0)

    # S4: Pre-candle Mean Reversion Exhaustion (One-Sided Contrarian)
    if rv_30m_bps >= 6.0 and abs(z_pre_5m) >= 1.25:
        rev_side = "DOWN" if z_pre_5m > 0 else "UP"
        active_cfg["S4_MeanReversion_Exhaustion"] = ((rev_side,), 1.0)
    else:
        active_cfg["S4_MeanReversion_Exhaustion"] = ((), 1.0)

    # S6: Hybrid Quant Ensemble (Vol Gate + Vol-Scaled Sizing)
    if rv_30m_bps >= 7.5:
        if vol_ratio >= 1.50:
            mult = 2.0
        elif vol_ratio >= 1.25:
            mult = 1.5
        else:
            mult = 1.0
        active_cfg["S6_Hybrid_Quant_Ensemble"] = (("UP", "DOWN"), mult)
    else:
        active_cfg["S6_Hybrid_Quant_Ensemble"] = ((), 1.0)

    trig: Dict[str, Dict[str, Optional[int]]] = {
        s: {"UP": None, "DOWN": None} for s in CORE_STRATEGIES
    }
    trig["S1_TimeDecay_Cutoff_180s"]["UP"] = 180
    trig["S1_TimeDecay_Cutoff_180s"]["DOWN"] = 180

    # Single-pass strictly causal 1-second live simulation over t = 0..299
    closes = spot_helper.closes
    path_len = 0.0
    prev_p = s0
    twap_sum = 0.0
    twap_k = 0

    s3_on = bool(active_cfg["S3_VolRegime_JumpSnipe"][0])
    s4_sides = active_cfg["S4_MeanReversion_Exhaustion"][0]
    s6_on = bool(active_cfg["S6_Hybrid_Quant_Ensemble"][0])

    for t in range(CANDLE_SEC):
        p_t = closes[idx0 + t]
        if t > 0 and prev_p > 0.0 and p_t > 0.0:
            path_len += abs(math.log(p_t / prev_p))
        prev_p = p_t

        rem = CANDLE_SEC - t
        d_spot = math.log(p_t / s0) if (p_t > 0.0 and s0 > 0.0) else 0.0
        ker = abs(d_spot) / max(path_len, 1e-9) if t >= 15 else 0.0

        # Exact contract-rule fair-value Z-score & win probabilities
        if is_twap_regime:
            if t < TWAP_START_SEC:
                # Effective variance time before 60s TWAP starts: (240 - t) + 60/3 = 260 - t
                tau_eff = (TWAP_START_SEC - t) + (TWAP_WINDOW_SEC / 3.0)
                z_fair = d_spot / (sigma_15m * math.sqrt(tau_eff))
                p_up = norm_cdf(z_fair)
            else:
                # Inside final 60s TWAP window: accumulate live realized average + remaining variance
                twap_sum += p_t
                twap_k += 1
                r = TWAP_WINDOW_SEC - twap_k  # 59 down to 0
                exp_a60 = (twap_sum + r * p_t) / float(TWAP_WINDOW_SEC)
                if r > 0:
                    # Exact discrete variance of (1/60)*sum_{j=1..r} B_j
                    tau_eff = (r * (r + 1) * (2 * r + 1)) / (6.0 * TWAP_WINDOW_SEC * TWAP_WINDOW_SEC)
                    d_fair = math.log(exp_a60 / s0) if (exp_a60 > 0.0 and s0 > 0.0) else 0.0
                    z_fair = d_fair / (sigma_15m * math.sqrt(tau_eff))
                    p_up = norm_cdf(z_fair)
                else:
                    z_fair = 10.0 if exp_a60 >= s0 else -10.0
                    p_up = 1.0 if exp_a60 >= s0 else 0.0
        else:
            # Pre-2026-08-14 European spot settlement
            z_fair = d_spot / (sigma_15m * math.sqrt(rem))
            p_up = norm_cdf(z_fair)

        p_down = 1.0 - p_up

        # S2: Live Fair-Value Shield (regime-aware Asian TWAP / European, 2.5% floor or t >= 265)
        if trig["S2_LiveBS_FairValue_Shield"]["UP"] is None:
            if p_up < 0.025 or t >= 265:
                trig["S2_LiveBS_FairValue_Shield"]["UP"] = t
        if trig["S2_LiveBS_FairValue_Shield"]["DOWN"] is None:
            if p_down < 0.025 or t >= 265:
                trig["S2_LiveBS_FairValue_Shield"]["DOWN"] = t

        # S3: VolRegime JumpSnipe (2.1 effective sigma shield or t >= 225)
        if s3_on:
            if trig["S3_VolRegime_JumpSnipe"]["UP"] is None:
                if z_fair < -2.10 or t >= 225:
                    trig["S3_VolRegime_JumpSnipe"]["UP"] = t
            if trig["S3_VolRegime_JumpSnipe"]["DOWN"] is None:
                if z_fair > 2.10 or t >= 225:
                    trig["S3_VolRegime_JumpSnipe"]["DOWN"] = t

        # S4: MeanReversion Exhaustion (3.0% fair-value floor or t >= 215)
        if s4_sides:
            side = s4_sides[0]
            if trig["S4_MeanReversion_Exhaustion"][side] is None:
                p_side = p_up if side == "UP" else p_down
                if p_side < 0.030 or t >= 215:
                    trig["S4_MeanReversion_Exhaustion"][side] = t

        # S5: AntiDrift KER KillSwitch
        if trig["S5_AntiDrift_KER_KillSwitch"]["UP"] is None:
            adv_z = -z_fair
            if (
                (t >= 15 and ker >= 0.50 and adv_z >= 1.40)
                or adv_z >= 2.15
                or (t >= 210 and adv_z >= 0.85)
            ):
                trig["S5_AntiDrift_KER_KillSwitch"]["UP"] = t
        if trig["S5_AntiDrift_KER_KillSwitch"]["DOWN"] is None:
            adv_z = z_fair
            if (
                (t >= 15 and ker >= 0.50 and adv_z >= 1.40)
                or adv_z >= 2.15
                or (t >= 210 and adv_z >= 0.85)
            ):
                trig["S5_AntiDrift_KER_KillSwitch"]["DOWN"] = t

        # S6: Hybrid Quant Ensemble (3.5% fair-value floor OR clean trend OR t >= 240)
        if s6_on:
            if trig["S6_Hybrid_Quant_Ensemble"]["UP"] is None:
                if p_up < 0.035 or (t >= 15 and ker >= 0.55 and (-z_fair) >= 1.50) or t >= 240:
                    trig["S6_Hybrid_Quant_Ensemble"]["UP"] = t
            if trig["S6_Hybrid_Quant_Ensemble"]["DOWN"] is None:
                if p_down < 0.035 or (t >= 15 and ker >= 0.55 and z_fair >= 1.50) or t >= 240:
                    trig["S6_Hybrid_Quant_Ensemble"]["DOWN"] = t

        # S7: TWAP Mispricing Shield — tight 3.0% pre-TWAP, strict 5.5% inside TWAP [240..275], hard stop 275
        if trig["S7_TWAP_Mispricing_Shield"]["UP"] is None:
            if (t < TWAP_START_SEC and p_up < 0.030) or (t >= TWAP_START_SEC and p_up < 0.055) or t >= 275:
                trig["S7_TWAP_Mispricing_Shield"]["UP"] = t
        if trig["S7_TWAP_Mispricing_Shield"]["DOWN"] is None:
            if (t < TWAP_START_SEC and p_down < 0.030) or (t >= TWAP_START_SEC and p_down < 0.055) or t >= 275:
                trig["S7_TWAP_Mispricing_Shield"]["DOWN"] = t

    results: Dict[str, Dict[str, Any]] = {}
    for strat in CORE_STRATEGIES:
        sides, mult = active_cfg[strat]
        if not sides:
            continue
        stake = round(base_stake * mult, 4)
        strat_rec: Dict[str, Any] = {
            "placed": len(sides),
            "stake": stake,
            "lat": {},
        }
        any_fill = False
        for lat in LATENCIES_SEC:
            t_fills = 0
            t_wins = 0
            t_pnl = 0.0
            hq_fills = 0
            hq_wins = 0
            hq_pnl = 0.0

            for side in sides:
                side_evs = events[side]
                if not side_evs:
                    continue
                tr_t = trig[strat][side]
                t_eff = 305.0 if tr_t is None else float(tr_t + lat)

                active_vol = 0.0
                touched = False
                for ev_t, ev_sz in side_evs:
                    if ev_t <= t_eff:
                        touched = True
                        active_vol += ev_sz
                    else:
                        break

                if touched:
                    any_fill = True
                    won = 1 if (winner == side) else 0
                    pnl = stake * (99.0 if won else -1.0)
                    t_fills += 1
                    t_wins += won
                    t_pnl += pnl

                    if active_vol >= queue_stress_shares:
                        hq_fills += 1
                        hq_wins += won
                        hq_pnl += pnl

            strat_rec["lat"][str(lat)] = [
                t_fills,
                t_wins,
                round(t_pnl, 4),
                hq_fills,
                hq_wins,
                round(hq_pnl, 4),
            ]

        strat_rec["has_fill"] = any_fill
        results[strat] = strat_rec

    return results


# ==============================================================================
# Shard Runner (Mode: shard)
# ==============================================================================
async def run_shard(args: argparse.Namespace) -> None:
    stagger_sec = (args.shard_index % 10) * 1.5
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
            raise ValueError(f"Unsupported asset: {a}. Supported: {list(ASSET_TO_BINANCE_SYMBOL)}")

    meta = {
        "shard_index": args.shard_index,
        "total_shards": args.total_shards,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "twap_date": args.twap_date,
        "days_total": args.days,
        "shard_days": [d.strftime("%Y-%m-%d") for d in shard_days],
        "assets": assets,
        "base_stake": args.stake,
        "queue_stress_shares": args.queue_stress,
        "slots_checked": 0,
        "markets_found": 0,
        "markets_resolved": 0,
        "markets_resolved_pre_twap": 0,
        "markets_resolved_post_twap": 0,
        "markets_unresolved": 0,
        "raw_trades_scanned": 0,
        "spot_sources": defaultdict(int),
        "spot_missing_days": 0,
        "elapsed_sec": 0.0,
    }

    placed_counts: Dict[str, int] = defaultdict(int)
    eligible_candles: Dict[str, int] = defaultdict(int)
    regime_placed: Dict[str, Dict[str, int]] = {"pre": defaultdict(int), "post": defaultdict(int)}
    regime_eligible: Dict[str, Dict[str, int]] = {"pre": defaultdict(int), "post": defaultdict(int)}
    asset_candles: Dict[str, int] = defaultdict(int)
    filled_records: List[Any] = []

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
                candle_timestamps = [day_start_ts + k * CANDLE_SEC for k in range(288)]
                meta["slots_checked"] += len(candle_timestamps)

                tasks = [
                    fetch_polymarket_candle(client, asset, ts)
                    for ts in candle_timestamps
                ]
                candles = await asyncio.gather(*tasks)

                for candle in candles:
                    if candle is None:
                        continue
                    meta["markets_found"] += 1
                    if candle["status"] != "resolved":
                        meta["markets_unresolved"] += 1
                        continue

                    meta["markets_resolved"] += 1
                    reg_key = "post" if candle["start_ts"] >= twap_ts else "pre"
                    if reg_key == "post":
                        meta["markets_resolved_post_twap"] += 1
                    else:
                        meta["markets_resolved_pre_twap"] += 1

                    meta["raw_trades_scanned"] += candle["raw_trades"]
                    asset_candles[asset] += 1

                    strat_res = evaluate_strategies_on_candle(
                        spot_helper=spot_helper,
                        candle=candle,
                        base_stake=args.stake,
                        queue_stress_shares=args.queue_stress,
                        twap_regime_ts=twap_ts,
                    )

                    compact_fills: Dict[str, Any] = {}
                    for strat, rec in strat_res.items():
                        eligible_candles[strat] += 1
                        placed_counts[strat] += rec["placed"]
                        regime_eligible[reg_key][strat] += 1
                        regime_placed[reg_key][strat] += rec["placed"]
                        if rec["has_fill"]:
                            compact_fills[strat] = [
                                rec["stake"],
                                rec["lat"]["2"],
                                rec["lat"]["3"],
                            ]

                    if compact_fills:
                        filled_records.append([candle["start_ts"], asset, compact_fills])

                prev_day_spot = cur_day_spot
                prev_day_loaded_date = day_str
                print(
                    f"[Shard {args.shard_index}] {asset.upper()} {day_str} ({'TWAP' if day_start_ts >= twap_ts else 'PRE'}) | "
                    f"resolved={meta['markets_resolved']} | filled_candles={len(filled_records)}",
                    flush=True,
                )

        meta["http_stats"] = dict(client.stats)

    meta["elapsed_sec"] = round(time.monotonic() - t0_wall, 2)
    meta["spot_sources"] = dict(meta["spot_sources"])

    payload = {
        "meta": meta,
        "placed_counts": dict(placed_counts),
        "eligible_candles": dict(eligible_candles),
        "regime_placed": {k: dict(v) for k, v in regime_placed.items()},
        "regime_eligible": {k: dict(v) for k, v in regime_eligible.items()},
        "asset_candles": dict(asset_candles),
        "filled_records": filled_records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if str(out_path).endswith(".gz"):
        with gzip.open(out_path, "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    print(
        f"[Shard {args.shard_index}] Finished in {meta['elapsed_sec']}s -> {out_path} "
        f"(resolved={meta['markets_resolved']}, filled_records={len(filled_records)})",
        flush=True,
    )


# ==============================================================================
# Statistical Metrics, Regime Split, Walk-Forward OOS & Monte Carlo (Mode: merge)
# ==============================================================================
def compute_series_metrics(
    events: List[Tuple[int, int, int, float, float]],
    months_span: float,
    base_stake: float,
    eligible_candles: int = 0,
    orders_placed: int = 0,
) -> Dict[str, Any]:
    total_fills = sum(e[1] for e in events)
    total_wins = sum(e[2] for e in events)
    total_pnl = sum(e[3] for e in events)
    total_staked = sum(e[4] for e in events)

    win_rate = (total_wins / total_fills * 100.0) if total_fills > 0 else 0.0
    roi_per_fill = (total_pnl / total_staked * 100.0) if total_staked > 0 else 0.0
    monthly_pnl = (total_pnl / months_span) if months_span > 1e-6 else 0.0

    per_fill_pnls: List[float] = []
    for _ts, fills, wins, pnl, stake_sum in events:
        if fills <= 0:
            continue
        unit_stake = stake_sum / fills
        losses = fills - wins
        for _ in range(losses):
            per_fill_pnls.append(-unit_stake)
        for _ in range(wins):
            per_fill_pnls.append(unit_stake * 99.0)

    equity = 0.0
    peak = 0.0
    mdd = 0.0
    cur_streak = 0
    max_streak = 0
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
        t_stat = 0.0
        p_val = 1.0

    if monthly_pnl > 0:
        scale_for_1k = 1000.0 / monthly_pnl
        implied_stake_1k = base_stake * scale_for_1k
        implied_mdd_1k = mdd * scale_for_1k
    else:
        implied_stake_1k = None
        implied_mdd_1k = None

    p_est = (total_wins / total_fills) if total_fills > 0 else 0.0
    kelly_full = max(0.0, p_est - (1.0 - p_est) / 99.0)
    kelly_quarter = kelly_full * 0.25

    return {
        "eligible_candles": eligible_candles,
        "orders_placed": orders_placed,
        "fills": total_fills,
        "wins": total_wins,
        "win_rate_pct": round(win_rate, 3),
        "roi_pct": round(roi_per_fill, 2),
        "total_pnl": round(total_pnl, 2),
        "monthly_pnl": round(monthly_pnl, 2),
        "mdd_usd": round(mdd, 2),
        "max_loss_streak": max_streak,
        "t_stat": round(t_stat, 3),
        "p_value": round(p_val, 5),
        "implied_stake_1k": round(implied_stake_1k, 2) if implied_stake_1k is not None else None,
        "implied_mdd_1k": round(implied_mdd_1k, 2) if implied_mdd_1k is not None else None,
        "kelly_full_pct": round(kelly_full * 100.0, 3),
        "kelly_quarter_pct": round(kelly_quarter * 100.0, 3),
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
        "steps_per_path": steps,
        "bankrolls": {},
    }

    for b0 in bankrolls:
        ruin_cnt = 0
        profit_cnt = 0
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
                pnl = per_fill_pnls[rng.randrange(n_pool)]
                eq += pnl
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
        p5 = finals[int(0.05 * n_paths)]
        p50 = finals[int(0.50 * n_paths)]
        p95 = finals[int(0.95 * n_paths)]

        target_summary = {}
        for t in targets:
            prob = target_hits[t] / n_paths * 100.0
            med_m = round(statistics.median(target_months[t]), 2) if target_months[t] else None
            target_summary[str(int(t))] = {
                "prob_pct": round(prob, 2),
                "median_months": med_m,
            }

        out["bankrolls"][str(int(b0))] = {
            "ruin_prob_pct": round(ruin_cnt / n_paths * 100.0, 2),
            "profit_prob_pct": round(profit_cnt / n_paths * 100.0, 2),
            "p5_final": round(p5, 2),
            "median_final": round(p50, 2),
            "p95_final": round(p95, 2),
            "targets": target_summary,
        }

    return out


def build_temporal_tables(
    raw_events: List[Tuple[int, int, int, float, float]],
    months_span: float,
) -> Dict[str, Any]:
    utc_hour = defaultdict(lambda: [0, 0, 0.0, 0.0])
    irst_hour = defaultdict(lambda: [0, 0, 0.0, 0.0])
    dow_utc = defaultdict(lambda: [0, 0, 0.0, 0.0])
    hour_dow = defaultdict(lambda: [0, 0, 0.0, 0.0])
    hour_month_pnl = defaultdict(lambda: defaultdict(float))
    dow_month_pnl = defaultdict(lambda: defaultdict(float))

    for ts, fills, wins, pnl, stake_sum in raw_events:
        dt_u = datetime.fromtimestamp(ts, tz=timezone.utc)
        dt_ir = datetime.fromtimestamp(ts + IRST_OFFSET_SEC, tz=timezone.utc)
        h_u = dt_u.hour
        h_ir = dt_ir.hour
        d_u = dt_u.weekday()
        ym = dt_u.strftime("%Y-%m")

        for bucket, key in (
            (utc_hour, h_u),
            (irst_hour, h_ir),
            (dow_utc, d_u),
            (hour_dow, (h_u, d_u)),
        ):
            b = bucket[key]
            b[0] += fills
            b[1] += wins
            b[2] += pnl
            b[3] += stake_sum

        hour_month_pnl[h_u][ym] += pnl
        dow_month_pnl[d_u][ym] += pnl

    def fmt_bucket(b: List[Any], m_map: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        fills, wins, pnl, stk = b
        wr = (wins / fills * 100.0) if fills > 0 else 0.0
        roi = (pnl / stk * 100.0) if stk > 0 else 0.0
        pos_m = sum(1 for v in m_map.values() if v > 0) if m_map else 0
        tot_m = len(m_map) if m_map else 0
        mo_pnl = (pnl / months_span) if months_span > 1e-6 else 0.0
        return {
            "fills": fills,
            "wins": wins,
            "win_rate_pct": round(wr, 3),
            "roi_pct": round(roi, 2),
            "total_pnl": round(pnl, 2),
            "monthly_pnl": round(mo_pnl, 2),
            "positive_months": f"{pos_m}/{tot_m}" if tot_m else "0/0",
        }

    utc_hour_out = {}
    for h in range(24):
        ir_start_h = (h + 3) % 24
        ir_end_h = (h + 4) % 24
        entry = fmt_bucket(utc_hour[h], hour_month_pnl[h])
        entry["irst_window"] = f"{ir_start_h:02d}:30-{ir_end_h:02d}:30"
        utc_hour_out[f"{h:02d}"] = entry

    irst_hour_out = {f"{h:02d}": fmt_bucket(irst_hour[h]) for h in range(24)}
    dow_out = {
        DOW_NAMES[d]: fmt_bucket(dow_utc[d], dow_month_pnl[d]) for d in range(7)
    }

    hd_matrix = {}
    for h in range(24):
        hd_matrix[f"{h:02d}"] = {}
        for d in range(7):
            b = hour_dow[(h, d)]
            fills, wins, pnl, _ = b
            wr = (wins / fills * 100.0) if fills > 0 else 0.0
            hd_matrix[f"{h:02d}"][DOW_NAMES[d]] = {
                "fills": fills,
                "wins": wins,
                "win_rate_pct": round(wr, 2),
                "pnl": round(pnl, 2),
            }

    return {
        "by_utc_hour": utc_hour_out,
        "by_irst_hour": irst_hour_out,
        "by_dow_utc": dow_out,
        "hour_x_dow_utc": hd_matrix,
    }


def merge_and_report(args: argparse.Namespace) -> None:
    in_dir = Path(args.input_dir)
    shard_files = sorted(
        list(in_dir.rglob("*.json.gz")) + list(in_dir.rglob("*.json"))
    )
    if not shard_files:
        raise FileNotFoundError(f"No shard JSON files found in {in_dir}")

    all_records: List[Any] = []
    placed_totals: Dict[str, int] = defaultdict(int)
    eligible_totals: Dict[str, int] = defaultdict(int)
    regime_placed_totals: Dict[str, Dict[str, int]] = {"pre": defaultdict(int), "post": defaultdict(int)}
    regime_eligible_totals: Dict[str, Dict[str, int]] = {"pre": defaultdict(int), "post": defaultdict(int)}
    asset_candles_totals: Dict[str, int] = defaultdict(int)
    shard_indices_found: List[int] = []

    agg_meta: Dict[str, Any] = {
        "shards_loaded": 0,
        "expected_shards": 0,
        "missing_shards": [],
        "start_date": None,
        "end_date": None,
        "twap_date": args.twap_date,
        "days_total": 0,
        "pre_twap_days": 0,
        "post_twap_days": 0,
        "assets": [],
        "base_stake": args.stake,
        "queue_stress_shares": 2000.0,
        "slots_checked": 0,
        "markets_found": 0,
        "markets_resolved": 0,
        "markets_resolved_pre_twap": 0,
        "markets_resolved_post_twap": 0,
        "markets_unresolved": 0,
        "raw_trades_scanned": 0,
        "spot_missing_days": 0,
        "spot_sources": defaultdict(int),
        "http_stats": defaultdict(int),
    }

    for sf in shard_files:
        if str(sf).endswith(".gz"):
            with gzip.open(sf, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(sf, "r", encoding="utf-8") as f:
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
        agg_meta["base_stake"] = m["base_stake"]
        agg_meta["queue_stress_shares"] = m["queue_stress_shares"]
        agg_meta["slots_checked"] += m.get("slots_checked", 0)
        agg_meta["markets_found"] += m.get("markets_found", 0)
        agg_meta["markets_resolved"] += m.get("markets_resolved", 0)
        agg_meta["markets_resolved_pre_twap"] += m.get("markets_resolved_pre_twap", 0)
        agg_meta["markets_resolved_post_twap"] += m.get("markets_resolved_post_twap", 0)
        agg_meta["markets_unresolved"] += m.get("markets_unresolved", 0)
        agg_meta["raw_trades_scanned"] += m.get("raw_trades_scanned", 0)
        agg_meta["spot_missing_days"] += m.get("spot_missing_days", 0)
        for k, v in (m.get("spot_sources") or {}).items():
            agg_meta["spot_sources"][k] += v
        for k, v in (m.get("http_stats") or {}).items():
            agg_meta["http_stats"][k] += v

        for k, v in (data.get("placed_counts") or {}).items():
            placed_totals[k] += v
        for k, v in (data.get("eligible_candles") or {}).items():
            eligible_totals[k] += v
        for rk in ("pre", "post"):
            for k, v in ((data.get("regime_placed") or {}).get(rk) or {}).items():
                regime_placed_totals[rk][k] += v
            for k, v in ((data.get("regime_eligible") or {}).get(rk) or {}).items():
                regime_eligible_totals[rk][k] += v
        for k, v in (data.get("asset_candles") or {}).items():
            asset_candles_totals[k] += v

        all_records.extend(data.get("filled_records") or [])

    agg_meta["missing_shards"] = sorted(
        set(range(agg_meta["expected_shards"])) - set(shard_indices_found)
    )
    agg_meta["spot_sources"] = dict(agg_meta["spot_sources"])
    agg_meta["http_stats"] = dict(agg_meta["http_stats"])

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

    # ------------------------------------------------------------------
    # Build S8_WalkForward_TimeFiltered (Strictly leak-free: fit Train, test OOS)
    # ------------------------------------------------------------------
    base_wf_strat = "S2_LiveBS_FairValue_Shield"
    train_hour_pnl = defaultdict(float)
    train_hour_fills = defaultdict(int)
    for ts, fills, _wins, pnl, _stk in streams[base_wf_strat]["2"]["touch"]:
        if ts < split_ts:
            h = datetime.fromtimestamp(ts, tz=timezone.utc).hour
            train_hour_pnl[h] += pnl
            train_hour_fills[h] += fills

    wf_selected_hours = sorted(
        h for h in range(24) if train_hour_fills[h] >= 5 and train_hour_pnl[h] > 0
    )
    if not wf_selected_hours:
        wf_selected_hours = sorted(
            sorted(range(24), key=lambda h: train_hour_pnl[h], reverse=True)[:12]
        )
    wf_hour_set = set(wf_selected_hours)

    all_strategies = CORE_STRATEGIES + ["S8_WalkForward_TimeFiltered"]
    streams["S8_WalkForward_TimeFiltered"] = {"2": {"touch": [], "hq": []}, "3": {"touch": [], "hq": []}}
    for lat_str in ("2", "3"):
        for qm in ("touch", "hq"):
            streams["S8_WalkForward_TimeFiltered"][lat_str][qm] = [
                ev
                for ev in streams[base_wf_strat][lat_str][qm]
                if datetime.fromtimestamp(ev[0], tz=timezone.utc).hour in wf_hour_set
            ]
    frac_wf = len(wf_hour_set) / 24.0
    eligible_totals["S8_WalkForward_TimeFiltered"] = int(eligible_totals[base_wf_strat] * frac_wf)
    placed_totals["S8_WalkForward_TimeFiltered"] = int(placed_totals[base_wf_strat] * frac_wf)
    for rk in ("pre", "post"):
        regime_eligible_totals[rk]["S8_WalkForward_TimeFiltered"] = int(
            regime_eligible_totals[rk][base_wf_strat] * frac_wf
        )
        regime_placed_totals[rk]["S8_WalkForward_TimeFiltered"] = int(
            regime_placed_totals[rk][base_wf_strat] * frac_wf
        )

    # ------------------------------------------------------------------
    # Compute Full, Regime Split (Pre/Post TWAP), Train/OOS & Dual Monte Carlo
    # ------------------------------------------------------------------
    strategy_summary: Dict[str, Any] = {}
    monthly_breakdown: Dict[str, Dict[str, Any]] = {}
    monte_carlo_full: Dict[str, Any] = {}
    monte_carlo_post_twap: Dict[str, Any] = {}

    bankrolls = [100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0]
    targets = [1000.0, 5000.0, 10000.0]

    for idx_s, strat in enumerate(all_strategies):
        ev_2_touch = streams[strat]["2"]["touch"]
        ev_2_hq = streams[strat]["2"]["hq"]
        ev_3_touch = streams[strat]["3"]["touch"]

        m_full = compute_series_metrics(
            ev_2_touch,
            months_total,
            base_stake,
            eligible_candles=eligible_totals[strat],
            orders_placed=placed_totals[strat],
        )
        m_hq = compute_series_metrics(ev_2_hq, months_total, base_stake)
        m_lat3 = compute_series_metrics(ev_3_touch, months_total, base_stake)

        # Full 180-day 50/50 Train vs Blind OOS
        ev_train = [e for e in ev_2_touch if e[0] < split_ts]
        ev_oos = [e for e in ev_2_touch if e[0] >= split_ts]
        m_train = compute_series_metrics(ev_train, months_half, base_stake)
        m_oos = compute_series_metrics(ev_oos, months_half, base_stake)

        # Regime Split: Pre-TWAP (< 2026-08-14) vs Post-TWAP (>= 2026-08-14)
        ev_pre = [e for e in ev_2_touch if e[0] < twap_ts]
        ev_post = [e for e in ev_2_touch if e[0] >= twap_ts]
        ev_post_hq = [e for e in ev_2_hq if e[0] >= twap_ts]
        ev_post_lat3 = [e for e in ev_3_touch if e[0] >= twap_ts]

        m_pre = compute_series_metrics(
            ev_pre,
            pre_months,
            base_stake,
            eligible_candles=regime_eligible_totals["pre"][strat],
            orders_placed=regime_placed_totals["pre"][strat],
        )
        m_post = compute_series_metrics(
            ev_post,
            post_months,
            base_stake,
            eligible_candles=regime_eligible_totals["post"][strat],
            orders_placed=regime_placed_totals["post"][strat],
        )
        m_post_hq = compute_series_metrics(ev_post_hq, post_months, base_stake)
        m_post_lat3 = compute_series_metrics(ev_post_lat3, post_months, base_stake)

        # Post-TWAP-only 50/50 Train vs OOS (pure current live regime stability check)
        ev_post_tr = [e for e in ev_post if e[0] < post_split_ts]
        ev_post_oos = [e for e in ev_post if e[0] >= post_split_ts]
        m_post_tr = compute_series_metrics(ev_post_tr, post_half_months, base_stake)
        m_post_oos = compute_series_metrics(ev_post_oos, post_half_months, base_stake)

        # Dual Monte Carlo: Full 6m AND Current Live Regime (Post-TWAP)
        monte_carlo_full[strat] = run_monte_carlo(
            per_fill_pnls=m_full["_per_fill_pnls"],
            fills_per_month=m_full["fills"] / max(months_total, 1e-6),
            bankrolls=bankrolls,
            targets=targets,
            n_paths=5000,
            horizon_months=6,
            seed=42 + idx_s,
        )
        monte_carlo_post_twap[strat] = run_monte_carlo(
            per_fill_pnls=m_post["_per_fill_pnls"],
            fills_per_month=(m_post["fills"] / post_months) if post_months > 1e-6 else 0.0,
            bankrolls=bankrolls,
            targets=targets,
            n_paths=5000,
            horizon_months=6,
            seed=1042 + idx_s,
        )

        # Month-by-month breakdown (+2s Touch)
        by_ym = defaultdict(list)
        for ev in ev_2_touch:
            ym = datetime.fromtimestamp(ev[0], tz=timezone.utc).strftime("%Y-%m")
            by_ym[ym].append(ev)
        monthly_breakdown[strat] = {}
        for ym in sorted(by_ym.keys()):
            mm = compute_series_metrics(by_ym[ym], 1.0, base_stake)
            mm.pop("_per_fill_pnls", None)
            monthly_breakdown[strat][ym] = mm

        for d in (
            m_full, m_hq, m_lat3, m_train, m_oos,
            m_pre, m_post, m_post_hq, m_post_lat3, m_post_tr, m_post_oos
        ):
            d.pop("_per_fill_pnls", None)

        strategy_summary[strat] = {
            "primary_touch_2s": m_full,
            "heavy_queue_2s": m_hq,
            "touch_3s": m_lat3,
            "train_90d": m_train,
            "oos_test_90d": m_oos,
            "pre_twap_touch_2s": m_pre,
            "post_twap_touch_2s": m_post,
            "post_twap_heavy_queue_2s": m_post_hq,
            "post_twap_touch_3s": m_post_lat3,
            "post_twap_train": m_post_tr,
            "post_twap_oos": m_post_oos,
        }

    # Temporal Maps on Raw Baseline (S0): Full, Pre-TWAP, and Post-TWAP
    raw_all = streams["S0_Raw_Baseline"]["2"]["touch"]
    raw_pre = [e for e in raw_all if e[0] < twap_ts]
    raw_post = [e for e in raw_all if e[0] >= twap_ts]

    temporal_raw = build_temporal_tables(raw_all, months_total)
    temporal_raw_pre = build_temporal_tables(raw_pre, pre_months)
    temporal_raw_post = build_temporal_tables(raw_post, post_months)

    # Per-Asset Summary (+2s Touch: Full & Post-TWAP)
    per_asset_summary: Dict[str, Any] = {}
    for asset in agg_meta["assets"]:
        per_asset_summary[asset] = {}
        for strat in CORE_STRATEGIES:
            evs = per_asset_streams[asset][strat]
            evs_post = [e for e in evs if e[0] >= twap_ts]
            mm_all = compute_series_metrics(evs, months_total, base_stake, eligible_candles=asset_candles_totals[asset])
            mm_post = compute_series_metrics(evs_post, post_months, base_stake)
            mm_all.pop("_per_fill_pnls", None)
            mm_post.pop("_per_fill_pnls", None)
            per_asset_summary[asset][strat] = {"full": mm_all, "post_twap": mm_post}

    report_json = {
        "meta": agg_meta,
        "walk_forward_selected_utc_hours": wf_selected_hours,
        "strategies": strategy_summary,
        "temporal_raw_baseline": temporal_raw,
        "temporal_raw_pre_twap": temporal_raw_pre,
        "temporal_raw_post_twap": temporal_raw_post,
        "monthly_breakdown": monthly_breakdown,
        "per_asset_summary": per_asset_summary,
        "monte_carlo_full": monte_carlo_full,
        "monte_carlo_post_twap": monte_carlo_post_twap,
    }

    json_path = Path(args.out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)

    txt = render_text_report(report_json)
    txt_path = Path(args.out_txt)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)

    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with open(summary_env, "a", encoding="utf-8") as sf:
            sf.write(render_github_step_summary(report_json))

    print(f"Unified reports written:\n  TXT : {txt_path}\n  JSON: {json_path}", flush=True)


def _oos_badge(tr: Dict[str, Any], oos: Dict[str, Any]) -> str:
    if oos["fills"] < 10:
        return "LOW_SAMPLE"
    if oos["monthly_pnl"] > 0 and tr["monthly_pnl"] > 0 and oos["t_stat"] >= 1.5:
        return "ROBUST_PASS"
    if oos["monthly_pnl"] > 0 and tr["monthly_pnl"] > 0:
        return "POSITIVE_WEAK"
    return "FAILED_OOS"


def render_text_report(data: Dict[str, Any]) -> str:
    lines: List[str] = []
    m = data["meta"]
    strats = data["strategies"]
    twap_ym = m["twap_date"][:7]

    lines.append("=" * 124)
    lines.append("POLYMARKET 5-MINUTE CRYPTO ($0.01 MAKER) — UNIFIED 6-MONTH QUANTITATIVE BACKTEST REPORT (TWAP REGIME-AWARE)")
    lines.append("=" * 124)
    lines.append(
        f"Window: {m['start_date']} to {m['end_date']} ({m['days_total']}d total: "
        f"Pre-TWAP={m['pre_twap_days']}d < {m['twap_date']} | Post-TWAP={m['post_twap_days']}d >= {m['twap_date']})"
    )
    lines.append(
        f"Assets: {', '.join(a.upper() for a in m['assets'])} | "
        f"Base Stake: ${m['base_stake']:.2f}/side | HeavyQueue Threshold: {m['queue_stress_shares']:.0f} sh"
    )
    lines.append(
        f"Shards Loaded: {m['shards_loaded']}/{m['expected_shards']} "
        f"(Missing: {m['missing_shards'] or 'None'})"
    )
    lines.append(
        f"Coverage: Slots={m['slots_checked']:,} | Gamma Found={m['markets_found']:,} | "
        f"Resolved={m['markets_resolved']:,} (Pre-TWAP={m['markets_resolved_pre_twap']:,}, "
        f"Post-TWAP={m['markets_resolved_post_twap']:,}) | Trades Scanned={m['raw_trades_scanned']:,}"
    )
    lines.append(f"Binance Spot Sources: {m['spot_sources']} | Missing Spot Days: {m['spot_missing_days']}")
    lines.append(
        f"Walk-Forward (S8) UTC Hours Trained Strictly on First Half: {data['walk_forward_selected_utc_hours']}"
    )
    lines.append("")

    # 1. Full 6-Month Unified Strategy Matrix
    lines.append("-" * 124)
    lines.append("1. FULL 6-MONTH STRATEGY COMPARISON MATRIX (Primary: Touch @ +2s | HeavyQueue @ +2s | Touch @ +3s)")
    lines.append("-" * 124)
    h1 = (
        f"{'Strategy':<28} {'Fills':>6} {'Wins':>5} {'WR%':>6} {'ROI%':>7} "
        f"{'MoPnL($)':>9} {'MDD($)':>8} {'MaxLS':>5} {'t-stat':>6} | "
        f"{'HQ_WR%':>6} {'HQ_Mo$':>8} | {'+3sWR%':>6} {'+3sMo$':>8} | {'Stk@1k$':>7}"
    )
    lines.append(h1)
    lines.append("-" * len(h1))
    for name, b in strats.items():
        p, hq, l3 = b["primary_touch_2s"], b["heavy_queue_2s"], b["touch_3s"]
        stk1k = f"${p['implied_stake_1k']:.1f}" if p["implied_stake_1k"] is not None else "N/A"
        lines.append(
            f"{name:<28} {p['fills']:>6} {p['wins']:>5} {p['win_rate_pct']:>6.2f} {p['roi_pct']:>7.1f} "
            f"{p['monthly_pnl']:>9.1f} {p['mdd_usd']:>8.1f} {p['max_loss_streak']:>5} {p['t_stat']:>6.2f} | "
            f"{hq['win_rate_pct']:>6.2f} {hq['monthly_pnl']:>8.1f} | "
            f"{l3['win_rate_pct']:>6.2f} {l3['monthly_pnl']:>8.1f} | {stk1k:>7}"
        )
    lines.append("")

    # 2. Structural Regime Split: Pre-TWAP (< 2026-08-14) vs Post-TWAP (>= 2026-08-14)
    lines.append("-" * 124)
    lines.append(
        f"2. REGIME SHIFT ANALYSIS: PRE-TWAP (< {m['twap_date']}, European Spot) vs "
        f"POST-TWAP (>= {m['twap_date']}, Chainlink 60s TWAP)"
    )
    lines.append("-" * 124)
    h2 = (
        f"{'Strategy':<28} | {'PreFil':>6} {'PreWR%':>6} {'PreMo$':>8} {'Pre_t':>5} | "
        f"{'PstFil':>6} {'PstWR%':>6} {'PstMo$':>8} {'PstMDD':>7} {'Pst_t':>5} | "
        f"{'dWR%':>6} | {'PstHQ%':>6} {'Pst3s$':>7} {'Stk1k$':>6}"
    )
    lines.append(h2)
    lines.append("-" * len(h2))
    for name, b in strats.items():
        pr = b["pre_twap_touch_2s"]
        po = b["post_twap_touch_2s"]
        phq = b["post_twap_heavy_queue_2s"]
        pl3 = b["post_twap_touch_3s"]
        dwr = po["win_rate_pct"] - pr["win_rate_pct"]
        stk1k = f"${po['implied_stake_1k']:.0f}" if po["implied_stake_1k"] is not None else "N/A"
        lines.append(
            f"{name:<28} | {pr['fills']:>6} {pr['win_rate_pct']:>6.2f} {pr['monthly_pnl']:>8.1f} {pr['t_stat']:>5.2f} | "
            f"{po['fills']:>6} {po['win_rate_pct']:>6.2f} {po['monthly_pnl']:>8.1f} {po['mdd_usd']:>7.1f} {po['t_stat']:>5.2f} | "
            f"{dwr:>+6.2f} | {phq['win_rate_pct']:>6.2f} {pl3['monthly_pnl']:>7.1f} {stk1k:>6}"
        )
    lines.append("")

    # 3. Train vs Blind OOS Validation (Full 180d + Post-TWAP-only Live Regime)
    lines.append("-" * 124)
    lines.append("3A. FULL 180-DAY TRAIN (DAYS 1-90) vs BLIND OUT-OF-SAMPLE TEST (DAYS 91-180) — Touch @ +2s")
    lines.append("-" * 124)
    h3 = (
        f"{'Strategy':<28} | {'Tr_Fill':>7} {'Tr_WR%':>7} {'Tr_Mo$':>9} {'Tr_t':>6} | "
        f"{'OOS_Fil':>7} {'OOS_WR%':>7} {'OOS_Mo$':>9} {'OOS_t':>6} | {'OOS_Status':<14}"
    )
    lines.append(h3)
    lines.append("-" * len(h3))
    for name, b in strats.items():
        tr, oos = b["train_90d"], b["oos_test_90d"]
        lines.append(
            f"{name:<28} | {tr['fills']:>7} {tr['win_rate_pct']:>7.2f} {tr['monthly_pnl']:>9.1f} {tr['t_stat']:>6.2f} | "
            f"{oos['fills']:>7} {oos['win_rate_pct']:>7.2f} {oos['monthly_pnl']:>9.1f} {oos['t_stat']:>6.2f} | {_oos_badge(tr, oos):<14}"
        )
    lines.append("")

    lines.append("-" * 124)
    lines.append(f"3B. CURRENT LIVE REGIME ONLY (POST-TWAP >= {m['twap_date']}) — FIRST HALF TRAIN vs SECOND HALF BLIND OOS")
    lines.append("-" * 124)
    lines.append(h3)
    lines.append("-" * len(h3))
    for name, b in strats.items():
        tr, oos = b["post_twap_train"], b["post_twap_oos"]
        lines.append(
            f"{name:<28} | {tr['fills']:>7} {tr['win_rate_pct']:>7.2f} {tr['monthly_pnl']:>9.1f} {tr['t_stat']:>6.2f} | "
            f"{oos['fills']:>7} {oos['win_rate_pct']:>7.2f} {oos['monthly_pnl']:>9.1f} {oos['t_stat']:>6.2f} | {_oos_badge(tr, oos):<14}"
        )
    lines.append("")

    # 4. Raw Baseline Hourly Breakdown (UTC + IRST Window, Full vs Pre vs Post TWAP)
    t_all = data["temporal_raw_baseline"]
    t_pre = data["temporal_raw_pre_twap"]
    t_post = data["temporal_raw_post_twap"]

    lines.append("-" * 124)
    lines.append("4. RAW BASELINE (S0) — HOUR-OF-DAY MAP (UTC + IRAN UTC+3:30) WITH PRE-TWAP vs POST-TWAP COMPARISON")
    lines.append("-" * 124)
    h4 = (
        f"{'UTC':<6} {'Iran (UTC+3:30)':<15} | {'AllFil':>6} {'AllWR%':>6} {'AllMo$':>8} {'PosMo':>6} | "
        f"{'PreWR%':>6} {'PreMo$':>8} | {'PstFil':>6} {'PstWR%':>6} {'PstMo$':>8} {'PstPos':>6}"
    )
    lines.append(h4)
    lines.append("-" * len(h4))
    for h_str in sorted(t_all["by_utc_hour"].keys()):
        ra = t_all["by_utc_hour"][h_str]
        rp = t_pre["by_utc_hour"][h_str]
        rq = t_post["by_utc_hour"][h_str]
        lines.append(
            f"{h_str+':00':<6} {ra['irst_window']:<15} | {ra['fills']:>6} {ra['win_rate_pct']:>6.2f} {ra['monthly_pnl']:>8.1f} {ra['positive_months']:>6} | "
            f"{rp['win_rate_pct']:>6.2f} {rp['monthly_pnl']:>8.1f} | "
            f"{rq['fills']:>6} {rq['win_rate_pct']:>6.2f} {rq['monthly_pnl']:>8.1f} {rq['positive_months']:>6}"
        )
    lines.append("")

    # 5. Exact Integer IRST Hour Breakdown (Full + Post-TWAP)
    lines.append("-" * 124)
    lines.append("5. RAW BASELINE (S0) — EXACT INTEGER IRAN HOUR BREAKDOWN (IRST = UTC+3:30) — FULL vs POST-TWAP")
    lines.append("-" * 124)
    h5 = (
        f"{'IRST_Hr':<12} | {'AllFil':>6} {'AllWin':>5} {'AllWR%':>6} {'AllMo$':>8} | "
        f"{'PstFil':>6} {'PstWin':>5} {'PstWR%':>6} {'PstMo$':>8}"
    )
    lines.append(h5)
    lines.append("-" * len(h5))
    for h_str in sorted(t_all["by_irst_hour"].keys()):
        ra = t_all["by_irst_hour"][h_str]
        rq = t_post["by_irst_hour"][h_str]
        lbl = f"{h_str}:00-{(int(h_str)+1)%24:02d}:00"
        lines.append(
            f"{lbl:<12} | {ra['fills']:>6} {ra['wins']:>5} {ra['win_rate_pct']:>6.2f} {ra['monthly_pnl']:>8.1f} | "
            f"{rq['fills']:>6} {rq['wins']:>5} {rq['win_rate_pct']:>6.2f} {rq['monthly_pnl']:>8.1f}"
        )
    lines.append("")

    # 6. Day-of-Week Breakdown (Full + Pre vs Post TWAP)
    lines.append("-" * 124)
    lines.append("6. RAW BASELINE (S0) — DAY-OF-WEEK BREAKDOWN (Mon-Sun UTC) — FULL vs PRE-TWAP vs POST-TWAP")
    lines.append("-" * 124)
    h6 = (
        f"{'Day':<5} | {'AllFil':>6} {'AllWR%':>6} {'AllMo$':>8} {'PosMo':>6} | "
        f"{'PreWR%':>6} {'PreMo$':>8} | {'PstFil':>6} {'PstWR%':>6} {'PstMo$':>8} {'PstPos':>6}"
    )
    lines.append(h6)
    lines.append("-" * len(h6))
    for d_name in DOW_NAMES:
        ra = t_all["by_dow_utc"][d_name]
        rp = t_pre["by_dow_utc"][d_name]
        rq = t_post["by_dow_utc"][d_name]
        lines.append(
            f"{d_name:<5} | {ra['fills']:>6} {ra['win_rate_pct']:>6.2f} {ra['monthly_pnl']:>8.1f} {ra['positive_months']:>6} | "
            f"{rp['win_rate_pct']:>6.2f} {rp['monthly_pnl']:>8.1f} | "
            f"{rq['fills']:>6} {rq['win_rate_pct']:>6.2f} {rq['monthly_pnl']:>8.1f} {rq['positive_months']:>6}"
        )
    lines.append("")

    # 7. Hour x Day-of-Week Matrix (Post-TWAP Live Regime — Full is also in JSON)
    lines.append("-" * 124)
    lines.append(f"7. RAW BASELINE (S0) — POST-TWAP (>= {m['twap_date']}) UTC HOUR x DAY-OF-WEEK MATRIX (WR%/PnL$)")
    lines.append("-" * 124)
    hd_hdr = f"{'UTC(IRST)':<13} " + " ".join(f"{d:>14}" for d in DOW_NAMES)
    lines.append(hd_hdr)
    lines.append("-" * len(hd_hdr))
    for h in range(24):
        h_str = f"{h:02d}"
        ir_h = (h + 3) % 24
        row_cells = []
        for d in DOW_NAMES:
            cell = t_post["hour_x_dow_utc"][h_str][d]
            row_cells.append(f"{cell['win_rate_pct']:>4.1f}%/{cell['pnl']:>7.0f}")
        lines.append(f"{h_str}({ir_h:02d}:30)     " + " ".join(f"{c:>14}" for c in row_cells))
    lines.append("")

    # 8. Month-by-Month Stability Table (with Regime Tags)
    lines.append("-" * 124)
    lines.append("8. MONTH-BY-MONTH STABILITY (Touch @ +2s | Tag: [PRE], [MIX]=regime shift month, [TWAP])")
    lines.append("-" * 124)
    all_months = sorted({ym for sb in data["monthly_breakdown"].values() for ym in sb.keys()})
    for strat in strats.keys():
        lines.append(f"  [{strat}]")
        for ym in all_months:
            mm = data["monthly_breakdown"][strat].get(ym)
            if not mm:
                continue
            tag = "[PRE] " if ym < twap_ym else ("[MIX] " if ym == twap_ym else "[TWAP]")
            lines.append(
                f"    {ym} {tag} : Fills={mm['fills']:>5} | Wins={mm['wins']:>4} | "
                f"WR={mm['win_rate_pct']:>6.2f}% | PnL=${mm['total_pnl']:>9.1f} | MDD=${mm['mdd_usd']:>7.1f}"
            )
    lines.append("")

    # 9. Per-Asset Breakdown (when multiple assets enabled)
    if len(m["assets"]) > 1:
        lines.append("-" * 124)
        lines.append("9. PER-ASSET BREAKDOWN (Touch @ +2s: Full 6m & Post-TWAP)")
        lines.append("-" * 124)
        for asset, s_map in data["per_asset_summary"].items():
            lines.append(f"  Asset: {asset.upper()}")
            for strat, pair in s_map.items():
                sf, sp = pair["full"], pair["post_twap"]
                lines.append(
                    f"    {strat:<28} FULL: Fil={sf['fills']:>5} WR={sf['win_rate_pct']:>5.2f}% Mo=${sf['monthly_pnl']:>8.1f} | "
                    f"POST-TWAP: Fil={sp['fills']:>5} WR={sp['win_rate_pct']:>5.2f}% Mo=${sp['monthly_pnl']:>8.1f} t={sp['t_stat']:>5.2f}"
                )
        lines.append("")

    # 10. Dual Monte Carlo Simulation (Post-TWAP Primary + Full 6m Reference)
    def append_mc_section(title: str, mc_dict: Dict[str, Any], metric_key: str) -> None:
        lines.append("-" * 124)
        lines.append(title)
        lines.append("-" * 124)
        for strat, mc in mc_dict.items():
            if mc.get("skipped"):
                lines.append(f"  [{strat}] Skipped ({mc.get('reason')})")
                continue
            p = strats[strat][metric_key]
            lines.append(
                f"  [{strat}] Fills/Mo={mc['fills_per_month']} | FullKelly={p['kelly_full_pct']}% | "
                f"QuarterKelly={p['kelly_quarter_pct']}%"
            )
            mc_hdr = (
                f"    {'Start$':>7} {'Ruin%':>7} {'Prof%':>7} {'P5($)':>9} {'Med($)':>9} {'P95($)':>9} | "
                f"{'Hit$1k(m)':>13} {'Hit$5k(m)':>13} {'Hit$10k(m)':>13}"
            )
            lines.append(mc_hdr)
            for b_str, stats in mc["bankrolls"].items():
                t1, t5, t10 = stats["targets"]["1000"], stats["targets"]["5000"], stats["targets"]["10000"]

                def fmt_t(td: Dict[str, Any]) -> str:
                    ms = f"{td['median_months']:.1f}m" if td["median_months"] is not None else "-"
                    return f"{td['prob_pct']:>5.1f}%({ms})"

                lines.append(
                    f"    ${int(b_str):>6} {stats['ruin_prob_pct']:>6.2f}% {stats['profit_prob_pct']:>6.2f}% "
                    f"{stats['p5_final']:>9.1f} {stats['median_final']:>9.1f} {stats['p95_final']:>9.1f} | "
                    f"{fmt_t(t1):>13} {fmt_t(t5):>13} {fmt_t(t10):>13}"
                )
        lines.append("")

    append_mc_section(
        f"10A. MONTE CARLO — CURRENT LIVE REGIME (POST-TWAP >= {m['twap_date']}, 5,000 Paths, 6m Horizon, Touch @ +2s)",
        data["monte_carlo_post_twap"],
        "post_twap_touch_2s",
    )
    append_mc_section(
        "10B. MONTE CARLO — FULL 6-MONTH POOLED DISTRIBUTION (5,000 Paths, 6m Horizon, Touch @ +2s)",
        data["monte_carlo_full"],
        "primary_touch_2s",
    )
    lines.append("=" * 124)
    return "\n".join(lines) + "\n"


def render_github_step_summary(data: Dict[str, Any]) -> str:
    m = data["meta"]
    out = [
        "## Polymarket 5m ($0.01 Maker) — 6-Month Unified Backtest Summary (60s TWAP Regime-Aware)",
        f"- **Window:** `{m['start_date']}` to `{m['end_date']}` (`{m['pre_twap_days']}d` Pre-TWAP / `{m['post_twap_days']}d` Post-TWAP since `{m['twap_date']}`)",
        f"- **Assets:** `{','.join(m['assets'])}` | **Resolved Markets:** `{m['markets_resolved']:,}` (Pre: `{m['markets_resolved_pre_twap']:,}`, Post: `{m['markets_resolved_post_twap']:,}`)",
        "",
        "| Strategy | Full WR% | Full Mo ($) | Pre-TWAP WR% | Pre Mo ($) | **Post-TWAP WR%** | **Post Mo ($)** | Post t-stat | Post-OOS Mo ($) | Post HQ WR% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, b in data["strategies"].items():
        pf = b["primary_touch_2s"]
        pr = b["pre_twap_touch_2s"]
        po = b["post_twap_touch_2s"]
        po_oos = b["post_twap_oos"]
        phq = b["post_twap_heavy_queue_2s"]
        out.append(
            f"| `{name}` | {pf['win_rate_pct']:.2f}% | ${pf['monthly_pnl']:.1f} | "
            f"{pr['win_rate_pct']:.2f}% | ${pr['monthly_pnl']:.1f} | "
            f"**{po['win_rate_pct']:.2f}%** | **${po['monthly_pnl']:.1f}** | "
            f"{po['t_stat']:.2f} | ${po_oos['monthly_pnl']:.1f} | {phq['win_rate_pct']:.2f}% |"
        )
    out.append("\nDownload full `.txt` and `.json` reports from the **Artifacts** section.")
    return "\n".join(out) + "\n"


# ==============================================================================
# CLI Entrypoint
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 6-Month Polymarket 5m Parallel Backtest Pipeline (60s TWAP Regime-Aware)"
    )
    parser.add_argument("--mode", required=True, choices=["shard", "merge"])

    # Shard mode args
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--total-shards", type=int, default=10)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument(
        "--end-date",
        type=str,
        default=(datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d"),
        help="Exclusive UTC end date YYYY-MM-DD (anchored across all shards)",
    )
    parser.add_argument(
        "--twap-date",
        type=str,
        default=DEFAULT_TWAP_REGIME_DATE,
        help="UTC date YYYY-MM-DD when Chainlink 60s TWAP settlement started",
    )
    parser.add_argument("--assets", type=str, default="btc", help="Comma-separated: btc,eth,sol,xrp")
    parser.add_argument("--stake", type=float, default=10.0, help="Base USD stake per side")
    parser.add_argument("--queue-stress", type=float, default=2000.0, help="HeavyQueue shares threshold")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent HTTP requests per shard")
    parser.add_argument("--out", type=str, default="shard_0.json.gz")

    # Merge mode args
    parser.add_argument("--input-dir", type=str, default="./shards")
    parser.add_argument("--out-txt", type=str, default="polymarket_6m_report.txt")
    parser.add_argument("--out-json", type=str, default="polymarket_6m_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "shard":
        asyncio.run(run_shard(args))
    else:
        merge_and_report(args)


if __name__ == "__main__":
    main()
