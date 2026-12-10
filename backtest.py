#!/usr/bin/env python3
import argparse
import bisect
import csv
import gzip
import io
import json
import math
import os
import random
import re
import threading
import time
import zipfile
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests

UTC = timezone.utc
DAY = 86400
DAYS = 180
SLOTS = 288
REGIME = "2026-08-14"
WARM = 608
FEED_LAG, SUBMIT_LAG, CANCEL_LAG = 2, 2, 3
PRE_DECISION = -5
ACTIVATE = PRE_DECISION + SUBMIT_LAG
CHECKS = tuple(range(15, 295, 5))
Q = 1_000_000                         # one unit = one microshare
DOLLAR = Q * 1_000_000                 # integer accounting units per USD
WIN_PAYOUT = 1_000_000                 # per microshare
PREMIUM = 10_000                      # $0.01 per share
LOW, HIGH = Decimal(".0105"), Decimal(".9895")
GAMMA = "https://gamma-api.polymarket.com/events"
TRADES = "https://data-api.polymarket.com/v2/trades"
ARCHIVE = "https://data.binance.vision/data/spot/daily/klines"
KLINES = "https://data-api.binance.vision/api/v3/klines"
ASSETS = ("btc", "eth", "sol", "xrp")
WN = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
NAMES = (
    "raw_hold", "quiet_1m", "wide_1m", "compressed_10m",
    "shock_cooldown", "trend_10m", "fade_1m", "failed_breakout",
    "choppy_neutral", "gap_stop", "persistent_gap", "adverse_acceleration",
    "giveback_flip", "timebox_120", "terminal_proxy", "compression_then_guard",
)
LOCAL = threading.local()
LOCK = threading.Lock()
NEXT = {}
RPS = {
    "gamma-api.polymarket.com": 6.0,
    "data-api.polymarket.com": 8.0,
    "data.binance.vision": 4.0,
    "data-api.binance.vision": 5.0,
}
# Aggregate vector: candles, orders, fills, wins, shares, won shares, cost, PnL.
ZERO = (0,) * 8
REF_USD = 100
MIN_COVERAGE = .98
CAPITALS = (10, 25, 100, 500)
MC_HORIZON, BLOCK, SEED = 180, 7, 20260814


def jd(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def assign_json(path, obj):
    path.write_text(jd(obj) + "\n", encoding="utf-8")


def day_at(cfg, i):
    return date.fromisoformat(cfg["start_utc"]) + timedelta(days=i)


def unix_day(d):
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def finite_decimal(v):
    try:
        p = Decimal(str(v))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"invalid number: {str(v)[:80]}") from exc
    if not p.is_finite():
        raise ValueError("nonfinite number")
    return p


def second(v):
    if isinstance(v, bool) or v is None:
        raise ValueError("missing/invalid timestamp")
    try:
        x = finite_decimal(v)
    except ValueError:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        if d.tzinfo is None:
            raise ValueError("timestamp without timezone")
        return math.floor(d.timestamp())
    while abs(x) >= 100_000_000_000:
        x /= 1000
    return math.floor(x)


def first(obj, *keys):
    for k in keys:
        if obj.get(k) is not None and obj[k] != "":
            return obj[k]
    return None


def pace(host):
    while True:
        with LOCK:
            now = time.monotonic()
            wait = NEXT.get(host, 0.0) - now
            if wait <= 0:
                NEXT[host] = now + 1 / RPS[host]
                return
        time.sleep(wait)


def retry_delay(value):
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return 0.0


def get(url, params=None, allow=()):
    host = urlsplit(url).hostname
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers["User-Agent"] = "public-market-research-backtest/1.0"
    last = ""
    for attempt in range(7):
        pace(host)
        wait = min(60, 1.5 * 2**attempt) + random.random()
        try:
            with LOCAL.session.get(url, params=params, timeout=(10, 55)) as r:
                if r.status_code in allow:
                    return None
                if r.status_code == 200:
                    return r.content
                last = f"HTTP {r.status_code}: {r.text[:240]}"
                if r.status_code != 429 and not 500 <= r.status_code <= 599:
                    raise RuntimeError(f"{url} {params}: {last}")
                wait = max(wait, retry_delay(r.headers.get("Retry-After")))
                if r.status_code == 429:
                    with LOCK:
                        NEXT[host] = max(NEXT.get(host, 0), time.monotonic() + wait)
        except requests.RequestException as exc:
            last = str(exc)
        if attempt != 6:
            time.sleep(wait)
    raise RuntimeError(f"retries exhausted for {url} {params}: {last}")


def get_json(url, params):
    try:
        return json.loads(get(url, params))
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError(f"non-JSON response: {url} {params}") from exc


def as_list(v):
    v = json.loads(v) if isinstance(v, str) else v
    if not isinstance(v, list):
        raise ValueError("expected JSON array")
    return v


def get_market(a, t):
    slug = f"{a}-updown-5m-{t}"
    events = get_json(GAMMA, {"slug": slug})
    if not isinstance(events, list):
        raise RuntimeError(f"Gamma: expected events array for {slug}")
    if not events:
        return None
    exact = [e for e in events if e.get("slug") == slug]
    if len(exact) != 1:
        raise RuntimeError(f"Gamma: expected one exact event for {slug}")
    e = exact[0]
    markets = as_list(e.get("markets"))
    if not markets:
        return None
    exact = [m for m in markets if m.get("slug") == slug]
    if len(exact) == 1:
        m = exact[0]
    elif not exact and len(markets) == 1:
        m = markets[0]
    else:
        raise RuntimeError(f"Gamma: ambiguous market for {slug}")
    return e, m


def trade_page(payload):
    if not isinstance(payload, dict):
        raise RuntimeError("v2 schema: expected object, not legacy array")
    body = payload.get("data", payload)
    rows = body if isinstance(body, list) else (
        first(body, "trades", "items", "results") if isinstance(body, dict) else None
    )
    if rows is None and body is not payload:
        rows = payload.get("trades")
    pagination = payload.get("pagination")
    if pagination is None and isinstance(body, dict):
        pagination = body.get("pagination")
    if not isinstance(rows, list) or not isinstance(pagination, dict):
        raise RuntimeError("v2 schema: missing trade array or pagination object")
    if "next_cursor" not in pagination:
        raise RuntimeError("v2 schema: missing pagination.next_cursor")
    cursor = pagination["next_cursor"]
    if cursor not in (None, "") and not isinstance(cursor, str):
        raise RuntimeError("v2 schema: next_cursor must be a string or null")
    if cursor not in (None, "") and not rows:
        raise RuntimeError("v2 pagination: empty nonterminal page")
    return rows, cursor or None


def inspect_trade(r, cid, token_side, lo, hi, audit):
    audit["trade_rows"] += 1
    claimed = first(r, "condition_id", "conditionId")
    if claimed is not None and str(claimed).lower() != cid.lower():
        raise ValueError("v2 returned a different condition ID")
    s = second(first(r, "timestamp", "trade_timestamp", "created_at", "createdAt"))
    if not lo <= s < hi:
        return None
    audit["in_active_window_prints"] += 1
    p = finite_decimal(r.get("price"))
    if p < 0 or p > 1:
        raise ValueError("trade price outside [0,1]")
    if LOW < p < HIGH:
        return None
    token = first(r, "token_id", "tokenId", "asset_id", "assetId", "asset")
    name = str(r.get("outcome", "")).strip().lower()
    by_name = {"up": 0, "down": 1}.get(name)
    if token is None:
        side = by_name
    else:
        side = token_side.get(str(token))
        if by_name is not None and by_name != side:
            raise ValueError("trade token and outcome disagree")
    if side is None:
        raise ValueError("cannot map qualifying trade to UP/DOWN token")
    qty = int(finite_decimal(r.get("size")) * Q)
    if qty < 0:
        raise ValueError("negative trade size")
    if qty == 0:
        audit["zero_or_sub_microshare"] += 1
        return None
    if p >= HIGH:
        side, p = 1 - side, 1 - p
        audit["complement_candidates"] += 1
    else:
        audit["direct_candidates"] += 1
    if s < lo - ACTIVATE:
        audit["prestart_candidates"] += 1
    tx = first(r, "transaction_hash", "transactionHash", "txHash", "tx_hash")
    if tx is None:
        audit["candidates_without_tx"] += 1
    key = (str(tx).lower() if tx is not None else "", s, side, p, qty)
    return key, (s, side, qty)


def fetch_trades(cid, token_side, t, limit):
    audit = Counter()
    ev = [[], []]
    seen_cursor, seen_print = set(), set()
    params = {"condition_id": cid, "limit": limit}
    while True:
        rows, nxt = trade_page(get_json(TRADES, params))
        audit["trade_pages"] += 1
        for row in rows:
            try:
                hit = inspect_trade(row, cid, token_side, t + ACTIVATE, t + 300, audit)
            except (ValueError, TypeError, AttributeError) as exc:
                raise RuntimeError(f"v2 trade schema for condition {cid}: {exc}") from exc
            if hit is None:
                continue
            key, (s, side, qty) = hit
            if key in seen_print:
                audit["duplicate_candidates_removed"] += 1
                continue
            seen_print.add(key)
            ev[side].append((s, qty))
            audit["qualifying_prints_kept"] += 1
        if nxt is None:
            return ev, dict(audit)
        if nxt in seen_cursor:
            raise RuntimeError(f"v2 repeated cursor for condition {cid}")
        seen_cursor.add(nxt)
        params["cursor"] = nxt


TEXT_60 = re.compile(r"\b(?:60[\s\-–]*(?:seconds?|s)|(?:one|1)[\s\-–]+minute)\b", re.I)
TEXT_AVG = re.compile(r"\b(?:twap|averag\w*|mean)\b", re.I)


def market_record(a, t, limit):
    r = {"a": a, "t": t, "status": "missing_gamma"}
    found = get_market(a, t)
    if found is None:
        return r
    e, m = found
    cid = str(m.get("conditionId") or "")
    if not re.fullmatch(r"0x[0-9a-fA-F]{64}", cid):
        raise RuntimeError(f"Gamma conditionId is invalid for {a}/{t}")
    r["cid"] = cid.lower()
    text = " ".join(
        dict.fromkeys(str(o.get("description") or "").strip() for o in (m, e))
    ).strip()
    mention = bool("chainlink" in text.lower() and TEXT_60.search(text) and TEXT_AVG.search(text))
    r["rule"] = [mention, text[:1600]]
    r["status"] = "not_final"
    if str(m.get("closed")).lower() != "true":
        return r
    resolution = str(m.get("umaResolutionStatus") or "").strip().lower()
    if resolution and resolution not in {"resolved", "settled", "finalized"}:
        r["status"] = "nonfinal_resolution_status"
        return r
    try:
        names = [str(x).strip().lower() for x in as_list(m.get("outcomes"))]
        tokens = [str(x) for x in as_list(m.get("clobTokenIds"))]
        prices = [finite_decimal(x) for x in as_list(m.get("outcomePrices"))]
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Gamma outcome schema for {a}/{t}: {exc}") from exc
    if sorted(names) != ["down", "up"] or len(tokens) != 2 or len(set(tokens)) != 2:
        raise RuntimeError(f"Gamma unexpected UP/DOWN token mapping for {a}/{t}")
    if len(prices) != 2 or sorted(prices) != [0, 1]:
        r["status"] = "nonbinary_final_prices"
        return r
    r["winner"] = 0 if names[prices.index(1)] == "up" else 1
    sides = {tok: (0 if name == "up" else 1) for tok, name in zip(tokens, names)}
    r["ev"], r["audit"] = fetch_trades(cid, sides, t, limit)
    r["status"] = "ok" if r["audit"].get("trade_rows", 0) else "empty_trade_feed"
    return r


def consume_spot(rows, values, start, diag, lo=0, hi=DAY):
    for row in rows:
        if not row or str(row[0]).strip().lower() in {"open_time", "opentime"}:
            continue
        s, close_s = second(row[0]), second(row[6])
        i = s - start
        if not lo <= i < hi or close_s != s:
            raise ValueError("unexpected Binance 1s timestamp or requested range")
        p = float(row[4])
        if not math.isfinite(p) or p <= 0:
            raise ValueError("invalid Binance close")
        old = values[i]
        if math.isfinite(old):
            if old != p:
                raise ValueError("conflicting duplicate Binance bar")
            diag["duplicates"] += 1
        values[i] = p


def spot_file(a, d, out, warmup=False):
    symbol = a.upper() + "USDT"
    name = f"{symbol}-1s-{d}"
    start = unix_day(d)
    values = array("d", [math.nan]) * DAY
    diag = {"asset": a, "date": str(d), "warmup_only": warmup, "duplicates": 0}
    need_lo = DAY - WARM if warmup else 0
    try:
        blob = get(f"{ARCHIVE}/{symbol}/1s/{name}.zip", allow=(404, 410))
        if blob is None:
            raise ValueError("archive unavailable")
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            files = [p for p in z.namelist() if p.endswith(".csv")]
            if len(files) != 1:
                raise ValueError("unexpected Binance archive contents")
            with z.open(files[0]) as f:
                consume_spot(csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig")),
                             values, start, diag)
        if not any(map(math.isfinite, values[need_lo:])):
            raise ValueError("archive contains no rows for the requested interval")
        diag["source"] = "archive"
    except (ValueError, IndexError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        diag["archive_error"] = str(exc)[:400]
        values = array("d", [math.nan]) * DAY
        diag["duplicates"] = 0
        diag["source"] = "rest"
        errors = []
        for lo in range(need_lo, DAY, 1000):
            hi = min(DAY, lo + 1000)
            try:
                rows = get_json(KLINES, {
                    "symbol": symbol, "interval": "1s", "limit": 1000,
                    "startTime": (start + lo) * 1000,
                    "endTime": (start + hi) * 1000 - 1,
                })
                if not isinstance(rows, list):
                    raise ValueError("REST kline response is not an array")
                consume_spot(rows, values, start, diag, lo, hi)
            except (ValueError, TypeError, RuntimeError, IndexError) as rest_exc:
                values[lo:hi] = array("d", [math.nan]) * (hi - lo)
                errors.append(str(rest_exc)[:300])
                if len(errors) >= 3:
                    diag["rest_aborted_after_three_failed_chunks"] = True
                    break
        if errors:
            diag["rest_errors"] = errors
    diag["missing_seconds"] = sum(not math.isfinite(x) for x in values[need_lo:])
    with gzip.open(out / f"s-{a}-{d}.gz", "wb", compresslevel=3) as f:
        values.tofile(f)
    assign_json(out / f"s-{a}-{d}.json", diag)


def shot(p, q):
    return 10_000 * (p / q - 1)


def order_cuts(p, i, t, post_regime):
    """Absolute effective cancel timestamps, indexed by strategy and side."""
    start, close = t + ACTIVATE, t + 300
    cuts = [[close, close] for _ in NAMES]
    j = i + PRE_DECISION - FEED_LAG - 1
    price = p[j]
    hist1, hist10 = p[j - 60:j + 1], p[j - 600:j + 1]
    r1, r10 = shot(price, hist1[0]), shot(price, hist10[0])
    range1, range10 = shot(max(hist1), min(hist1)), shot(max(hist10), min(hist10))
    moves = [shot(p[k], p[k - 10]) for k in range(j - 50, j + 1, 10)]
    rv = math.sqrt(sum(x * x for x in moves))

    def both(idx, yes):
        if not yes:
            cuts[idx] = [start, start]

    def only(idx, side):
        for s in (0, 1):
            if s != side:
                cuts[idx][s] = start

    both(1, abs(r1) <= 8)
    both(2, range1 >= 12)
    both(3, range10 <= 30)
    both(4, max(map(abs, moves)) <= 9)
    only(5, (0 if r10 > 0 else 1) if abs(r10) >= 12 else None)
    only(6, (1 if r1 > 0 else 0) if abs(r1) >= 8 else None)
    prior = p[j - 60:j - 10]
    upper, lower = max(prior), min(prior)
    down = p[j - 10] > upper and price < upper
    up = p[j - 10] < lower and price > lower
    only(7, 0 if up else 1 if down else None)
    both(8, 5 <= rv <= 25 and abs(r1) <= rv / 2)
    cuts[13] = [t + 120 + CANCEL_LAG] * 2
    both(15, range10 <= 30)

    def cancel(idx, s, d):
        cuts[idx][s] = min(cuts[idx][s], t + d + CANCEL_LAG)

    anchor = p[i - 1]
    persistent, peak = [0, 0], [0.0, 0.0]
    for d in CHECKS:
        k = i + d - FEED_LAG - 1
        gap = shot(p[k], anchor)
        speed = shot(p[k], p[k - 15])
        terminal = gap
        if d >= 245 and post_regime:
            observed = p[i + 240:k + 1]
            terminal = shot((sum(observed) + (60 - len(observed)) * p[k]) / 60, anchor)
        for s, sign in enumerate((1, -1)):
            g = sign * gap
            if g <= -12:
                cancel(9, s, d)
            persistent[s] = persistent[s] + 1 if g <= -6 else 0
            if persistent[s] >= 3:
                cancel(10, s, d)
            adverse = g <= -8 and sign * speed <= -5
            if adverse:
                cancel(11, s, d)
                cancel(15, s, d)
            if peak[s] >= 6 and g <= -6:
                cancel(12, s, d)
            peak[s] = max(peak[s], g)
            if d >= 245 and sign * terminal <= -8:
                cancel(14, s, d)
                cancel(15, s, d)
    return cuts


def prepared(events):
    result = []
    for leg in events:
        times, cum = [], [0]
        for s, qty in sorted(leg):
            times.append(s)
            cum.append(cum[-1] + qty)
        result.append((times, cum))
    return result


def simulate(book, cuts, start, stake, queue):
    orders = sum(end > start for end in cuts)
    touch, stress = [], []
    for end, (times, cum) in zip(cuts, book):
        n = bisect.bisect_left(times, end) if end > start else 0
        touch.append(stake if n else 0)
        stress.append(min(stake, max(0, cum[n] - queue)))
    return (*touch, *stress, orders)


def load_spot(path):
    with gzip.open(path, "rb") as f:
        a = array("d")
        a.frombytes(f.read())
    if len(a) != DAY:
        raise RuntimeError(f"spot artifact has wrong length: {path}")
    return a


def evaluate_day(task):
    cfg, idx, here, prev = task
    d = day_at(cfg, idx)
    t0 = unix_day(d)
    a_data = {}
    for a in cfg["assets"]:
        p = load_spot(prev / f"s-{a}-{d - timedelta(days=1)}.gz")[-WARM:]
        p.extend(load_spot(here / f"s-{a}-{d}.gz"))
        a_data[a] = (p, [i for i, v in enumerate(p) if not math.isfinite(v)])
    records = []
    with gzip.open(here / f"m-{d}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["status"] == "ok":
                t, a = r["t"], r["a"]
                i = WARM + t - t0
                p, missing = a_data[a]
                k = bisect.bisect_left(missing, i - WARM)
                last = i + CHECKS[-1] - FEED_LAG - 1
                common = k == len(missing) or missing[k] > last
                book = prepared(r.pop("ev"))
                cuts = (order_cuts(p, i, t, str(d) >= REGIME) if common
                        else [[t + 300, t + 300]])
                r["sim"] = [simulate(book, c, t + ACTIVATE, cfg["shares"] * Q,
                                     cfg["queue_shares"] * Q) for c in cuts]
                r["common"] = common
            else:
                r.pop("ev", None)
            records.append(r)
    keys = [(r["t"], r["a"]) for r in records]
    expected = [(t0 + 300 * k, a) for k in range(SLOTS) for a in cfg["assets"]]
    if keys != expected:
        raise RuntimeError(f"missing, extra, or misordered market rows for {d}")
    return records


def add(v, w):
    for i, x in enumerate(w):
        v[i] += x
    return v


def usd(x):
    return round(x / DOLLAR, 8)


def div(n, d):
    return n / d if d else None


def show_stats(v):
    n, orders, fills, wins, q, qw, cost, pnl = v
    return {
        "candles": n, "orders": orders, "filled_sides": fills, "wins": wins,
        "losses": fills - wins, "winrate": div(wins, fills), "shares": q / Q,
        "share_weighted_winrate": div(qw, q), "cost_usd": usd(cost),
        "roi": div(pnl, cost), "net_usd": usd(pnl),
    }


def hac(daily):
    x = {d["idx"]: d["v"][-1] / DOLLAR for d in daily if d["v"][0]}
    n = len(x)
    if n < 2:
        return None
    mu = sum(x.values()) / n
    z = {i: v - mu for i, v in x.items()}
    var = sum(v * v for v in z.values()) / n
    lag = min(BLOCK, n - 1)
    for k in range(1, lag + 1):
        cov = sum(v * z[i - k] for i, v in z.items() if i - k in z) / n
        var += 2 * (1 - k / (lag + 1)) * cov
    return mu / math.sqrt(var / n) if var > 0 else None


def summarize(daily, expected_per_day):
    v = list(ZERO)
    equity = high = REF_USD * DOLLAR
    dd, pct, run, longest = 0, 0.0, 0, 0
    for d in daily:
        add(v, d["v"])
        for net, req, outcomes in d["steps"]:
            equity += net
            high = max(high, equity)
            dd = max(dd, high - equity)
            pct = max(pct, (high - equity) / high)
            for win in outcomes:
                run = 0 if win else run + 1
                longest = max(longest, run)
    z = show_stats(v)
    n = len(daily)
    scheduled = n * expected_per_day
    z.update(
        scheduled_asset_windows=scheduled,
        covered_fraction=div(v[0], scheduled),
        scheduled_days=n,
        days_with_observations=sum(bool(d["v"][0]) for d in daily),
        net_per_30d_usd=round(usd(v[-1]) * 30 / n, 8) if n and v[0] else None,
        mdd_usd=usd(dd) if v[0] else None,
        mdd_fraction_ref_100usd=pct if v[0] else None,
        longest_losing_filled_side_streak=longest if v[0] else None,
        t_stat_daily_hac_lag_up_to_7=hac(daily),
    )
    return z


def build_calendar(zones):
    result = {}
    for z, values in zones.items():
        out = result[z] = {"all": {}, "train": {}, "oos": {}, "local_months": {}}
        for (period, label), v in sorted(values.items()):
            target = (out[period] if period in {"all", "train", "oos"}
                      else out["local_months"].setdefault(period, {}))
            target[label] = show_stats(v)
    return result


def quantile_days(x):
    if not x:
        return None
    x = sorted(x)
    return {f"p{p:02}": x[math.ceil(len(x) * p / 100) - 1] for p in (10, 50, 90)}


def monte_carlo(oos, expected_per_day, paths):
    usable = []
    for d in oos:
        if d["v"][0] / expected_per_day < MIN_COVERAGE:
            usable.append(None)
            continue
        prefix = need = floor = 0
        for net, req, outcomes in d["steps"]:
            need = max(need, req - prefix)
            prefix += net
            floor = min(floor, prefix)
        usable.append((need, prefix, floor, d["steps"]))
    blocks = [usable[i:i + BLOCK] for i in range(len(usable) - BLOCK + 1)
              if all(x is not None for x in usable[i:i + BLOCK])]
    result = {
        "source": "OOS only; contiguous seven-day blocks, sampled with replacement",
        "horizon_days": MC_HORIZON, "requested_paths": paths, "seed": SEED,
        "usable_days": sum(x is not None for x in usable),
        "eligible_blocks": len(blocks), "min_asset_window_coverage_per_day": MIN_COVERAGE,
        "by_initial_usd": {},
    }
    if not blocks:
        result["not_run_reason"] = "No contiguous seven-day OOS block meets coverage"
        return result
    for initial in CAPITALS:
        rng = random.Random(SEED)
        zero = ruin = 0
        targets = {"double_balance": 2 * initial * DOLLAR,
                   "balance_1000": 1000 * DOLLAR}
        hits = {label: [] for label in targets}
        for _ in range(paths):
            cash, elapsed, dead, went_zero = initial * DOLLAR, 0, False, False
            reached = set()
            while elapsed < MC_HORIZON and not dead:
                for need, net, floor, steps in blocks[rng.randrange(len(blocks))]:
                    if elapsed >= MC_HORIZON:
                        break
                    elapsed += 1
                    if cash >= need and cash + floor > 0:
                        cash += net
                    else:
                        for delta, reserve, outcomes in steps:
                            if cash < reserve:
                                dead = True
                                break
                            cash += delta
                            if cash == 0:
                                went_zero = dead = True
                                break
                    if dead:
                        break
                    for label, amount in targets.items():
                        if label not in reached and cash >= amount:
                            reached.add(label)
                            hits[label].append(elapsed)
            zero += went_zero
            ruin += dead
        result["by_initial_usd"][str(initial)] = {
            "paths": paths, "p_realized_balance_zero": zero / paths,
            "p_zero_or_insufficient_reserve": ruin / paths,
            "targets": {
                k: {"p_hit_at_day_close": len(hit) / paths,
                    "hit_days_conditional_on_success": quantile_days(hit)}
                for k, hit in hits.items()
            },
        }
    return result


def strategy_report(data, cfg, sid, model, raw=False):
    px = PREMIUM + cfg["maker_fee_bps"]
    per_day = SLOTS * len(cfg["assets"])
    zones = {z: defaultdict(lambda: list(ZERO)) for z in ("UTC", "Iran")}
    daily = []
    per_asset = defaultdict(lambda: list(ZERO))
    for idx, rows in enumerate(data):
        dt = day_at(cfg, idx)
        split = "train" if idx < DAYS // 2 else "oos"
        v, steps = list(ZERO), []
        last_t, net, reserve, outcomes = None, 0, 0, []
        for r in rows:
            if r["status"] != "ok" or (not raw and not r["common"]):
                continue
            t = r["t"]
            if t != last_t:
                if last_t is not None:
                    steps.append((net, reserve, outcomes))
                last_t, net, reserve, outcomes = t, 0, 0, []
            sim = r["sim"][sid]
            qu, qd = sim[model * 2:model * 2 + 2]
            orders = sim[-1]
            q = qu + qd
            qw = (qu, qd)[r["winner"]]
            cost = q * px
            gain = qw * WIN_PAYOUT - cost
            row_v = (1, orders, int(qu > 0) + int(qd > 0), int(qw > 0), q, qw, cost, gain)
            add(v, row_v)
            add(per_asset[r["a"]], row_v)
            net += gain
            reserve += orders * cfg["shares"] * Q * px
            outcomes.extend(s == r["winner"] for s, qty in enumerate((qu, qd)) if qty)
            for z, off in (("UTC", 0), ("Iran", 12600)):
                day_shift, sod = divmod(t - unix_day(dt) + off, DAY)
                local = dt + timedelta(days=day_shift)
                hour, wd = f"{sod // 3600:02}", WN[local.weekday()]
                for label in (f"hour:{hour}", f"weekday:{wd}", f"weekday_hour:{wd}@{hour}"):
                    for period in ("all", split, local.isoformat()[:7]):
                        add(zones[z][(period, label)], row_v)
        if last_t is not None:
            steps.append((net, reserve, outcomes))
        daily.append({"idx": idx, "date": str(dt), "v": v, "steps": steps})
    train, oos = daily[:DAYS // 2], daily[DAYS // 2:]
    segments = {"all": daily, "train": train, "oos": oos}
    for label, ds in list(segments.items()):
        for side, post in (("pre", False), ("post", True)):
            segments[f"{label}_{side}"] = [d for d in ds if (d["date"] >= REGIME) == post]
    months = defaultdict(list)
    for d in daily:
        months[d["date"][:7]].append(d)
    return {
        "segments": {k: summarize(ds, per_day) for k, ds in segments.items()},
        "monthly_utc": {m: summarize(ds, per_day) for m, ds in months.items()},
        "assets": {a: show_stats(v) for a, v in per_asset.items()},
        "calendar": build_calendar(zones),
        "monte_carlo": monte_carlo(oos, per_day, cfg["mc_paths"]),
    }


def load_plan():
    c = json.loads(os.environ["PLAN"])
    if c["days"] != DAYS or day_at(c, DAYS).isoformat() != c["end_utc"]:
        raise ValueError("invalid plan date bounds")
    return c


def env_int(name, default, lo, hi):
    x = int(os.environ.get(name) or default)
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return x


def plan():
    today = datetime.now(UTC).date()
    end = date.fromisoformat(os.environ.get("END_UTC") or str(today))
    if end > today:
        raise ValueError("END_UTC is exclusive and may not be in the future")
    assets = list(dict.fromkeys(x.strip().lower()
                                for x in (os.getenv("ASSETS") or "btc").split(",")))
    if "btc" not in assets or any(x not in ASSETS for x in assets):
        raise ValueError("use btc, optionally with eth,sol,xrp")
    start = end - timedelta(days=DAYS)
    cfg = {
        "start_utc": str(start), "end_utc": str(end), "days": DAYS,
        "oos_start_utc": str(start + timedelta(days=DAYS // 2)), "assets": assets,
        "shards": env_int("SHARDS", 10, 1, 60),
        "shares": env_int("SHARES", 100, 1, 100_000),
        "queue_shares": env_int("QUEUE_SHARES", 500, 1, 1_000_000),
        "maker_fee_bps": env_int("MAKER_FEE_BPS", 0, 0, 10_000),
        "page_limit": env_int("TRADE_PAGE_LIMIT", 100, 1, 1000),
        "mc_paths": env_int("MC_PATHS", 1000, 100, 10_000),
    }
    print(jd(cfg), flush=True)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"plan={jd(cfg)}\n")
            f.write(f"matrix={jd({'index': list(range(cfg['shards']))})}\n")


def bounds(cfg, idx):
    n = cfg["shards"]
    if not 0 <= idx < n:
        raise ValueError("invalid shard index")
    return DAYS * idx // n, DAYS * (idx + 1) // n


def shard(idx, out):
    cfg = load_plan()
    lo, hi = bounds(cfg, idx)
    out.mkdir(parents=True, exist_ok=False)
    if idx == 0:
        for a in cfg["assets"]:
            spot_file(a, day_at(cfg, -1), out, warmup=True)
    pool = ThreadPoolExecutor(max_workers=12)
    try:
        for i in range(lo, hi):
            d = day_at(cfg, i)
            spot_jobs = [pool.submit(spot_file, a, d, out) for a in cfg["assets"]]
            t0 = unix_day(d)
            jobs = [pool.submit(market_record, a, t0 + k * 300, cfg["page_limit"])
                    for k in range(SLOTS) for a in cfg["assets"]]
            counts = Counter()
            with gzip.open(out / f"m-{d}.jsonl.gz", "wt", encoding="utf-8",
                           compresslevel=3) as f:
                for job in jobs:
                    r = job.result()
                    counts[r["status"]] += 1
                    f.write(jd(r) + "\n")
            for job in spot_jobs:
                job.result()
            print(f"{d} shard={idx} {dict(counts)}", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    assign_json(out / "manifest.json", {"index": idx, "lo": lo, "hi": hi, "plan": cfg})


def quality(data, spot):
    counts, monthly, audit = Counter(), defaultdict(Counter), Counter()
    regimes, samples = Counter(), {}
    cids = set()
    for rows in data:
        for r in rows:
            dt = datetime.fromtimestamp(r["t"], UTC).date().isoformat()
            state = r["status"]
            if state == "ok":
                state = "common" if r["common"] else "raw_only_missing_spot"
            counts[state] += 1
            monthly[f"{dt[:7]}/{r['a']}"][state] += 1
            audit.update(r.get("audit", {}))
            cid = r.get("cid")
            if cid:
                if cid in cids:
                    raise RuntimeError(f"duplicate condition ID across scheduled windows: {cid}")
                cids.add(cid)
            if "rule" in r:
                match, text = r["rule"]
                key = "/".join(("post" if dt >= REGIME else "pre",
                                "keyword_match" if match else "not_detected"))
                regimes[key] += 1
                if text:
                    entry = {"slug": f"{r['a']}-updown-5m-{r['t']}", "text": text}
                    samples.setdefault(key, {"first": entry})["last"] = entry
    return {
        "coverage_counts": dict(counts), "coverage_by_utc_month_asset": monthly,
        "trade_cleaning_counts": dict(audit), "spot_daily": spot,
        "rule_text_counts_by_declared_regime": dict(regimes), "rule_text_samples": samples,
    }


METHOD = {
    "sources": {"gamma": GAMMA, "trades": TRADES, "binance_archive": ARCHIVE, "binance_rest": KLINES},
    "declared_regime_date_utc": REGIME,
    "regime_verification": "Text keyword match is an audit aid, not confirmation of rule or effective date.",
    "settlement": "Gamma closed, 1/0 final outcomePrices, no explicit nonfinal resolution status; no Binance-derived payouts.",
    "feed_lag_seconds_after_bar_close": FEED_LAG,
    "decision_seconds_relative_to_open": PRE_DECISION,
    "submit_lag_seconds": SUBMIT_LAG, "cancel_lag_seconds": CANCEL_LAG,
    "active_interval": "[open-3s, effective cancellation or market-window end); includes pre-open prints.",
    "fill": "Price-only, no aggressor inference. Touch = full size on first eligible print; stress = eligible cumulative size less fixed queue, capped at order size.",
    "dedup": "Hash (or empty), epoch second, canonical target, canonical price, microshare size. Symmetric prints may collapse. Multiple real prints can also collapse; mirrors with differing keys can survive.",
    "price_and_fees": "$0.01 per filled share; maker_fee_bps applied to entry premium only. No rebates, settlement or withdrawal costs modeled.",
    "cohorts": "Raw-all = resolved nonempty trade feed; comparison = same plus uninterrupted Binance feature interval. Missing and empty feeds are excluded, not coded as no-fills.",
    "calendar": "By window start, not fill time. Iran is fixed UTC+03:30; monthly main report uses UTC calendar months.",
    "net_per_30d": "Observed net divided by scheduled segment days times 30; not extrapolated from only observed days.",
    "risk": "Fixed-size, unconstrained balance for backtest; realized equity MDD after simultaneous market settlements, reference $100 for fraction. Losing filled sides ordered by settlement window, configured asset order, UP then DOWN. No mark-to-market.",
    "hac": "Daily observed booked PnL; zero-fill observed days included, wholly unobserved days omitted; HAC pairs respect calendar gaps.",
    "monte_carlo_reserve": "Fixed stakes, full order reserve per epoch. Immediate redemption and no reserve overlap between consecutive epochs; no latency estimation for payout. Path stops at zero or inability to fund the next planned order batch. Targets at end of day.",
    "selection": "Touch train only: at least 98% common coverage and 30 filled sides, ranked by net PnL with win rate and ID as tie breakers. OOS rows are descriptive, not re-selection.",
    "limitations": "Public trades do not prove historical order acceptance, maker priority, execution, or full retention. Gamma metadata is an as-of-download snapshot.",
}


def usd_text(v):
    return "NA" if v is None else f"{v:,.2f}"


def pct_text(v):
    return "NA" if v is None else f"{100 * v:.2f}%"


def make_txt(r):
    cfg = r["plan"]
    table = [
        "POLYMARKET | 180-day 5-minute market backtest",
        f"UTC [{cfg['start_utc']}, {cfg['end_utc']}); OOS from {cfg['oos_start_utc']}",
        f"Assets={','.join(cfg['assets'])}; shares/side={cfg['shares']}; "
        f"stress queue={cfg['queue_shares']} shares; maker fee={cfg['maker_fee_bps']} bps of premium",
        f"UTC 5-minute slots={DAYS * SLOTS}; asset-windows={DAYS * SLOTS * len(cfg['assets'])}",
        "",
        "COVERAGE: " + jd(r["quality"]["coverage_counts"]),
        "TRADE CLEANING: " + jd(r["quality"]["trade_cleaning_counts"]),
        "RULE TEXT: " + jd(r["quality"]["rule_text_counts_by_declared_regime"]),
        "TRAIN-LOCKED CANDIDATE: " + str(r["train_locked_candidate"]),
        "",
        "COMPARISON ON COMMON COHORT + RAW-ALL CONTROL",
        "Strategy / Model / Period | candles | fills | wins | winrate | ROI | "
        "net USD | USD/30d | MDD USD | losing streak | daily HAC t",
    ]
    series = []
    for name, models in r["comparison"].items():
        for model, item in models.items():
            series.append((name, model, item))
    for model, item in r["raw_all"].items():
        series.append(("raw_all", model, item))
    for name, model, item in series:
        for p in ("all", "train", "oos", "all_pre", "all_post", "oos_pre", "oos_post"):
            s = item["segments"][p]
            table.append(f"{name} / {model} / {p} | {s['candles']} | "
                         f"{s['filled_sides']} | {s['wins']} | {pct_text(s['winrate'])} | "
                         f"{pct_text(s['roi'])} | {usd_text(s['net_usd'])} | "
                         f"{usd_text(s['net_per_30d_usd'])} | {usd_text(s['mdd_usd'])} | "
                         f"{s['longest_losing_filled_side_streak']} | "
                         f"{usd_text(s['t_stat_daily_hac_lag_up_to_7'])}")
    table.extend(["", "MONTHLY UTC | actual net, not 30-day normalization",
                  "Strategy / Model / Month | covered/scheduled | fills | winrate | net USD | MDD USD"])
    for name, model, item in series:
        for m, s in item["monthly_utc"].items():
            table.append(f"{name} / {model} / {m} | {s['candles']}/{s['scheduled_asset_windows']} | "
                         f"{s['filled_sides']} | {pct_text(s['winrate'])} | "
                         f"{usd_text(s['net_usd'])} | {usd_text(s['mdd_usd'])}")
    table.extend(["", "RAW TOUCH TIME MAP | all observed periods"])
    for zone, block in r["raw_all"]["touch"]["calendar"].items():
        table.append(zone + " | bucket | candles | fills | winrate | net USD")
        for key, s in block["all"].items():
            table.append(f"{key} | {s['candles']} | {s['filled_sides']} | "
                         f"{pct_text(s['winrate'])} | {usd_text(s['net_usd'])}")
    table.extend(["", "MONTE CARLO | OOS blocks, 180-day horizon",
                  "Strategy / Model / Initial USD | P(zero) | P(operational ruin) | "
                  "P(2x) / conditional median day | P($1000 balance) / conditional median day"])
    for name, model, item in series:
        mc = item["monte_carlo"]
        if not mc["by_initial_usd"]:
            table.append(f"{name} / {model} | {mc['not_run_reason']}")
        for initial, s in mc["by_initial_usd"].items():
            goals = []
            for k in ("double_balance", "balance_1000"):
                target = s["targets"][k]
                quantiles = target["hit_days_conditional_on_success"]
                goals.append(f"{pct_text(target['p_hit_at_day_close'])} / "
                             f"{quantiles['p50'] if quantiles else 'NA'}")
            table.append(f"{name} / {model} / {initial} | {pct_text(s['p_realized_balance_zero'])} | "
                         f"{pct_text(s['p_zero_or_insufficient_reserve'])} | " + " | ".join(goals))
    table.extend(["", "METHODOLOGY AND LIMITATIONS"])
    table.extend(f"{k}: {v}" for k, v in r["method"].items())
    table.append("report.json also contains all strategy time maps, local-month stability, and rule samples.")
    return "\n".join(table) + "\n"


def merge(root, out):
    cfg = load_plan()
    origins = {}
    spot = []
    for idx in range(cfg["shards"]):
        p = root / f"pm-shard-{idx}"
        m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        lo, hi = bounds(cfg, idx)
        if m != {"index": idx, "lo": lo, "hi": hi, "plan": cfg}:
            raise RuntimeError(f"shard manifest disagrees with plan: {p}")
        for i in range(lo, hi):
            origins[i] = p
        spot.extend(json.loads(f.read_text(encoding="utf-8"))
                    for f in sorted(p.glob("s-*.json")))
    origins[-1] = origins[0]
    tasks = [(cfg, i, origins[i], origins[i - 1]) for i in range(DAYS)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        data = list(pool.map(evaluate_day, tasks, chunksize=2))
    qc = quality(data, spot)
    coverage = qc["coverage_counts"]
    if not coverage.get("common", 0) and not coverage.get("raw_only_missing_spot", 0):
        raise RuntimeError("no resolved markets with nonempty v2 history; coverage=" + jd(coverage))
    raw, compare = {}, {}
    for model_id, model in enumerate(("touch", "heavy_queue")):
        raw[model] = strategy_report(data, cfg, 0, model_id, raw=True)
        for sid, name in enumerate(NAMES):
            compare.setdefault(name, {})[model] = strategy_report(data, cfg, sid, model_id)
            print(f"evaluated {name} {model}", flush=True)
    eligible = []
    baseline = compare["raw_hold"]["touch"]["segments"]["oos"]
    for name, models in compare.items():
        s = models["touch"]["segments"]["train"]
        if name != "raw_hold" and s["covered_fraction"] >= MIN_COVERAGE and s["filled_sides"] >= 30:
            eligible.append((s["net_usd"], s["winrate"], name))
        for item in models.values():
            o = item["segments"]["oos"]
            ref = compare["raw_hold"]["touch" if item is models["touch"] else "heavy_queue"]["segments"]["oos"]
            w, n = o["winrate"], o["net_per_30d_usd"]
            item["oos_vs_matched_baseline"] = {
                "winrate_delta_percentage_points": 100 * (w - ref["winrate"])
                    if w is not None and ref["winrate"] is not None else None,
                "net_per_30d_delta_usd": round(n - ref["net_per_30d_usd"], 8)
                    if n is not None and ref["net_per_30d_usd"] is not None else None,
                "above_5pct_winrate": w > .05 if w is not None else None,
                "above_1000usd_per_30d": n > 1000 if n is not None else None,
                "oos_coverage_at_least_98pct": o["covered_fraction"] >= MIN_COVERAGE,
            }
    selected = max(eligible)[2] if eligible else None
    report = {
        "plan": cfg, "method": METHOD, "quality": qc, "raw_all": raw,
        "comparison": compare, "train_locked_candidate": selected,
        "candidate_oos": compare[selected]["touch"]["segments"]["oos"] if selected else None,
        "matched_baseline_touch_oos": baseline,
    }
    out.mkdir(parents=True, exist_ok=False)
    assign_json(out / "report.json", report)
    (out / "report.txt").write_text(make_txt(report), encoding="utf-8")


def selftest():
    t = 1790000100
    cid = "0x" + "a" * 64
    ts = {"u": 0, "d": 1}
    audit = Counter()
    base = {"timestamp": t, "size": "600", "condition_id": cid, "transactionHash": "0x1"}
    a = inspect_trade({**base, "asset": "u", "price": ".01"}, cid, ts, t - 3, t + 300, audit)
    b = inspect_trade({**base, "asset": "d", "price": ".99"}, cid, ts, t - 3, t + 300, audit)
    assert a == b and a[1] == (t, 0, 600 * Q)
    assert trade_page({"data": [], "pagination": {"next_cursor": None}}) == ([], None)
    assert trade_page({"data": {"trades": [{}]}, "pagination": {"next_cursor": "A"}})[1] == "A"
    try:
        trade_page({"data": [{}], "pagination": {}})
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing cursor must fail")
    book = prepared([[(t, 600 * Q), (t + 3, 25 * Q)], [(t - 2, Q)]])
    assert simulate(book, [t + 3, t + 300], t - 3, 100 * Q, 550 * Q) == (
        100 * Q, 100 * Q, 50 * Q, 0, 2)
    assert simulate(book, [t, t - 3], t - 3, 100 * Q, 550 * Q) == (0, 0, 0, 0, 1)
    p = array("d", [100.0]) * (WARM + 300)
    flat = order_cuts(p, WARM, t, True)
    assert flat[0] == [t + 300] * 2 and flat[13] == [t + 123] * 2
    p[WARM + 12] = 98.0  # first visible at decision +15; effective at +18
    adverse = order_cuts(p, WARM, t, True)
    assert adverse[9] == [t + 18, t + 300]
    p[WARM + 13] = 140.0  # not visible at the +15 decision
    assert order_cuts(p, WARM, t, True)[9][0] == t + 18
    assert second(1_790_000_100_000_000) == t
    print("Self-tests passed")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("selftest")
    sh = sub.add_parser("shard")
    sh.add_argument("--index", type=int, required=True)
    sh.add_argument("--out", type=Path, required=True)
    me = sub.add_parser("merge")
    me.add_argument("--root", type=Path, required=True)
    me.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "plan":
        plan()
    elif args.cmd == "selftest":
        selftest()
    elif args.cmd == "shard":
        shard(args.index, args.out)
    else:
        merge(args.root, args.out)


if __name__ == "__main__":
    main()
