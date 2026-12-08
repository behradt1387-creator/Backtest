#!/usr/bin/env python3
"""
10-Shard Parallel 6-Month Multi-Asset & Multi-Stage Backtest (BTC/ETH/SOL/XRP)
Real Binance 1s ZIP + Real Polymarket Gamma & Data API v2 Trades
Tests Stage 1 ($4.69->$35), Stage 2 ($35->$100), Stage 3 ($100->$220), Stage 4/5 ($220+/$350+ -> $1000/mo)
plus End-to-End Compounding Monte Carlo (10,000 paths, Day-Block Bootstrap).
"""
import argparse
import glob
import io
import json
import math
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

GAMMA_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
BINANCE_ZIP_BASE = "https://data.binance.vision/data/spot/daily/klines"
BINANCE_REST_URL = "https://data-api.binance.vision/api/v3/klines"

IR_TZ = timezone(timedelta(hours=3, minutes=30))

ASSET_TO_SYM = {
    "btc": "BTCUSDT",
    "eth": "ETHUSDT",
    "sol": "SOLUSDT",
    "xrp": "XRPUSDT",
}

STRATEGIES = [
    ("Z_Slow(30m)<=1.8", "z_slow", 1.8),
    ("Z_Live<=2.5",      "z_live", 2.5),
    ("Z_Live<=2.0",      "z_live", 2.0),
]


def norm_ts_sec(val):
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        v = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            v = int(s)
        else:
            try:
                return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
            except Exception:
                return 0
    else:
        return 0
    if v > 10**14:
        return v // 1_000_000
    if v > 10**11:
        return v // 1_000
    return v


def http_get_bytes(url, retries=4, timeout=25):
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            return None
        except Exception:
            time.sleep(0.4 * (2 ** attempt))
    return None


def http_get_json(url, retries=4, timeout=20):
    raw = http_get_bytes(url, retries=retries, timeout=timeout)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def download_binance_1s_day(symbol, day_dt):
    ds = day_dt.strftime("%Y-%m-%d")
    url = f"{BINANCE_ZIP_BASE}/{symbol}/1s/{symbol}-1s-{ds}.zip"
    raw = http_get_bytes(url, retries=3, timeout=30)
    prices = {}
    if raw:
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                name = zf.namelist()[0]
                with zf.open(name) as f:
                    for line in f:
                        parts = line.decode("ascii", errors="ignore").split(",")
                        if len(parts) >= 5:
                            prices[norm_ts_sec(parts[0])] = float(parts[4])
            if len(prices) > 40000:
                return prices
        except Exception:
            prices = {}

    start_s = int(day_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    cur_ms = start_s * 1000
    end_ms = (start_s + 86400) * 1000
    while cur_ms < end_ms:
        q = f"{BINANCE_REST_URL}?symbol={symbol}&interval=1s&startTime={cur_ms}&endTime={end_ms - 1}&limit=1000"
        data = http_get_json(q, retries=3, timeout=20)
        if not data:
            break
        for row in data:
            prices[norm_ts_sec(row[0])] = float(row[4])
        cur_ms = int(data[-1][0]) + 1000
        if len(data) < 1000:
            break
        time.sleep(0.02)
    return prices


def build_asset_triggers(asset, start_win, end_win, t_cancel_sec):
    symbol = ASSET_TO_SYM[asset]
    dt0 = datetime.fromtimestamp(start_win - 3600, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    dt1 = datetime.fromtimestamp(end_win + 300, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    days = []
    cur = dt0
    while cur <= dt1:
        days.append(cur)
        cur += timedelta(days=1)

    all_prices = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(download_binance_1s_day, symbol, d) for d in days]
        for f in as_completed(futs):
            all_prices.update(f.result())

    min_ts = start_win - 3600
    max_ts = end_win + 305

    last_p = None
    for ts in range(min_ts, max_ts + 1):
        p = all_prices.get(ts)
        if p is not None:
            last_p = p
        elif last_p is not None:
            all_prices[ts] = last_p

    ret_q, sum_r, sum_r2 = deque(), 0.0, 0.0
    sigma_1s_map = {}

    ret_1m_q, sum_1m, sum_1m2 = deque(), 0.0, 0.0
    sigma_1m_map = {}
    prev_1m_p = None
    prev_p = None

    for ts in range(min_ts, max_ts + 1):
        p = all_prices.get(ts)
        if p is None:
            continue
        if prev_p is not None and prev_p > 0:
            r = (p - prev_p) / prev_p
            ret_q.append(r)
            sum_r += r
            sum_r2 += r * r
            if len(ret_q) > 240:
                old = ret_q.popleft()
                sum_r -= old
                sum_r2 -= old * old
            if len(ret_q) >= 60:
                n = len(ret_q)
                sigma_1s_map[ts] = math.sqrt(max(1e-16, (sum_r2 / n) - (sum_r / n) ** 2))
        prev_p = p

        if ts % 60 == 0:
            if prev_1m_p is not None and prev_1m_p > 0:
                r1 = (p - prev_1m_p) / prev_1m_p
                ret_1m_q.append(r1)
                sum_1m += r1
                sum_1m2 += r1 * r1
                if len(ret_1m_q) > 30:
                    old1 = ret_1m_q.popleft()
                    sum_1m -= old1
                    sum_1m2 -= old1 * old1
                if len(ret_1m_q) >= 15:
                    n1 = len(ret_1m_q)
                    sigma_1m_map[ts] = math.sqrt(max(1e-14, (sum_1m2 / n1) - (sum_1m / n1) ** 2))
            prev_1m_p = p

    triggers = {}
    for win_ts in range(start_win, end_win + 1, 300):
        open_p = all_prices.get(win_ts)
        close_p = all_prices.get(win_ts + 300)
        if open_p is None or close_p is None or open_p <= 0:
            continue

        t_map = {f"{k}_{thr}": [win_ts + t_cancel_sec, win_ts + t_cancel_sec] for _, k, thr in STRATEGIES}
        cur_sig1m = sigma_1m_map.get((win_ts // 60) * 60, 0.0)

        for dt_sec in range(1, t_cancel_sec + 1):
            ts = win_ts + dt_sec
            p = all_prices.get(ts)
            if p is None:
                continue
            rem_s = max(1, 300 - dt_sec)

            sig1s = sigma_1s_map.get(ts, 0.0)
            z_live = (p - open_p) / (open_p * sig1s * math.sqrt(rem_s)) if sig1s > 0 else 0.0

            if ts % 60 == 0 and ts in sigma_1m_map:
                cur_sig1m = sigma_1m_map[ts]
            z_slow = (p - open_p) / (open_p * cur_sig1m * math.sqrt(rem_s / 60.0)) if cur_sig1m > 0 else 0.0

            for _, kind, thr in STRATEGIES:
                key = f"{kind}_{thr}"
                zv = z_live if kind == "z_live" else z_slow
                if zv <= -thr and t_map[key][0] == win_ts + t_cancel_sec:
                    t_map[key][0] = ts
                if zv >= thr and t_map[key][1] == win_ts + t_cancel_sec:
                    t_map[key][1] = ts

        triggers[win_ts] = {"bin_win": "UP" if close_p >= open_p else "DOWN", "t_map": t_map}
    return triggers


def fetch_poly_candle(asset, win_ts, trig_info):
    slug = f"{asset}-updown-5m-{win_ts}"
    ev = http_get_json(f"{GAMMA_URL}?slug={urllib.parse.quote(slug)}")
    if not ev or not isinstance(ev, list):
        return None
    markets = ev[0].get("markets") or []
    if not markets:
        return None
    mkt = markets[0]
    cond_id = mkt.get("conditionId") or mkt.get("condition_id")
    if not cond_id:
        return None

    outcomes = mkt.get("outcomes", [])
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    prices = mkt.get("outcomePrices", [])
    if isinstance(prices, str):
        prices = json.loads(prices)
    tokens = mkt.get("clobTokenIds", [])
    if isinstance(tokens, str):
        tokens = json.loads(tokens)

    token_to_side = {}
    winner = None
    for idx, name in enumerate(outcomes):
        side = "UP" if "up" in str(name).lower() else "DOWN"
        if idx < len(tokens):
            token_to_side[str(tokens[idx])] = side
        if idx < len(prices):
            try:
                if float(prices[idx]) >= 0.99:
                    winner = side
            except Exception:
                pass

    trades = []
    cursor = None
    for _ in range(15):
        qs = {"condition_id": cond_id, "limit": 500}
        if cursor:
            qs["cursor"] = cursor
        resp = http_get_json(f"{TRADES_V2_URL}?{urllib.parse.urlencode(qs)}")
        if not resp:
            break
        batch = resp.get("data", resp) if isinstance(resp, dict) else resp
        if not isinstance(batch, list) or not batch:
            break
        trades.extend(batch)
        pag = resp.get("pagination") if isinstance(resp, dict) else None
        cursor = pag.get("next_cursor") if isinstance(pag, dict) else None
        if not cursor:
            break

    events_01 = []
    seen = set()
    for t in trades:
        ts = norm_ts_sec(t.get("timestamp") or t.get("match_time") or t.get("created_at"))
        if ts < win_ts - 15 or ts > win_ts + 300:
            continue
        try:
            p = float(t.get("price", 0))
            sz = float(t.get("size", 0))
        except Exception:
            continue
        if sz <= 0 or not (p <= 0.0105 or p >= 0.9895):
            continue

        tok = str(t.get("asset") or t.get("asset_id") or t.get("token_id") or "")
        dedup = (t.get("transaction_hash") or t.get("id") or ts, round(p, 4), round(sz, 4), tok)
        if dedup in seen:
            continue
        seen.add(dedup)

        side = token_to_side.get(tok)
        if not side:
            out_s = str(t.get("outcome") or "").lower()
            side = "UP" if "up" in out_s else ("DOWN" if "down" in out_s else None)
        if not side:
            continue

        target_side = side if p <= 0.0105 else ("DOWN" if side == "UP" else "UP")
        events_01.append((ts, target_side, sz))

    vols = {}
    t_map = trig_info["t_map"]
    for _, kind, thr in STRATEGIES:
        key = f"{kind}_{thr}"
        cu, cd = t_map[key][0] + 2, t_map[key][1] + 2  # +2s realistic cancel latency
        vu = sum(sz for ts, s, sz in events_01 if s == "UP" and ts <= cu)
        vd = sum(sz for ts, s, sz in events_01 if s == "DOWN" and ts <= cd)
        vols[key] = [round(vu, 2), round(vd, 2)]

    return {"a": asset, "ts": win_ts, "w": winner or trig_info["bin_win"], "v": vols}


def run_shard(args):
    assets = [x.strip().lower() for x in args.assets.split(",") if x.strip().lower() in ASSET_TO_SYM]
    total_sec = args.days * 86400
    shard_sec = total_sec // args.total_shards
    s_start = ((args.end_ts - total_sec + args.shard_id * shard_sec) // 300) * 300
    s_end = args.end_ts if args.shard_id == args.total_shards - 1 else (((s_start + shard_sec) // 300) * 300 - 300)

    print(
        f"[Shard {args.shard_id}/{args.total_shards}] Assets={assets} | "
        f"{datetime.fromtimestamp(s_start, tz=timezone.utc).strftime('%Y-%m-%d')} -> "
        f"{datetime.fromtimestamp(s_end, tz=timezone.utc).strftime('%Y-%m-%d')}"
    )

    records = []
    nf_total = 0
    for asset in assets:
        trigs = build_asset_triggers(asset, s_start, s_end, args.t_cancel)
        win_list = sorted(trigs.keys())
        print(f"[Shard {args.shard_id}] {asset.upper()}: fetching {len(win_list)} Polymarket candles...")
        done = nf = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_poly_candle, asset, wt, trigs[wt]): wt for wt in win_list}
            for f in as_completed(futs):
                res = f.result()
                if res is not None:
                    records.append(res)
                else:
                    nf += 1
                done += 1
                if done % 600 == 0:
                    print(f"[Shard {args.shard_id}] {asset.upper()} progress: {done}/{len(win_list)} (NF={nf})")
        nf_total += nf

    records.sort(key=lambda r: (r["ts"], r["a"]))
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"shard_{args.shard_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"shard_id": args.shard_id, "nf": nf_total, "records": records}, f)
    print(f"[Shard {args.shard_id}] Saved {len(records)} asset-candles (NF={nf_total})")


def build_daily_events(records, assets_set, strat_key, min_q, skip_weekend, skip_min25, dead_hours):
    days = {}
    for r in records:
        if r["a"] not in assets_set:
            continue
        dt_utc = datetime.fromtimestamp(r["ts"], tz=timezone.utc)
        dt_ir = dt_utc.astimezone(IR_TZ)
        if skip_weekend and dt_utc.weekday() in (5, 6):
            continue
        if skip_min25 and dt_utc.minute == 25:
            continue
        if dead_hours and dt_ir.hour in dead_hours:
            continue

        day_k = dt_utc.strftime("%Y-%m-%d")
        seq = days.setdefault(day_k, [])
        vu, vd = r["v"].get(strat_key, [0.0, 0.0])
        if vu >= min_q:
            seq.append(r["w"] == "UP")
        if vd >= min_q:
            seq.append(r["w"] == "DOWN")

    return [days[k] for k in sorted(days.keys())]


def sim_stage_mc(daily_seq, start_usd, target_usd, shares, daily_stop, horizon_days=365, sims=10000):
    if not daily_seq:
        return {"hit": 0.0, "bust": 0.0, "med_d": None, "p25_d": None, "p75_d": None, "med_pnl": 0.0, "p10_pnl": 0.0, "p_1k": 0.0, "p95_mdd": 0.0}

    rng = random.Random(2026)
    cost = shares * 0.01
    win_net = shares * 0.99
    min_bal = 2.0 * cost
    n_pool = len(daily_seq)

    hits = busts = 0
    hit_days, final_pnls, mdds = [], [], []

    for _ in range(sims):
        bal = peak = start_usd
        mdd = 0.0
        hit = bust = False
        for d in range(1, horizon_days + 1):
            dpnl = 0.0
            for won in daily_seq[rng.randrange(n_pool)]:
                if bal < min_bal:
                    bust = True
                    break
                if dpnl <= -daily_stop:
                    break
                delta = win_net if won else -cost
                bal += delta
                dpnl += delta
                if bal > peak:
                    peak = bal
                if peak - bal > mdd:
                    mdd = peak - bal
                if target_usd is not None and bal >= target_usd:
                    hit = True
                    hit_days.append(d)
                    break
                if bal < min_bal:
                    bust = True
                    break
            if hit or bust:
                break
        if hit:
            hits += 1
        elif bust:
            busts += 1
        final_pnls.append(bal - start_usd)
        mdds.append(mdd)

    hit_days.sort()
    final_pnls.sort()
    mdds.sort()

    def pct(arr, q):
        return arr[min(len(arr) - 1, int(len(arr) * q))] if arr else 0.0

    return {
        "hit": hits / sims * 100.0,
        "bust": busts / sims * 100.0,
        "med_d": pct(hit_days, 0.50) if hit_days else None,
        "p25_d": pct(hit_days, 0.25) if hit_days else None,
        "p75_d": pct(hit_days, 0.75) if hit_days else None,
        "med_pnl": pct(final_pnls, 0.50),
        "p10_pnl": pct(final_pnls, 0.10),
        "p_1k": sum(1 for x in final_pnls if x >= 1000.0) / sims * 100.0,
        "p95_mdd": pct(mdds, 0.95),
    }


def sim_full_roadmap_mc(day_pools, start_usd=4.69, sims=10000):
    rng = random.Random(2026)
    s1, s2, s3, s4 = day_pools["S1"], day_pools["S2"], day_pools["S3"], day_pools["S4"]
    n_days = min(len(s1), len(s2), len(s3), len(s4))
    if n_days == 0:
        return {}

    reached = {"35": 0, "100": 0, "220": 0, "1000": 0, "bust": 0}
    days_to = {"35": [], "100": [], "220": [], "1000": []}

    for _ in range(sims):
        bal = start_usd
        got35 = got100 = got220 = got1000 = bust = False
        for d in range(1, 366):
            idx = rng.randrange(n_days)
            if bal < 35.0:
                seq, sh, stop = s1[idx], 5, 1.5
            elif bal < 100.0:
                seq, sh, stop = s2[idx], 10, 6.0
            elif bal < 220.0:
                seq, sh, stop = s3[idx], 15, 18.0
            else:
                seq, sh, stop = s4[idx], 25, 35.0

            cost, win_net = sh * 0.01, sh * 0.99
            dpnl = 0.0
            for won in seq:
                if bal < 2 * cost:
                    bust = True
                    break
                if dpnl <= -stop:
                    break
                delta = win_net if won else -cost
                bal += delta
                dpnl += delta
                if not got35 and bal >= 35.0:
                    got35 = True
                    days_to["35"].append(d)
                if not got100 and bal >= 100.0:
                    got100 = True
                    days_to["100"].append(d)
                if not got220 and bal >= 220.0:
                    got220 = True
                    days_to["220"].append(d)
                if not got1000 and bal >= 1000.0:
                    got1000 = True
                    days_to["1000"].append(d)
                    break
            if bust or got1000:
                break
        if bust:
            reached["bust"] += 1
        if got35:
            reached["35"] += 1
        if got100:
            reached["100"] += 1
        if got220:
            reached["220"] += 1
        if got1000:
            reached["1000"] += 1

    out = {"bust_pct": round(reached["bust"] / sims * 100, 1)}
    for k in ("35", "100", "220", "1000"):
        arr = sorted(days_to[k])
        out[k] = {"pct": round(reached[k] / sims * 100, 1), "med_days": arr[len(arr) // 2] if arr else None}
    return out


def run_merge(args):
    files = sorted(glob.glob(os.path.join(args.in_dir, "**", "shard_*.json"), recursive=True))
    if not files:
        raise SystemExit(f"No shard_*.json found in {args.in_dir}")

    dedup = {}
    nf_tot = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        nf_tot += d.get("nf", 0)
        for r in d.get("records", []):
            dedup[(r["a"], r["ts"])] = r

    records = [dedup[k] for k in sorted(dedup.keys(), key=lambda x: (x[1], x[0]))]
    if not records:
        raise SystemExit("Merged records empty!")

    all_ts = sorted({r["ts"] for r in records})
    mid_ts = all_ts[len(all_ts) // 2]
    recs_h2 = [r for r in records if r["ts"] >= mid_ts]
    d_from = datetime.fromtimestamp(all_ts[0], tz=timezone.utc).strftime("%Y-%m-%d")
    d_to = datetime.fromtimestamp(all_ts[-1], tz=timezone.utc).strftime("%Y-%m-%d")
    d_mid = datetime.fromtimestamp(mid_ts, tz=timezone.utc).strftime("%Y-%m-%d")

    dead_ir = {int(x.strip()) for x in args.dead_ir_hours.split(",") if x.strip().isdigit()}
    all4 = {"btc", "eth", "sol", "xrp"}
    btc_only = {"btc"}

    lines = []
    lines.append("=" * 124)
    lines.append("🚀 بک‌تست جامع مراحل افزایش سرمایه (۴ ارز: BTC/ETH/SOL/XRP | دیتای ۱ ثانیه‌ای بایننس + معاملات واقعی V2 پلی‌مارکت)")
    lines.append(f"   • بازه کامل: {d_from} تا {d_to} (تست کور H2 از {d_mid}) | کل کندل-ارز سالم: {len(records):,} | NF: {nf_tot}")
    lines.append("   • معیار اصلی: Touch (خطای صف صفر) + تاخیر کنسل +2s | مقایسه با صف سنگین Q200")
    lines.append("=" * 124)

    summary = {"from": d_from, "to": d_to, "mid": d_mid, "records": len(records), "stages": {}}

    stage_configs = [
        ("S1-A: BTC | 5sh | Z_Slow<=1.8 | 7d/wk",     btc_only, "z_slow_1.8", 4.69, 35.0,  5, 1.5,  False, True,  dead_ir),
        ("S1-B: 4Coins | 5sh | Z_Slow<=1.8 | 7d/wk",  all4,     "z_slow_1.8", 4.69, 35.0,  5, 1.5,  False, True,  dead_ir),
        ("S1-C: 4Coins | 5sh | Z_Live<=2.5 | 7d/wk",  all4,     "z_live_2.5", 4.69, 35.0,  5, 1.5,  False, True,  dead_ir),
        ("S2-A: BTC | 10sh | Z_Slow<=1.8 | 7d/wk",    btc_only, "z_slow_1.8", 35.0, 100.0, 10, 6.0, False, True,  dead_ir),
        ("S2-B: 4Coins | 10sh | Z_Slow<=1.8 | 7d/wk", all4,     "z_slow_1.8", 35.0, 100.0, 10, 6.0, False, True,  dead_ir),
        ("S2-C: 4Coins | 10sh | Z_Live<=2.5 | 24/7",  all4,     "z_live_2.5", 35.0, 100.0, 10, 6.0, False, False, set()),
        ("S3-A: 4Coins | 15sh | Z_Slow<=1.8 | 24/7",  all4,     "z_slow_1.8", 100.0, 220.0, 15, 18.0, False, False, set()),
        ("S3-B: 4Coins | 15sh | Z_Live<=2.5 | 24/7",  all4,     "z_live_2.5", 100.0, 220.0, 15, 18.0, False, False, set()),
    ]

    for q_label, min_q in [("Touch (Q>=1 | Primary)", 1.0), ("Q200 Stress (Q>=200)", 200.0)]:
        lines.append(f"\n=== ۱. ارزیابی پله‌های ۱ تا ۳ — {q_label} (مونت‌کارلو ۱۰,۰۰۰ مسیره روی کل ۶ ماه و تست کور H2) ===")
        lines.append(
            f"{'Stage Config':<42} | {'Regime':<6} | {'Fill/D':>6} | {'WR%':>5} | {'Hit%':>6} | {'Bust%':>5} | {'MedD':>5} | {'IQR':>9} | {'<=23d%':>6}"
        )
        lines.append("-" * 114)

        for name, a_set, skey, s_usd, t_usd, sh, stop, sw, sm25, dh in stage_configs:
            for reg_lbl, recs in [("All6M", records), ("H2OOS", recs_h2)]:
                seq = build_daily_events(recs, a_set, skey, min_q, sw, sm25, dh)
                tot_f = sum(len(x) for x in seq)
                tot_w = sum(sum(1 for w in x if w) for x in seq)
                fpd = tot_f / max(1, len(seq))
                wr = (tot_w / tot_f * 100.0) if tot_f else 0.0
                mc = sim_stage_mc(seq, s_usd, t_usd, sh, stop, horizon_days=180, sims=10000)
                mc23 = sim_stage_mc(seq, s_usd, t_usd, sh, stop, horizon_days=23, sims=10000)
                med_s = f"{mc['med_d']}d" if mc["med_d"] is not None else "N/A"
                iqr_s = f"{mc['p25_d']}-{mc['p75_d']}d" if mc["p25_d"] is not None else "N/A"
                lines.append(
                    f"{name:<42} | {reg_lbl:<6} | {fpd:>6.1f} | {wr:>5.2f} | {mc['hit']:>5.1f}% | {mc['bust']:>4.1f}% | "
                    f"{med_s:>5} | {iqr_s:>9} | {mc23['hit']:>5.1f}%"
                )

    lines.append("\n=== ۲. ارزیابی پله ۴ و ۵ (درآمدزایی ماهانه ۳۰ روزه — هدف >= $1,000/ماه روی تست کور H2 OOS) ===")
    lines.append(
        f"{'Stage 4/5 Config (30d MC on H2 OOS)':<44} | {'Queue':<5} | {'Fill/D':>6} | {'WR%':>5} | {'Bust%':>5} | {'P>=$1k':>6} | {'MedMo$':>8} | {'P10Mo$':>8} | {'P95MDD':>7}"
    )
    lines.append("-" * 116)
    s4_configs = [
        ("S4: $220 | 4Coins | 25sh | Z_Slow<=1.8", all4, "z_slow_1.8", 220.0, 25, 35.0),
        ("S4: $220 | 4Coins | 25sh | Z_Live<=2.5", all4, "z_live_2.5", 220.0, 25, 35.0),
        ("S5: $350 | 4Coins | 40sh | Z_Slow<=1.8", all4, "z_slow_1.8", 350.0, 40, 60.0),
        ("S5: $350 | 4Coins | 40sh | Z_Live<=2.5", all4, "z_live_2.5", 350.0, 40, 60.0),
    ]
    for name, a_set, skey, cap, sh, stop in s4_configs:
        for q_lbl, min_q in [("Touch", 1.0), ("Q200", 200.0)]:
            seq = build_daily_events(recs_h2, a_set, skey, min_q, False, False, set())
            tot_f = sum(len(x) for x in seq)
            tot_w = sum(sum(1 for w in x if w) for x in seq)
            fpd = tot_f / max(1, len(seq))
            wr = (tot_w / tot_f * 100.0) if tot_f else 0.0
            mc30 = sim_stage_mc(seq, cap, None, sh, stop, horizon_days=30, sims=10000)
            lines.append(
                f"{name:<44} | {q_lbl:<5} | {fpd:>6.1f} | {wr:>5.2f} | {mc30['bust']:>4.1f}% | {mc30['p_1k']:>5.1f}% | "
                f"${mc30['med_pnl']:>+7.0f} | ${mc30['p10_pnl']:>+7.0f} | ${mc30['p95_mdd']:>6.0f}"
            )

    lines.append("\n=== ۳. شبیه‌سازی پیوسته کل مسیر رشد سرمایه از $4.69 تا $1,000 (۱۰,۰۰۰ مسیر Touch روی H2 OOS و کل ۶ ماه) ===")
    lines.append(
        f"{'Full Roadmap Plan (Touch)':<42} | {'Regime':<6} | {'Bust%':>5} | {'Hit$35 (Med)':>14} | {'Hit$100 (Med)':>14} | {'Hit$220 (Med)':>14} | {'Hit$1000 (Med)':>14}"
    )
    lines.append("-" * 124)

    for plan_name, s1_assets, skey_s12, skey_s34 in [
        ("Plan A: S1-2 Z_Slow(BTC->4c) -> S3-4 Z_Live2.5", btc_only, "z_slow_1.8", "z_live_2.5"),
        ("Plan B: S1-2 Z_Slow(4Coins)  -> S3-4 Z_Live2.5", all4,     "z_slow_1.8", "z_live_2.5"),
        ("Plan C: All Stages Z_Slow(30m)<=1.8 (4Coins)",   all4,     "z_slow_1.8", "z_slow_1.8"),
    ]:
        for reg_lbl, recs in [("All6M", records), ("H2OOS", recs_h2)]:
            pools = {
                "S1": build_daily_events(recs, s1_assets, skey_s12, 1.0, False, True, dead_ir),
                "S2": build_daily_events(recs, all4,      skey_s12, 1.0, False, True, dead_ir),
                "S3": build_daily_events(recs, all4,      skey_s34, 1.0, False, False, set()),
                "S4": build_daily_events(recs, all4,      skey_s34, 1.0, False, False, set()),
            }
            rm = sim_full_roadmap_mc(pools, start_usd=args.start_usd, sims=10000)
            def fmt(k):
                m = f"{rm[k]['med_days']}d" if rm[k]["med_days"] is not None else "-"
                return f"{rm[k]['pct']:>5.1f}% ({m:>4})"
            lines.append(
                f"{plan_name:<42} | {reg_lbl:<6} | {rm['bust_pct']:>4.1f}% | {fmt('35'):>14} | {fmt('100'):>14} | {fmt('220'):>14} | {fmt('1000'):>14}"
            )
            summary["stages"][f"{plan_name}_{reg_lbl}"] = rm

    report = "\n".join(lines)
    print(report)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "stages_roadmap_backtest_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out_dir, "stages_roadmap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["shard", "merge"], required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--total-shards", type=int, default=10)
    p.add_argument("--days", type=int, default=180)
    p.add_argument("--end-ts", type=int, default=0)
    p.add_argument("--assets", type=str, default="btc,eth,sol,xrp")
    p.add_argument("--t-cancel", type=int, default=238)
    p.add_argument("--start-usd", type=float, default=4.69)
    p.add_argument("--dead-ir-hours", type=str, default="2,12,19,22")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--in-dir", type=str, default="shards_in")
    p.add_argument("--out-dir", type=str, default="out")
    args = p.parse_args()

    if args.end_ts <= 0:
        now = int(datetime.now(timezone.utc).timestamp())
        args.end_ts = ((now - 900) // 300) * 300

    if args.mode == "shard":
        run_shard(args)
    else:
        run_merge(args)


if __name__ == "__main__":
    main()
