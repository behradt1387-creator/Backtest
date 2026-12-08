#!/usr/bin/env python3
"""
10-Shard Parallel 6-Month Hybrid Backtest (Binance 1s + Polymarket Gamma & Data API v2)
Exact simulation of live Poly Shield Bot (BTC 5m | 5sh @ $0.01 | Z_KILL=2.0 | T=238s+2s | DailyStop=-$1.50)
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
BINANCE_ZIP_BASE = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s"
BINANCE_REST_URL = "https://data-api.binance.vision/api/v3/klines"

IR_TZ = timezone(timedelta(hours=3, minutes=30))

STRATEGIES = [
    ("Z_Live<=2.0 (Live Current)", "z_live", 2.0),
    ("Z_Live<=2.5 (Previous)",     "z_live", 2.5),
    ("Z_Live<=1.8 (Tighter)",      "z_live", 1.8),
    ("Z_Live<=1.5 (Ultra-Safe)",   "z_live", 1.5),
    ("Z_Slow(30m)<=1.8 (Top Q200)","z_slow", 1.8),
]


def str2bool(v):
    return str(v).strip().lower() in ("1", "true", "yes", "y")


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
                time.sleep(0.6 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (2 ** attempt))
    return None


def http_get_json(url, retries=4, timeout=20):
    raw = http_get_bytes(url, retries=retries, timeout=timeout)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def download_binance_1s_day(day_dt):
    ds = day_dt.strftime("%Y-%m-%d")
    url = f"{BINANCE_ZIP_BASE}/BTCUSDT-1s-{ds}.zip"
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
                            ts = norm_ts_sec(parts[0])
                            prices[ts] = float(parts[4])
            if len(prices) > 40000:
                return prices, "zip_1s"
        except Exception:
            prices = {}

    start_s = int(day_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    end_s = start_s + 86400
    cur_ms = start_s * 1000
    end_ms = end_s * 1000
    while cur_ms < end_ms:
        q = f"{BINANCE_REST_URL}?symbol=BTCUSDT&interval=1s&startTime={cur_ms}&endTime={end_ms - 1}&limit=1000"
        data = http_get_json(q, retries=3, timeout=20)
        if not data:
            break
        for row in data:
            ts = norm_ts_sec(row[0])
            prices[ts] = float(row[4])
        cur_ms = int(data[-1][0]) + 1000
        if len(data) < 1000:
            break
        time.sleep(0.02)
    return prices, "rest_1s"


def build_binance_triggers(start_win, end_win, t_cancel_sec):
    dt0 = datetime.fromtimestamp(start_win - 3600, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    dt1 = datetime.fromtimestamp(end_win + 300, tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    days = []
    cur = dt0
    while cur <= dt1:
        days.append(cur)
        cur += timedelta(days=1)

    all_prices = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_binance_1s_day, d): d for d in days}
        for f in as_completed(futs):
            p_map, _ = f.result()
            all_prices.update(p_map)

    min_ts = start_win - 3600
    max_ts = end_win + 305

    last_p = None
    for ts in range(min_ts, max_ts + 1):
        p = all_prices.get(ts)
        if p is not None:
            last_p = p
        elif last_p is not None:
            all_prices[ts] = last_p

    ret_q = deque()
    sum_r = 0.0
    sum_r2 = 0.0
    sigma_1s_map = {}

    ret_1m_q = deque()
    sum_1m = 0.0
    sum_1m2 = 0.0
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
                var = max(1e-16, (sum_r2 / n) - (sum_r / n) ** 2)
                sigma_1s_map[ts] = math.sqrt(var)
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
                    var1 = max(1e-14, (sum_1m2 / n1) - (sum_1m / n1) ** 2)
                    sigma_1m_map[ts] = math.sqrt(var1)
            prev_1m_p = p

    triggers = {}
    cov_ok = 0
    total_w = 0

    for win_ts in range(start_win, end_win + 1, 300):
        total_w += 1
        open_p = all_prices.get(win_ts)
        close_p = all_prices.get(win_ts + 300)
        if open_p is None or close_p is None or open_p <= 0:
            continue
        cov_ok += 1

        t_map = {
            f"{kind}_{thr}": [win_ts + t_cancel_sec, win_ts + t_cancel_sec]
            for _, kind, thr in STRATEGIES
        }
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
                z_val = z_live if kind == "z_live" else z_slow
                if z_val <= -thr and t_map[key][0] == win_ts + t_cancel_sec:
                    t_map[key][0] = ts
                if z_val >= thr and t_map[key][1] == win_ts + t_cancel_sec:
                    t_map[key][1] = ts

        triggers[win_ts] = {
            "bin_win": "UP" if close_p >= open_p else "DOWN",
            "t_map": t_map,
        }

    return triggers, cov_ok, total_w


def fetch_poly_candle(win_ts, trig_info):
    slug = f"btc-updown-5m-{win_ts}"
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
    truncated = False
    for page in range(15):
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
        if page == 14:
            truncated = True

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
        cu_base, cd_base = t_map[key]
        for lat in (2, 3):
            cu, cd = cu_base + lat, cd_base + lat
            vu = sum(sz for ts, s, sz in events_01 if s == "UP" and ts <= cu)
            vd = sum(sz for ts, s, sz in events_01 if s == "DOWN" and ts <= cd)
            vols[f"{key}_L{lat}"] = [round(vu, 2), round(vd, 2)]

    return {
        "ts": win_ts,
        "w": winner or trig_info["bin_win"],
        "res": winner is not None,
        "tr": len(trades),
        "trunc": truncated,
        "v": vols,
    }


def run_shard(args):
    dead_hours = {int(x.strip()) for x in args.dead_ir_hours.split(",") if x.strip().isdigit()}
    skip_wknd = str2bool(args.skip_weekend)
    skip_m25 = str2bool(args.skip_min_25)
    skip_dead = str2bool(args.skip_dead_hours)

    total_sec = args.days * 86400
    shard_sec = total_sec // args.total_shards
    s_start = ((args.end_ts - total_sec + args.shard_id * shard_sec) // 300) * 300
    s_end = args.end_ts if args.shard_id == args.total_shards - 1 else (((s_start + shard_sec) // 300) * 300 - 300)

    print(
        f"[Shard {args.shard_id}/{args.total_shards}] "
        f"{datetime.fromtimestamp(s_start, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} -> "
        f"{datetime.fromtimestamp(s_end, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC"
    )

    triggers, cov_ok, total_w = build_binance_triggers(s_start, s_end, args.t_cancel)
    print(f"[Shard {args.shard_id}] Binance 1s coverage: {cov_ok}/{total_w} ({cov_ok/max(1,total_w)*100:.1f}%)")

    active_wins = []
    skipped = {"weekend": 0, "min_25": 0, "dead_hour": 0}
    for wt in sorted(triggers.keys()):
        dt_utc = datetime.fromtimestamp(wt, tz=timezone.utc)
        dt_ir = dt_utc.astimezone(IR_TZ)
        if skip_wknd and dt_utc.weekday() in (5, 6):
            skipped["weekend"] += 1
            continue
        if skip_m25 and dt_utc.minute == 25:
            skipped["min_25"] += 1
            continue
        if skip_dead and dt_ir.hour in dead_hours:
            skipped["dead_hour"] += 1
            continue
        active_wins.append(wt)

    print(f"[Shard {args.shard_id}] Fetching {len(active_wins)} active Polymarket candles (skipped={skipped})...")

    records = []
    not_found = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_poly_candle, wt, triggers[wt]): wt for wt in active_wins}
        done = 0
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                records.append(res)
            else:
                not_found += 1
            done += 1
            if done % 300 == 0:
                print(f"[Shard {args.shard_id}] Progress: {done}/{len(active_wins)} (NF={not_found})")

    records.sort(key=lambda r: r["ts"])
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"shard_{args.shard_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "shard_id": args.shard_id,
                "s_start": s_start,
                "s_end": s_end,
                "cov_ok": cov_ok,
                "total_w": total_w,
                "skipped": skipped,
                "not_found": not_found,
                "records": records,
            },
            f,
        )
    print(f"[Shard {args.shard_id}] Saved {len(records)} candles -> {out_path} (NF={not_found})")


def evaluate_series(records, key_lat, min_q, shares, max_daily_loss):
    cost = shares * 0.01
    win_net = shares * 0.99

    daily_pnl = {}
    daily_fills = {}
    monthly = {}
    fills = wins = stops = 0
    equity = peak = mdd = 0.0

    for r in records:
        dt_utc = datetime.fromtimestamp(r["ts"], tz=timezone.utc)
        day_k = dt_utc.strftime("%Y-%m-%d")
        mo_k = dt_utc.strftime("%Y-%m")
        daily_fills.setdefault(day_k, [])
        m_st = monthly.setdefault(mo_k, {"days": set(), "fills": 0, "wins": 0, "pnl": 0.0, "stops": 0})
        m_st["days"].add(day_k)

        if daily_pnl.get(day_k, 0.0) <= -max_daily_loss:
            continue

        vu, vd = r["v"].get(key_lat, [0.0, 0.0])
        for side, vol in (("UP", vu), ("DOWN", vd)):
            if vol >= min_q:
                if daily_pnl.get(day_k, 0.0) <= -max_daily_loss:
                    break
                won = (side == r["w"])
                pnl = win_net if won else -cost
                fills += 1
                if won:
                    wins += 1
                daily_fills[day_k].append(won)
                m_st["fills"] += 1
                if won:
                    m_st["wins"] += 1
                m_st["pnl"] += pnl

                prev_d = daily_pnl.get(day_k, 0.0)
                daily_pnl[day_k] = prev_d + pnl
                if prev_d > -max_daily_loss and daily_pnl[day_k] <= -max_daily_loss:
                    stops += 1
                    m_st["stops"] += 1

                equity += pnl
                if equity > peak:
                    peak = equity
                if peak - equity > mdd:
                    mdd = peak - equity

    n_days = max(1, len(daily_fills))
    wr = (wins / fills) if fills else 0.0
    fpd = fills / n_days
    roi = ((wr - 0.01) / 0.01 * 100.0) if fills else 0.0
    t_stat = ((wr - 0.01) / (math.sqrt(max(1e-12, wr * (1.0 - wr))) / math.sqrt(fills))) if fills > 1 else 0.0

    return {
        "days": n_days,
        "fills": fills,
        "fpd": fpd,
        "wins": wins,
        "wr": wr,
        "roi": roi,
        "pnl": equity,
        "mdd": mdd,
        "stops": stops,
        "t_stat": t_stat,
        "monthly": monthly,
        "daily_seq": list(daily_fills.values()),
    }


def run_bootstrap_mc(daily_seq, start_usd, target_usd, shares, max_daily_loss, skip_weekend=True, sims=10000):
    if not daily_seq:
        return {"hit": 0.0, "bust": 0.0, "med_d": None, "p25_d": None, "p75_d": None, "p30": 0.0, "p60": 0.0}

    rng = random.Random(2026)
    cost = shares * 0.01
    win_net = shares * 0.99
    min_bal = 2.0 * cost
    n_pool = len(daily_seq)

    hits = busts = 0
    hit_days = []

    for _ in range(sims):
        bal = start_usd
        cd = 0
        hit = bust = False
        while cd < 365:
            dow = cd % 7
            cd += 1
            if skip_weekend and dow in (5, 6):
                continue
            dpnl = 0.0
            for won in daily_seq[rng.randrange(n_pool)]:
                if bal < min_bal:
                    bust = True
                    break
                if dpnl <= -max_daily_loss:
                    break
                if won:
                    bal += win_net
                    dpnl += win_net
                else:
                    bal -= cost
                    dpnl -= cost
                if bal >= target_usd:
                    hit = True
                    break
                if bal < min_bal:
                    bust = True
                    break
            if hit or bust:
                break
        if hit:
            hits += 1
            hit_days.append(cd)
        elif bust:
            busts += 1

    hit_days.sort()
    def pct(arr, q):
        return arr[min(len(arr) - 1, int(len(arr) * q))] if arr else None

    return {
        "hit": hits / sims * 100.0,
        "bust": busts / sims * 100.0,
        "med_d": pct(hit_days, 0.50),
        "p25_d": pct(hit_days, 0.25),
        "p75_d": pct(hit_days, 0.75),
        "p30": sum(1 for d in hit_days if d <= 30) / sims * 100.0,
        "p60": sum(1 for d in hit_days if d <= 60) / sims * 100.0,
    }


def run_merge(args):
    files = sorted(glob.glob(os.path.join(args.in_dir, "**", "shard_*.json"), recursive=True))
    if not files:
        raise SystemExit(f"No shard_*.json files found in {args.in_dir}")

    skip_wknd = str2bool(args.skip_weekend)
    all_recs = {}
    cov_ok = total_w = not_found = 0
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        cov_ok += d.get("cov_ok", 0)
        total_w += d.get("total_w", 0)
        not_found += d.get("not_found", 0)
        for r in d.get("records", []):
            all_recs[r["ts"]] = r

    records = [all_recs[k] for k in sorted(all_recs.keys())]
    if not records:
        raise SystemExit("Merged dataset is empty!")

    trunc_cnt = sum(1 for r in records if r.get("trunc"))
    d_from = datetime.fromtimestamp(records[0]["ts"], tz=timezone.utc).strftime("%Y-%m-%d")
    d_to = datetime.fromtimestamp(records[-1]["ts"], tz=timezone.utc).strftime("%Y-%m-%d")
    mid_idx = len(records) // 2
    recs_h1, recs_h2 = records[:mid_idx], records[mid_idx:]

    live_key = f"z_live_{args.z_kill}"
    if not any(f"{k}_{t}" == live_key for _, k, t in STRATEGIES):
        live_key = "z_live_2.0"

    lines = []
    lines.append("=" * 122)
    lines.append("🚀 بک‌تست موازی ۱۰-سروره ۶ ماهه (دیتای واقعی ۱ ثانیه‌ای بایننس + معاملات واقعی V2 پلی‌مارکت)")
    lines.append(
        f"   • بازه کامل: {d_from} تا {d_to} | کندل فعال سالم: {len(records):,} | NF: {not_found} | Trunc: {trunc_cnt} ({trunc_cnt/len(records)*100:.2f}%)"
    )
    lines.append(
        f"   • پوشش ۱ ثانیه‌ای بایننس: {cov_ok:,}/{total_w:,} ({cov_ok/max(1,total_w)*100:.2f}%) | "
        f"تنظیم لایو: BTC | {args.shares}sh @ $0.01 | Z_KILL={args.z_kill} | T_CANCEL={args.t_cancel}s | Stop=-${args.daily_loss:.2f}"
    )
    lines.append(
        f"   • مونت‌کارلو: ${args.start_usd:.2f} -> ${args.target_usd:.2f} | فیلترها: Weekend={args.skip_weekend}, Min25={args.skip_min_25}, DeadIR={args.dead_ir_hours}"
    )
    lines.append("=" * 122)

    lines.append(f"\n=== ۱. عملکرد تنظیمات زنده فعلی ({live_key}) در مدل‌های مختلف صف و تاخیر (کل ۶ ماه vs ۳ ماه سخت اخیر H2) ===")
    lines.append(
        f"{'Queue / Latency Model':<28} | {'Fill/D':>6} | {'WR_6M%':>6} | {'WR_H1%':>6} | {'WR_H2%':>6} | "
        f"{'ROI_6M%':>7} | {'PnL_6M$':>8} | {'PnL_H2$':>8} | {'MDD$':>6} | {'Stops':>5} | {'t_6M':>5}"
    )
    lines.append("-" * 122)

    summary_json = {"from": d_from, "to": d_to, "candles": len(records), "live_models": {}, "comparison_q200": {}}
    mc_targets = []
    for m_label, min_q, lat in [
        ("Touch (Q>=1)    | Lat +2s", 1.0, 2),
        ("Queue 50 (Q>=50)| Lat +2s", 50.0, 2),
        ("Queue 200 (Real)| Lat +2s", 200.0, 2),
        ("Touch (Q>=1)    | Lat +3s", 1.0, 3),
        ("Queue 200 (Real)| Lat +3s", 200.0, 3),
    ]:
        kl = f"{live_key}_L{lat}"
        e_all = evaluate_series(records, kl, min_q, args.shares, args.daily_loss)
        e_h1 = evaluate_series(recs_h1, kl, min_q, args.shares, args.daily_loss)
        e_h2 = evaluate_series(recs_h2, kl, min_q, args.shares, args.daily_loss)
        lines.append(
            f"{m_label:<28} | {e_all['fpd']:>6.1f} | {e_all['wr']*100:>6.2f} | {e_h1['wr']*100:>6.2f} | "
            f"{e_h2['wr']*100:>6.2f} | {e_all['roi']:>+7.1f} | ${e_all['pnl']:>+7.2f} | ${e_h2['pnl']:>+7.2f} | "
            f"{e_all['mdd']:>6.2f} | {e_all['stops']:>5} | {e_all['t_stat']:>+5.2f}"
        )
        mc_targets.append((m_label, e_all, e_h2))
        summary_json["live_models"][m_label] = {
            "wr_6m": round(e_all["wr"] * 100, 2),
            "wr_h2": round(e_h2["wr"] * 100, 2),
            "fpd": round(e_all["fpd"], 1),
            "pnl_6m": round(e_all["pnl"], 2),
            "pnl_h2": round(e_h2["pnl"], 2),
            "mdd": round(e_all["mdd"], 2),
        }

    lines.append("\n=== ۲. مقایسه مستقیم سپرها روی دیتای یکسان ۶ ماهه (صف واقعی Q>=200 | تاخیر +2s | ۵ سهم) ===")
    lines.append(
        f"{'Shield Strategy (Q200 | +2s)':<30} | {'Fill/D':>6} | {'WR_6M%':>6} | {'WR_H1%':>6} | {'WR_H2%':>6} | "
        f"{'ROI_6M%':>7} | {'PnL_6M$':>8} | {'PnL_H2$':>8} | {'MDD$':>6} | {'t_6M':>5}"
    )
    lines.append("-" * 116)
    for s_name, kind, thr in STRATEGIES:
        kl = f"{kind}_{thr}_L2"
        e_all = evaluate_series(records, kl, 200.0, args.shares, args.daily_loss)
        e_h1 = evaluate_series(recs_h1, kl, 200.0, args.shares, args.daily_loss)
        e_h2 = evaluate_series(recs_h2, kl, 200.0, args.shares, args.daily_loss)
        lines.append(
            f"{s_name:<30} | {e_all['fpd']:>6.1f} | {e_all['wr']*100:>6.2f} | {e_h1['wr']*100:>6.2f} | "
            f"{e_h2['wr']*100:>6.2f} | {e_all['roi']:>+7.1f} | ${e_all['pnl']:>+7.2f} | ${e_h2['pnl']:>+7.2f} | "
            f"{e_all['mdd']:>6.2f} | {e_all['t_stat']:>+5.2f}"
        )
        summary_json["comparison_q200"][s_name] = {
            "fpd": round(e_all["fpd"], 1),
            "wr_6m": round(e_all["wr"] * 100, 2),
            "wr_h2": round(e_h2["wr"] * 100, 2),
            "pnl_6m": round(e_all["pnl"], 2),
            "pnl_h2": round(e_h2["pnl"], 2),
            "mdd": round(e_all["mdd"], 2),
        }

    e_touch = evaluate_series(records, f"{live_key}_L2", 1.0, args.shares, args.daily_loss)
    e_q200 = evaluate_series(records, f"{live_key}_L2", 200.0, args.shares, args.daily_loss)
    lines.append(f"\n=== ۳. کارنامه ماه‌به‌ماه تنظیمات زنده فعلی ({live_key} | ۵ سهم | Stop=-${args.daily_loss:.2f}) ===")
    lines.append(
        f"{'Month':<8} | {'Days':>4} | {'Touch_F':>7} | {'Touch_WR%':>9} | {'Touch_PnL':>9} | "
        f"{'Q200_F':>6} | {'Q200_WR%':>8} | {'Q200_PnL':>9} | {'Q200_Stops':>10}"
    )
    lines.append("-" * 92)
    for mo in sorted(set(e_touch["monthly"].keys()) | set(e_q200["monthly"].keys())):
        mt = e_touch["monthly"].get(mo, {"days": set(), "fills": 0, "wins": 0, "pnl": 0.0, "stops": 0})
        mq = e_q200["monthly"].get(mo, {"days": set(), "fills": 0, "wins": 0, "pnl": 0.0, "stops": 0})
        twr = (mt["wins"] / mt["fills"] * 100.0) if mt["fills"] else 0.0
        qwr = (mq["wins"] / mq["fills"] * 100.0) if mq["fills"] else 0.0
        lines.append(
            f"{mo:<8} | {len(mt['days']):>4} | {mt['fills']:>7} | {twr:>8.2f}% | ${mt['pnl']:>+8.2f} | "
            f"{mq['fills']:>6} | {qwr:>7.2f}% | ${mq['pnl']:>+8.2f} | {mq['stops']:>10}"
        )

    lines.append(
        f"\n=== ۴. شبیه‌سازی مونت‌کارلو ۱۰,۰۰۰ مسیره (نمونه‌گیری واقعی روزبه‌روز) از ${args.start_usd:.2f} تا ${args.target_usd:.2f} ==="
    )
    lines.append(
        f"{'Scenario (Regime & Queue)':<42} | {'Hit$35%':>7} | {'Bust%':>6} | {'MedDays':>7} | {'IQR(25-75%)':>11} | {'<=30d%':>6} | {'<=60d%':>6}"
    )
    lines.append("-" * 105)

    mc_summary = {}
    for m_label, e_all, e_h2 in mc_targets[:3]:
        for reg_name, seq in [("All 6M", e_all["daily_seq"]), ("Hard 3M H2", e_h2["daily_seq"])]:
            mc = run_bootstrap_mc(seq, args.start_usd, args.target_usd, args.shares, args.daily_loss, skip_wknd, sims=10000)
            tag = f"{m_label.split('|')[0].strip()} [{reg_name}]"
            iqr_s = f"{mc['p25_d']}-{mc['p75_d']}d" if mc["p25_d"] is not None else "N/A"
            med_s = f"{mc['med_d']}d" if mc["med_d"] is not None else "N/A"
            lines.append(
                f"{tag:<42} | {mc['hit']:>6.1f}% | {mc['bust']:>5.1f}% | {med_s:>7} | {iqr_s:>11} | {mc['p30']:>5.1f}% | {mc['p60']:>5.1f}%"
            )
            mc_summary[tag] = mc

    summary_json["monte_carlo_to_target"] = mc_summary
    report = "\n".join(lines)
    print(report)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "live_6m_backtest_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out_dir, "live_6m_backtest_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["shard", "merge"], required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--total-shards", type=int, default=10)
    p.add_argument("--days", type=int, default=180)
    p.add_argument("--end-ts", type=int, default=0)
    p.add_argument("--shares", type=int, default=5)
    p.add_argument("--z-kill", type=float, default=2.0)
    p.add_argument("--t-cancel", type=int, default=238)
    p.add_argument("--daily-loss", type=float, default=1.5)
    p.add_argument("--start-usd", type=float, default=4.69)
    p.add_argument("--target-usd", type=float, default=35.0)
    p.add_argument("--skip-weekend", type=str, default="true")
    p.add_argument("--skip-min-25", type=str, default="true")
    p.add_argument("--skip-dead-hours", type=str, default="true")
    p.add_argument("--dead-ir-hours", type=str, default="2,12,19,22")
    p.add_argument("--workers", type=int, default=6)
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
