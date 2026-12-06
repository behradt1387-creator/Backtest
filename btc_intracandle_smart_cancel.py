import os
import csv
import glob
import json
import time
import math
import random
import asyncio
import argparse
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

GAMMA_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"

CONCURRENCY = 8
MAX_PAGES = 10
CANCEL_LATENCY_SEC = 2  # تاخیر واقعی ارسال دستور کنسل روی سرور (+2 ثانیه)
SNAP_SECS = [180, 210, 240, 255, 270, 280, 285, 290]

TZ_IR = timezone(timedelta(hours=3, minutes=30))
BEST4_SLOTS = [(30, 150), (210, 330), (450, 570), (930, 1050)]
DEAD_IR_HOURS = {2, 12, 19, 22}  # 02:30, 12:30, 19:30, 22:30

CSV_FIELDS = [
    "ts", "winner_idx", "trades_cnt", "truncated",
    "t_up_1c", "t_dn_1c",
    "t_up_1c_q200", "t_dn_1c_q200",
    "vol_up_1c", "vol_dn_1c",
    "both_2c",
] + [f"p_up_{s}" for s in SNAP_SECS]


def safe_json_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            res = json.loads(val)
            return res if isinstance(res, list) else []
        except Exception:
            return []
    return []


def parse_ts(val) -> int:
    if val is None or val == "":
        return 0
    if isinstance(val, (int, float)):
        v = int(val)
        return v // 1000 if v > 10_000_000_000 else v
    s = str(val).strip()
    if s.isdigit():
        v = int(s)
        return v // 1000 if v > 10_000_000_000 else v
    try:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    except Exception:
        return 0


async def fetch_json(session, url, params, retries=4):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status == 200:
                    return await resp.json()
                if resp.status == 429:
                    await asyncio.sleep(0.9 * (attempt + 1) + random.uniform(0.15, 0.5))
                    continue
                if resp.status in (400, 404):
                    return None
        except Exception:
            await asyncio.sleep(0.45 * (attempt + 1))
    return None


async def fetch_single_candle(session: aiohttp.ClientSession, ts: int):
    ev = await fetch_json(session, GAMMA_URL, {"slug": f"btc-updown-5m-{ts}"}, retries=3)
    if not isinstance(ev, list) or not ev or not ev[0].get("markets"):
        return None
    m = ev[0]["markets"][0]
    if not m.get("closed", False):
        return None

    cid = m.get("conditionId")
    t_ids = safe_json_list(m.get("clobTokenIds"))
    outs = safe_json_list(m.get("outcomes"))
    prices = safe_json_list(m.get("outcomePrices"))
    if not cid or len(t_ids) != 2 or len(prices) != 2 or len(outs) != 2:
        return None

    up_idx = 0 if str(outs[0]).upper() in ("UP", "YES") else 1
    dn_idx = 1 - up_idx
    up_tid = str(t_ids[up_idx])
    dn_tid = str(t_ids[dn_idx])

    try:
        p_up_f = float(prices[up_idx])
        p_dn_f = float(prices[dn_idx])
    except Exception:
        return None

    if p_up_f > 0.9:
        winner_idx = 0
    elif p_dn_f > 0.9:
        winner_idx = 1
    else:
        return None

    async def pull(taker_only: str):
        pts = []
        cursor = None
        trunc = 0
        for page in range(MAX_PAGES):
            params = {"condition": cid, "limit": 1000, "taker_only": taker_only}
            if cursor:
                params["cursor"] = cursor
            js = await fetch_json(session, TRADES_V2_URL, params, retries=3)
            if not js:
                break
            rows = js.get("data", []) if isinstance(js, dict) else js
            if not isinstance(rows, list) or not rows:
                break
            for t in rows:
                t_ts = parse_ts(t.get("timestamp") or t.get("match_time") or t.get("created_at"))
                if t_ts <= 0 or t_ts < ts - 2 or t_ts > ts + 306:
                    continue
                try:
                    p = float(t.get("price", 0.0))
                    sz = float(t.get("size") or t.get("shares") or t.get("amount") or 0.0)
                except Exception:
                    continue
                if sz <= 0 or p <= 0 or p >= 1.0:
                    continue
                oc = str(t.get("outcome") or "").upper()
                tid = str(t.get("token_id") or t.get("asset") or "")
                if oc in ("UP", "YES") or tid == up_tid:
                    up_p = p
                elif oc in ("DOWN", "NO") or tid == dn_tid:
                    up_p = 1.0 - p
                else:
                    up_p = p
                up_p = min(0.999, max(0.001, up_p))
                sec = max(0, min(300, t_ts - ts))
                pts.append((sec, up_p, sz))

            pag = js.get("pagination", {}) if isinstance(js, dict) else {}
            cursor = pag.get("next_cursor")
            if not cursor or not pag.get("has_more"):
                break
            if page == MAX_PAGES - 1:
                trunc = 1
        return pts, trunc

    pts, trunc = await pull("true")
    if not pts:
        pts, trunc = await pull("false")
        pts = [(s, up_p, sz / 2.0) for s, up_p, sz in pts]
    if not pts:
        return None

    pts.sort(key=lambda x: x[0])

    t_up_1c = 999
    t_dn_1c = 999
    t_up_q200 = 999
    t_dn_q200 = 999
    vol_up_1c = 0.0
    vol_dn_1c = 0.0
    hit_up_2c = False
    hit_dn_2c = False

    snaps = {s: "" for s in SNAP_SECS}
    snap_idx = 0
    last_up_p = None

    for sec, up_p, sz in pts:
        while snap_idx < len(SNAP_SECS) and sec > SNAP_SECS[snap_idx]:
            if last_up_p is not None:
                snaps[SNAP_SECS[snap_idx]] = round(last_up_p, 3)
            snap_idx += 1

        last_up_p = up_p
        dn_p = 1.0 - up_p

        if up_p <= 0.0205 and sz >= 5.0:
            hit_up_2c = True
        if dn_p <= 0.0205 and sz >= 5.0:
            hit_dn_2c = True

        if up_p <= 0.0105:
            vol_up_1c += sz
            if t_up_1c == 999 and vol_up_1c >= 5.0:
                t_up_1c = sec
            if t_up_q200 == 999 and vol_up_1c >= 200.0:
                t_up_q200 = sec

        if dn_p <= 0.0105:
            vol_dn_1c += sz
            if t_dn_1c == 999 and vol_dn_1c >= 5.0:
                t_dn_1c = sec
            if t_dn_q200 == 999 and vol_dn_1c >= 200.0:
                t_dn_q200 = sec

    while snap_idx < len(SNAP_SECS):
        if last_up_p is not None:
            snaps[SNAP_SECS[snap_idx]] = round(last_up_p, 3)
        snap_idx += 1

    row = {
        "ts": ts,
        "winner_idx": winner_idx,
        "trades_cnt": len(pts),
        "truncated": trunc,
        "t_up_1c": t_up_1c,
        "t_dn_1c": t_dn_1c,
        "t_up_1c_q200": t_up_q200,
        "t_dn_1c_q200": t_dn_q200,
        "vol_up_1c": round(vol_up_1c, 1),
        "vol_dn_1c": round(vol_dn_1c, 1),
        "both_2c": 1 if (hit_up_2c and hit_dn_2c) else 0,
    }
    for s in SNAP_SECS:
        row[f"p_up_{s}"] = snaps[s]
    return row


async def run_fetch(days: int, chunk_id: int, total_chunks: int):
    out_csv = f"ic_chunk_{chunk_id}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    now_ts = int(time.time())
    end_ts = ((now_ts // 300) - 2) * 300
    start_ts = end_ts - days * 86400
    all_ts = list(range(start_ts, end_ts + 1, 300))
    my_ts = [t for i, t in enumerate(all_ts) if i % total_chunks == chunk_id]
    print(f"[Chunk {chunk_id}/{total_chunks-1}] کندل‌ها: {len(my_ts)}", flush=True)

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 4, ssl=False)
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0
    ok_cnt = 0
    t0 = time.time()

    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        async def worker(t_val: int):
            nonlocal done, ok_cnt
            async with sem:
                res = await fetch_single_candle(session, t_val)
            done += 1
            if res is not None:
                ok_cnt += 1
            if done % 150 == 0 or done == len(my_ts):
                rate = done / max(1.0, time.time() - t0)
                print(f"  [Chunk {chunk_id}] {done}/{len(my_ts)} | سالم: {ok_cnt} | {rate:.2f} c/s", flush=True)
            return res

        for i in range(0, len(my_ts), 80):
            batch = await asyncio.gather(*(worker(t) for t in my_ts[i : i + 80]))
            rows = [r for r in batch if r is not None]
            if rows:
                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerows(rows)


async def fetch_binance_1m(start_ts: int, end_ts: int) -> pd.DataFrame:
    """دانلود کندل‌های ۱ دقیقه‌ای بایننس برای کل ۶ ماه (~260 درخواست، حدود ۱۵ ثانیه)"""
    endpoints = [
        ("https://data-api.binance.vision/api/v3/klines", "BTCUSDT"),
        ("https://api.binance.us/api/v3/klines", "BTCUSDT"),
        ("https://api.binance.com/api/v3/klines", "BTCUSDT"),
    ]
    step_ms = 60_000
    chunk_span = 1000 * step_ms
    starts = list(range(start_ts * 1000, end_ts * 1000 + 1, chunk_span))

    connector = aiohttp.TCPConnector(limit=12, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        chosen_url, chosen_sym = None, None
        for url, sym in endpoints:
            test = await fetch_json(session, url, {"symbol": sym, "interval": "1m", "limit": 2}, retries=2)
            if isinstance(test, list) and test:
                chosen_url, chosen_sym = url, sym
                print(f"[Binance 1m] متصل شد: {url} ({len(starts)} بخش)", flush=True)
                break
        if not chosen_url:
            return pd.DataFrame()

        sem = asyncio.Semaphore(8)
        rows = []

        async def grab(s_ms: int):
            e_ms = min(s_ms + chunk_span - step_ms, end_ts * 1000)
            async with sem:
                data = await fetch_json(
                    session, chosen_url,
                    {"symbol": chosen_sym, "interval": "1m", "startTime": s_ms, "endTime": e_ms, "limit": 1000},
                    retries=5,
                )
                if isinstance(data, list):
                    for k in data:
                        rows.append((int(k[0]) // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4])))

        await asyncio.gather(*(grab(s) for s in starts))

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows, columns=["m_ts", "open", "high", "low", "close"])
        .drop_duplicates("m_ts")
        .sort_values("m_ts")
        .reset_index(drop=True)
    )


def enrich_with_binance(df: pd.DataFrame, b1m: pd.DataFrame) -> pd.DataFrame:
    if b1m.empty:
        for c in ["ret_180", "ret_240", "abs_ret_180", "abs_ret_240", "z_180", "z_240", "streak_green_3"]:
            df[c] = np.nan
        return df

    b1m = b1m.copy()
    b1m["ret1m"] = b1m["close"].pct_change() * 100.0
    # نوسان واقعی ۱ دقیقه‌ای در ۳۰ دقیقه قبل از شروع کندل (کاملاً بدون نگاه به آینده)
    b1m["sigma_1m"] = b1m["ret1m"].shift(1).rolling(30, min_periods=15).std()

    open_map = b1m.set_index("m_ts")["open"]
    close_map = b1m.set_index("m_ts")["close"]
    sig_map = b1m.set_index("m_ts")["sigma_1m"]

    ts = df["ts"]
    btc_open = ts.map(open_map)
    btc_180 = (ts + 120).map(close_map)  # پایان دقیقه ۳ (T-120s)
    btc_240 = (ts + 180).map(close_map)  # پایان دقیقه ۴ (T-60s)
    sig_1m = ts.map(sig_map)

    df["ret_180"] = (btc_180 - btc_open) / btc_open * 100.0
    df["ret_240"] = (btc_240 - btc_open) / btc_open * 100.0
    df["abs_ret_180"] = df["ret_180"].abs()
    df["abs_ret_240"] = df["ret_240"].abs()
    # Black-Scholes Z-Score = |distance| / (sigma_1m * sqrt(remaining_minutes))
    df["z_180"] = df["abs_ret_180"] / (sig_1m * math.sqrt(2.0)).replace(0, np.nan)
    df["z_240"] = df["abs_ret_240"] / (sig_1m * 1.0).replace(0, np.nan)

    # ساخت رشته کندل‌های سبز ۵ دقیقه‌ای قبلی (برای قانون حذف DOWN بعد از ۳ کندل سبز)
    b5 = b1m.copy()
    b5["ts5"] = (b5["m_ts"] // 300) * 300
    g5 = b5.groupby("ts5", as_index=False).agg(o=("open", "first"), c=("close", "last")).sort_values("ts5")
    up5 = (g5["c"] > g5["o"]).astype(int).values
    streak = np.zeros(len(g5), dtype=np.int32)
    cur = 0
    for i in range(1, len(g5)):
        cur = (cur + 1) if up5[i - 1] == 1 else 0
        streak[i] = cur
    g5["green_streak"] = streak
    df["streak_green_3"] = (df["ts"].map(g5.set_index("ts5")["green_streak"]).fillna(0) >= 3).astype(int)
    return df


def compute_fills_and_pnl(df: pd.DataFrame, rule: dict, queue_mode: str = "touch", shares: float = 5.0):
    """محاسبه دقیق پر شدن هر سمت و سود/ضرر کندل‌به‌کندل با اعمال تاخیر کنسل +2s"""
    t_up = df["t_up_1c"].values if queue_mode == "touch" else df["t_up_1c_q200"].values
    t_dn = df["t_dn_1c"].values if queue_mode == "touch" else df["t_dn_1c_q200"].values
    w = df["winner_idx"].values
    n = len(df)

    # ماسک فیلتر قبل از کندل (اگر وجود داشته باشد)
    base_mask = np.ones(n, dtype=bool)
    if rule.get("filter") == "best4":
        base_mask &= df["in_best4"].values
    elif rule.get("filter") == "pruned":
        base_mask &= df["prune_ok"].values
    elif rule.get("filter") == "best4_pruned":
        base_mask &= df["in_best4"].values & df["prune_ok"].values

    allow_up = base_mask.copy()
    allow_dn = base_mask.copy()
    if rule.get("drop_dn_pump", False):
        allow_dn &= (df["streak_green_3"].values == 0)

    rtype = rule["type"]
    if rtype == "passive":
        f_up = allow_up & (t_up <= 300)
        f_dn = allow_dn & (t_dn <= 300)
    elif rtype == "time":
        t_eff = min(300, rule["t_cut"] + CANCEL_LATENCY_SEC)
        f_up = allow_up & (t_up <= t_eff)
        f_dn = allow_dn & (t_dn <= t_eff)
    elif rtype == "binance_dist":
        t_cut = rule["t_cut"]
        t_eff = min(300, t_cut + CANCEL_LATENCY_SEC)
        col = "abs_ret_240" if t_cut == 240 else "abs_ret_180"
        cond = df[col].values >= rule["thr"]
        cond = np.nan_to_num(cond, nan=False).astype(bool)
        cut_lim = np.where(cond, t_eff, 300)
        f_up = allow_up & (t_up <= cut_lim)
        f_dn = allow_dn & (t_dn <= cut_lim)
    elif rtype == "binance_z":
        t_cut = rule["t_cut"]
        t_eff = min(300, t_cut + CANCEL_LATENCY_SEC)
        col = "z_240" if t_cut == 240 else "z_180"
        cond = df[col].values >= rule["thr"]
        cond = np.nan_to_num(cond, nan=False).astype(bool)
        cut_lim = np.where(cond, t_eff, 300)
        f_up = allow_up & (t_up <= cut_lim)
        f_dn = allow_dn & (t_dn <= cut_lim)
    elif rtype == "poly_side_le":
        # کنسل تک‌سمتی: اگر قیمت زنده همان سمت در T_cut به زیر p_max سقوط کرده، آن سمت را کنسل کن
        t_cut = rule["t_cut"]
        t_eff = min(300, t_cut + CANCEL_LATENCY_SEC)
        p_up = pd.to_numeric(df[f"p_up_{t_cut}"], errors="coerce").values
        p_dn = 1.0 - p_up
        c_up = np.isfinite(p_up) & (p_up <= rule["p_max"])
        c_dn = np.isfinite(p_dn) & (p_dn <= rule["p_max"])
        f_up = allow_up & (t_up <= np.where(c_up, t_eff, 300))
        f_dn = allow_dn & (t_dn <= np.where(c_dn, t_eff, 300))
    elif rtype == "combo_z_and_time":
        # ترکیب ۲ مرحله‌ای: کنسل شرطی در T-60s با Z-Score + کنسل قطعی در T-20s/T-15s
        t_eff1 = 240 + CANCEL_LATENCY_SEC
        t_eff2 = min(300, rule["t_cut2"] + CANCEL_LATENCY_SEC)
        cond_z = np.nan_to_num(df["z_240"].values >= rule["z_thr"], nan=False).astype(bool)
        cut_lim = np.where(cond_z, t_eff1, t_eff2)
        f_up = allow_up & (t_up <= cut_lim)
        f_dn = allow_dn & (t_dn <= cut_lim)
    else:
        raise ValueError(rtype)

    active = f_up | f_dn
    win = (f_up & (w == 0)) | (f_dn & (w == 1))
    cost = (f_up.astype(np.float64) + f_dn.astype(np.float64)) * 0.01 * shares
    payout = ((f_up & (w == 0)).astype(np.float64) + (f_dn & (w == 1)).astype(np.float64)) * shares
    pnl = payout - cost
    return active, win, cost, pnl


def summarize_slice(pnl: np.ndarray, cost: np.ndarray, active: np.ndarray, win: np.ndarray, ts: np.ndarray):
    n_act = int(active.sum())
    days = max(1.0, (int(ts[-1]) - int(ts[0])) / 86400.0) if len(ts) > 1 else 1.0
    if n_act == 0:
        return {
            "fill_day": 0.0, "wr": 0.0, "roi": 0.0, "mo": 0.0, "wk": 0.0,
            "mdd": 0.0, "max_ls": 0, "t_stat": 0.0, "cost_mo": 0.0, "wins": 0,
        }
    tot_pnl = float(pnl.sum())
    tot_cost = float(cost.sum())
    wr = float(win.sum() / n_act * 100.0)
    roi = float(tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0
    mo = tot_pnl / days * 30.0
    wk = tot_pnl / days * 7.0
    cost_mo = tot_cost / days * 30.0

    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum))

    max_ls = cur_ls = 0
    for val in pnl[active]:
        if val < 0:
            cur_ls += 1
            if cur_ls > max_ls:
                max_ls = cur_ls
        else:
            cur_ls = 0

    act_p = pnl[active]
    std = float(np.std(act_p, ddof=1)) if n_act > 1 else 0.0
    t_st = float(np.mean(act_p) / (std / math.sqrt(n_act))) if std > 0 else 0.0

    return {
        "fill_day": n_act / days,
        "wr": wr,
        "roi": roi,
        "mo": mo,
        "wk": wk,
        "mdd": mdd,
        "max_ls": max_ls,
        "t_stat": t_st,
        "cost_mo": cost_mo,
        "wins": int(win.sum()),
    }


def eval_dual_regime(df: pd.DataFrame, rule: dict, m_best: np.ndarray, m_hard: np.ndarray, base_cost_hard: float, queue_mode: str = "touch", shares: float = 5.0):
    act, win, cost, pnl = compute_fills_and_pnl(df, rule, queue_mode=queue_mode, shares=shares)
    ts = df["ts"].values
    s_b = summarize_slice(pnl[m_best], cost[m_best], act[m_best], win[m_best], ts[m_best])
    s_h = summarize_slice(pnl[m_hard], cost[m_hard], act[m_hard], win[m_hard], ts[m_hard])
    cost_cut = (1.0 - s_h["cost_mo"] / base_cost_hard) * 100.0 if base_cost_hard > 0 else 0.0
    return {
        "Strategy": rule["name"],
        "Fill/D(H)": round(s_h["fill_day"], 1),
        "CostCut%": f"{cost_cut:+.0f}%",
        "WR_Best3M%": round(s_b["wr"], 2),
        "WR_Hard3M%": round(s_h["wr"], 2),
        "ROI_B3M%": round(s_b["roi"], 1),
        "ROI_H3M%": round(s_h["roi"], 1),
        "Mo5sh_B3M": f"${s_b['mo']:+.0f}",
        "Mo5sh_H3M": f"${s_h['mo']:+.0f}",
        "MDD_H3M$": round(s_h["mdd"], 1),
        "MaxLS_H": s_h["max_ls"],
        "t_H3M": round(s_h["t_stat"], 2),
    }, (act, win, cost, pnl)


def monte_carlo_from_899(pnl: np.ndarray, day_ids: np.ndarray, start_usd: float = 8.99, n_sims: int = 5000, horizon_days: int = 60, seed: int = 42):
    """شبیه‌سازی مونت‌کارلو با نمونه‌برداری بلوکیِ روزانه (حفظ خوشه‌های نوسان و باخت واقعی)"""
    rng = np.random.default_rng(seed)
    uniq_days = np.unique(day_ids)
    d_net = []
    d_min = []
    for d in uniq_days:
        p = pnl[day_ids == d]
        if len(p) == 0:
            continue
        c = np.cumsum(p)
        d_net.append(float(c[-1]))
        d_min.append(float(min(0.0, c.min())))
    d_net = np.array(d_net, dtype=np.float64)
    d_min = np.array(d_min, dtype=np.float64)
    n_d = len(d_net)
    if n_d < 5:
        return None

    idx = rng.integers(0, n_d, size=(n_sims, horizon_days))
    eq = np.full(n_sims, start_usd, dtype=np.float64)
    peak = eq.copy()
    max_dd = np.zeros(n_sims, dtype=np.float64)
    busted = np.zeros(n_sims, dtype=bool)
    hit20 = np.zeros(n_sims, dtype=bool)
    hit35 = np.zeros(n_sims, dtype=bool)
    day35 = np.full(n_sims, -1, dtype=np.int32)

    for step in range(horizon_days):
        di = idx[:, step]
        alive = ~busted
        low_eq = eq + d_min[di]
        newly_busted = alive & (low_eq < 0.10)
        busted |= newly_busted
        still = ~busted

        eq[still] += d_net[di[still]]
        peak[still] = np.maximum(peak[still], eq[still])
        dd_now = peak - np.minimum(eq, low_eq)
        max_dd[still] = np.maximum(max_dd[still], dd_now[still])

        hit20 |= still & (eq >= 20.0)
        new35 = still & (~hit35) & (eq >= 35.0)
        day35[new35] = step + 1
        hit35 |= new35

    # توزیع سود هفتگی واقعی (بلوک‌های ۷ روزه)
    wk_idx = rng.integers(0, n_d, size=(n_sims, 7))
    wk_pnls = d_net[wk_idx].sum(axis=1)

    med_d35 = float(np.median(day35[hit35])) if hit35.any() else np.nan
    return {
        "Bust%": round(float(busted.mean() * 100.0), 1),
        "Hit$20%": round(float(hit20.mean() * 100.0), 1),
        "Hit$35%": round(float(hit35.mean() * 100.0), 1),
        "MedDays->$35": round(med_d35, 1) if np.isfinite(med_d35) else -1.0,
        "Med_MDD$": round(float(np.median(max_dd)), 1),
        "P95_MDD$": round(float(np.quantile(max_dd, 0.95)), 1),
        "Avg_Wk$": f"${float(wk_pnls.mean()):+.1f}",
        "Worst5%_Wk$": f"${float(np.quantile(wk_pnls, 0.05)):+.1f}",
    }


async def run_analyze(chunks_dir: str, out_txt: str):
    files = sorted(glob.glob(os.path.join(chunks_dir, "ic_chunk_*.csv")))
    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    if not dfs:
        print("[!] هیچ فایلی از چانک‌ها یافت نشد.", flush=True)
        return

    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["ts"], keep="last")
    df = df.sort_values("ts").reset_index(drop=True)
    df.to_csv("poly_6m_intracandle_raw.csv", index=False)

    # دریافت کندل‌های ۱ دقیقه‌ای بایننس برای کل بازه
    min_ts, max_ts = int(df["ts"].min()), int(df["ts"].max())
    b1m = await fetch_binance_1m(min_ts - 3600, max_ts + 360)
    df = enrich_with_binance(df, b1m)

    # ساخت ویژگی‌های زمانی و فیلترهای DNA (بدون نگاه به آینده)
    dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in df["ts"].values]
    dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
    ir_mod = np.array([d.hour * 60 + d.minute for d in dt_ir])
    in_b4 = np.zeros(len(df), dtype=bool)
    for ms, me in BEST4_SLOTS:
        in_b4 |= (ir_mod >= ms) & (ir_mod < me)
    df["in_best4"] = in_b4
    df["utc_min"] = [d.minute for d in dt_utc]
    df["ir_hour"] = [d.hour for d in dt_ir]
    df["ym"] = [d.strftime("%Y-%m") for d in dt_utc]
    df["day_id"] = (df["ts"].values // 86400).astype(np.int64)

    base_win = ((df["t_up_1c"].values <= 300) & (df["winner_idx"].values == 0)) | (
        (df["t_dn_1c"].values <= 300) & (df["winner_idx"].values == 1)
    )
    prev_win = pd.Series(base_win.astype(int)).shift(1).fillna(0).values
    prev_2c = df["both_2c"].shift(1).fillna(0).values
    cooldown_ok = (prev_win == 0) & (prev_2c == 0)
    df["prune_ok"] = cooldown_ok & (df["utc_min"].values != 25) & (~df["ir_hour"].isin(DEAD_IR_HOURS).values)

    # تقسیم دقیق به دو نیمه ۳ ماهه و شناسایی خودکار «۳ ماه پرسودتر» در برابر «۳ ماه سخت‌تر»
    split_ts = int(np.median(df["ts"].values))
    h1 = df["ts"].values < split_ts
    h2 = df["ts"].values >= split_ts

    base_rule = {"name": "پایه ۲۴ ساعته (بدون کنسل)", "type": "passive"}
    act0, win0, cost0, pnl0 = compute_fills_and_pnl(df, base_rule, queue_mode="touch", shares=5.0)
    wr_h1 = float(win0[h1].sum() / max(1, act0[h1].sum()) * 100.0)
    wr_h2 = float(win0[h2].sum() / max(1, act0[h2].sum()) * 100.0)

    if wr_h1 >= wr_h2:
        m_best, m_hard = h1, h2
    else:
        m_best, m_hard = h2, h1

    b_start = datetime.fromtimestamp(int(df.loc[m_best, "ts"].min()), tz=timezone.utc).strftime("%Y-%m-%d")
    b_end = datetime.fromtimestamp(int(df.loc[m_best, "ts"].max()), tz=timezone.utc).strftime("%Y-%m-%d")
    h_start = datetime.fromtimestamp(int(df.loc[m_hard, "ts"].min()), tz=timezone.utc).strftime("%Y-%m-%d")
    h_end = datetime.fromtimestamp(int(df.loc[m_hard, "ts"].max()), tz=timezone.utc).strftime("%Y-%m-%d")
    total_days = (max_ts - min_ts) / 86400.0

    s_base_h = summarize_slice(pnl0[m_hard], cost0[m_hard], act0[m_hard], win0[m_hard], df.loc[m_hard, "ts"].values)
    base_cost_hard = s_base_h["cost_mo"]

    lines = []
    lines.append("=" * 130)
    lines.append(f"⚡ بک‌تست جامع ۶ ماهه «کنسل هوشمند داخل کندل» روی BTC 5m ($0.01) | {len(df):,} کندل ({total_days:.1f} روز)")
    lines.append(f"   • ۳ ماه پرسودتر (Best 3M): {b_start} تا {b_end} | وین‌ریت پایه={win0[m_best].sum()/max(1,act0[m_best].sum())*100:.2f}%")
    lines.append(f"   • ۳ ماه سخت‌تر  (Hard 3M): {h_start} تا {h_end} | وین‌ریت پایه={win0[m_hard].sum()/max(1,act0[m_hard].sum())*100:.2f}%")
    lines.append(f"   • حجم پایه تمام جداول: ۵ سهم هر سمت | تاخیر واقعی کنسل: +{CANCEL_LATENCY_SEC} ثانیه | کندل بریده‌شده: {df['truncated'].mean()*100:.2f}%")
    lines.append("=" * 130)

    # =================== بخش ۱: آناتومی ثانیه‌به‌ثانیه پر شدن (بردها در برابر باخت‌ها) ===================
    # زمان اولین پر شدنِ سمت برنده (برای بردها) در برابر زمان پر شدنِ سمت بازنده (برای باخت‌ها)
    w_arr = df["winner_idx"].values
    t_win_side = np.where(w_arr == 0, df["t_up_1c"].values, df["t_dn_1c"].values)
    t_lose_side = np.where(w_arr == 0, df["t_dn_1c"].values, df["t_up_1c"].values)

    buckets = [
        ("000-120s (دقیقه ۰ تا ۲)", 0, 120),
        ("121-180s (دقیقه ۲ تا ۳)", 121, 180),
        ("181-210s (T-120s تا T-90s)", 181, 210),
        ("211-240s (T-90s تا T-60s)", 211, 240),
        ("241-255s (T-60s تا T-45s)", 241, 255),
        ("256-270s (T-45s تا T-30s)", 256, 270),
        ("271-285s (T-30s تا T-15s)", 271, 285),
        ("286-300s (۱۵ ثانیه آخر!)", 286, 300),
    ]
    anat_rows = []
    for lbl, lo, hi in buckets:
        row = {"Fill_Time_Bucket": lbl}
        for tag, mm in [("B3M", m_best), ("H3M", m_hard)]:
            is_w = mm & (t_win_side <= 300)
            is_l = mm & (t_win_side > 300) & (t_lose_side <= 300)
            nw_b = int((is_w & (t_win_side >= lo) & (t_win_side <= hi)).sum())
            nl_b = int((is_l & (t_lose_side >= lo) & (t_lose_side <= hi)).sum())
            tot_w = max(1, int(is_w.sum()))
            tot_l = max(1, int(is_l.sum()))
            wr_b = nw_b / max(1, nw_b + nl_b) * 100.0
            row[f"Wins%({tag})"] = round(nw_b / tot_w * 100.0, 1)
            row[f"Lose%({tag})"] = round(nl_b / tot_l * 100.0, 1)
            row[f"BucketWR({tag})"] = f"{wr_b:.2f}%"
        anat_rows.append(row)

    lines.append("\n=== ۱. آناتومی ثانیه‌به‌ثانیه پر شدن $0.01 (کدام ثانیه‌ها برد می‌سازند و کدام ثانیه‌ها فقط پول می‌سوزانند؟) ===")
    lines.append(pd.DataFrame(anat_rows).to_string(index=False))

    # =================== بخش ۲: ماتریس کنسل زمانی (Touch و صف واقعی >= 200 سهم) ===================
    time_rules = [
        {"name": "پایه ۲۴ ساعته (بدون کنسل)", "type": "passive"},
        {"name": "کنسل در T-5s  (ثانیه 295+2)", "type": "time", "t_cut": 295},
        {"name": "کنسل در T-10s (ثانیه 290+2)", "type": "time", "t_cut": 290},
        {"name": "کنسل در T-15s (ثانیه 285+2)", "type": "time", "t_cut": 285},
        {"name": "کنسل در T-20s (ثانیه 280+2)", "type": "time", "t_cut": 280},
        {"name": "کنسل در T-30s (ثانیه 270+2)", "type": "time", "t_cut": 270},
        {"name": "کنسل در T-45s (ثانیه 255+2)", "type": "time", "t_cut": 255},
        {"name": "کنسل در T-60s (ثانیه 240+2)", "type": "time", "t_cut": 240},
        {"name": "کنسل در T-90s (ثانیه 210+2)", "type": "time", "t_cut": 210},
        {"name": "کنسل در T-120s (ثانیه 180+2)", "type": "time", "t_cut": 180},
    ]

    t2_touch = [eval_dual_regime(df, r, m_best, m_hard, base_cost_hard, "touch", 5.0)[0] for r in time_rules]
    lines.append("\n=== ۲-الف. ماتریس کنسل زمانی بدون شرط — حالت نفر اول صف (Touch | ۵ سهم | +2s تاخیر کنسل) ===")
    lines.append(pd.DataFrame(t2_touch).to_string(index=False))

    act0_q, win0_q, cost0_q, pnl0_q = compute_fills_and_pnl(df, base_rule, queue_mode="q200", shares=5.0)
    base_cost_hard_q = summarize_slice(pnl0_q[m_hard], cost0_q[m_hard], act0_q[m_hard], win0_q[m_hard], df.loc[m_hard, "ts"].values)["cost_mo"]
    t2_q200 = [eval_dual_regime(df, r, m_best, m_hard, base_cost_hard_q, "q200", 5.0)[0] for r in time_rules]
    lines.append("\n=== ۲-ب. ماتریس کنسل زمانی بدون شرط — حالت صف شلوغ واقعی (حجم >= 200 سهم | ۵ سهم | +2s تاخیر) ===")
    lines.append(pd.DataFrame(t2_q200).to_string(index=False))

    # =================== بخش ۳: کنسل شرطی هوشمند (بایننس + Z-Score بلک‌شولز + قیمت زنده پلی‌مارکت) ===================
    cond_rules = [
        {"name": "بایننس T-60s: |فاصله از Open| >= 0.08%", "type": "binance_dist", "t_cut": 240, "thr": 0.08},
        {"name": "بایننس T-60s: |فاصله از Open| >= 0.12%", "type": "binance_dist", "t_cut": 240, "thr": 0.12},
        {"name": "بایننس T-60s: |فاصله از Open| >= 0.18%", "type": "binance_dist", "t_cut": 240, "thr": 0.18},
        {"name": "بایننس T-120s: |فاصله از Open| >= 0.15%", "type": "binance_dist", "t_cut": 180, "thr": 0.15},
        {"name": "بلک‌شولز T-60s: |Z-Score| >= 1.5", "type": "binance_z", "t_cut": 240, "thr": 1.5},
        {"name": "بلک‌شولز T-60s: |Z-Score| >= 2.0", "type": "binance_z", "t_cut": 240, "thr": 2.0},
        {"name": "بلک‌شولز T-60s: |Z-Score| >= 2.5", "type": "binance_z", "t_cut": 240, "thr": 2.5},
        {"name": "پلی‌مارکت T-45s: کنسل سمتِ <= $0.08", "type": "poly_side_le", "t_cut": 255, "p_max": 0.08},
        {"name": "پلی‌مارکت T-30s: کنسل سمتِ <= $0.05", "type": "poly_side_le", "t_cut": 270, "p_max": 0.05},
        {"name": "پلی‌مارکت T-30s: کنسل سمتِ <= $0.10", "type": "poly_side_le", "t_cut": 270, "p_max": 0.10},
        {"name": "پلی‌مارکت T-20s: کنسل سمتِ <= $0.05", "type": "poly_side_le", "t_cut": 280, "p_max": 0.05},
        {"name": "پلی‌مارکت T-15s: کنسل سمتِ <= $0.08", "type": "poly_side_le", "t_cut": 285, "p_max": 0.08},
        {"name": "۲مرحله‌ای: Z>=2.0 در T-60s + کنسل T-20s", "type": "combo_z_and_time", "z_thr": 2.0, "t_cut2": 280},
        {"name": "۲مرحله‌ای: Z>=2.0 در T-60s + کنسل T-30s", "type": "combo_z_and_time", "z_thr": 2.0, "t_cut2": 270},
        {"name": "۲مرحله‌ای: Z>=1.5 در T-60s + کنسل T-30s", "type": "combo_z_and_time", "z_thr": 1.5, "t_cut2": 270},
    ]
    t3_rows = []
    scored_cond = []
    for r in cond_rules:
        row, _ = eval_dual_regime(df, r, m_best, m_hard, base_cost_hard, "touch", 5.0)
        t3_rows.append(row)
        scored_cond.append((row["ROI_B3M%"], r))

    lines.append("\n=== ۳. ماتریس کنسل شرطی هوشمند (فاصله بایننس، Z-Score بلک‌شولز و قیمت زنده اردربوک پلی‌مارکت | ۵ سهم) ===")
    lines.append(pd.DataFrame(t3_rows).to_string(index=False))

    # انتخاب بهترین قانون زمانی از روی ۳ ماه اول (برای جلوگیری از تقلب انتخاب روی ۳ ماه سخت)
    best_time_cut = max(
        [r for r in time_rules if r["type"] == "time" and r["t_cut"] in (240, 255, 270, 280, 285)],
        key=lambda r: eval_dual_regime(df, r, m_best, m_hard, base_cost_hard, "touch", 5.0)[0]["ROI_B3M%"],
    )["t_cut"]
    best_cond_rule = max(scored_cond, key=lambda x: x[0])[1]

    # =================== بخش ۴: مقایسه ابر-استراتژی‌های ترکیبی ===================
    hybrid_rules = [
        {"name": "۱) پایه ۲۴ ساعته (بدون کنسل)", "type": "passive"},
        {"name": "۲) ۴ بازه برتر دستی (بدون کنسل)", "type": "passive", "filter": "best4"},
        {"name": "۳) ۲۴ ساعته + حذف مناطق مُرده DNA", "type": "passive", "filter": "pruned", "drop_dn_pump": True},
        {"name": f"۴) ۲۴ ساعته + بهترین کنسل زمانی (T-{300-best_time_cut}s)", "type": "time", "t_cut": best_time_cut},
        {"name": f"۵) ابر-استراتژی: کنسل T-{300-best_time_cut}s + حذف مناطق مُرده", "type": "time", "t_cut": best_time_cut, "filter": "pruned", "drop_dn_pump": True},
        {"name": f"۶) ۴ بازه برتر + کنسل T-{300-best_time_cut}s + حذف :25", "type": "time", "t_cut": best_time_cut, "filter": "best4_pruned", "drop_dn_pump": True},
        {**best_cond_rule, "name": f"۷) ۲مرحله‌ای/شرطی برتر + حذف مناطق مُرده", "filter": "pruned", "drop_dn_pump": True},
    ]

    t4_rows = []
    hybrid_pnls = {}
    for r in hybrid_rules:
        row, (_, _, _, pnl_arr) = eval_dual_regime(df, r, m_best, m_hard, base_cost_hard, "touch", 5.0)
        t4_rows.append(row)
        hybrid_pnls[r["name"]] = pnl_arr

    lines.append(f"\n=== ۴. مقایسه ابر-استراتژی‌ها (قانون کنسل بهینه T-{300-best_time_cut}s از روی ۳ ماه اول انتخاب و روی ۳ ماه سخت تست شد) ===")
    lines.append(pd.DataFrame(t4_rows).to_string(index=False))

    # =================== بخش ۵: گزارش ماه‌به‌ماه کل ۶ ماه ===================
    top_hyb_name = hybrid_rules[4]["name"]  # ابر-استراتژی کنسل + حذف مناطق مرده
    top_hyb_rule = hybrid_rules[4]
    act_h, win_h, cost_h, pnl_h = compute_fills_and_pnl(df, top_hyb_rule, "touch", 5.0)

    mo_rows = []
    for ym, grp in df.groupby("ym"):
        idx = grp.index.values
        sb = summarize_slice(pnl0[idx], cost0[idx], act0[idx], win0[idx], df["ts"].values[idx])
        sh = summarize_slice(pnl_h[idx], cost_h[idx], act_h[idx], win_h[idx], df["ts"].values[idx])
        reg = "Best3M" if m_best[idx].mean() >= 0.5 else "Hard3M"
        mo_rows.append({
            "Month": ym,
            "Regime": reg,
            "Candles": len(idx),
            "Base_WR%": round(sb["wr"], 2),
            "Base_5sh$": f"${float(pnl0[idx].sum()):+.1f}",
            "Smart_WR%": round(sh["wr"], 2),
            "Smart_ROI%": round(sh["roi"], 1),
            "Smart_Cost$": round(float(cost_h[idx].sum()), 1),
            "Smart_5sh$": f"${float(pnl_h[idx].sum()):+.1f}",
            "Smart_MDD$": round(sh["mdd"], 1),
        })
    lines.append(f"\n=== ۵. عملکرد ماه‌به‌ماه کل ۶ ماه (پایه در برابر «{top_hyb_name}» | ۵ سهم) ===")
    lines.append(pd.DataFrame(mo_rows).to_string(index=False))

    # =================== بخش ۶: شبیه‌سازی مونت‌کارلو (5,000 مسیر واقعی از $8.99 -> $35 روی ۵ سهم) ===================
    day_ids = df["day_id"].values
    mc_keys = [
        hybrid_rules[0]["name"],
        hybrid_rules[1]["name"],
        hybrid_rules[3]["name"],
        hybrid_rules[4]["name"],
        hybrid_rules[5]["name"],
        hybrid_rules[6]["name"],
    ]
    for reg_lbl, r_mask in [("۳ ماه سخت‌تر (Hard 3M — ملاک واقعی و محافظه‌کارانه)", m_hard), ("۳ ماه پرسودتر (Best 3M)", m_best)]:
        mc_rows = []
        for nm in mc_keys:
            res = monte_carlo_from_899(hybrid_pnls[nm][r_mask], day_ids[r_mask], start_usd=8.99, n_sims=5000, horizon_days=60)
            if res:
                mc_rows.append({"Strategy (Start $8.99 | 5sh)": nm, **res})
        lines.append(f"\n=== ۶. شبیه‌سازی مونت‌کارلو (۵,۰۰۰ مسیر ۶۰ روزه از $8.99 تا $35) — {reg_lbl} ===")
        lines.append(pd.DataFrame(mc_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "analyze"], required=True)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=16)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--out", type=str, default="btc_intracandle_smart_cancel_report.txt")
    args = parser.parse_args()

    if args.mode == "fetch":
        asyncio.run(run_fetch(args.days, args.chunk, args.total_chunks))
    else:
        asyncio.run(run_analyze(args.chunks_dir, args.out))
