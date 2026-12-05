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

# ===================== تنظیمات اسکنر چندارزی ($0.01 و $0.02) =====================
CONCURRENCY_PASS1 = 12
CONCURRENCY_PASS2 = 6
MAX_TRADE_PAGES = 10
SHARES = 10.0                # محاسبه سودها بر اساس ۱۰ سهم روی $0.01
DEFAULT_MIN_QUEUE = 15.0     # شرط صف استاندارد (معادل تست‌های قبلی بیت‌کوین)

FINAL_CSV = "poly_multi_asset_raw.csv"
REPORT_TXT = "report_multi_asset.txt"
# =================================================================================

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
TZ_IR = timezone(timedelta(hours=3, minutes=30))

CSV_FIELDS = [
    "asset", "tf", "ts", "status", "winner_idx",
    "v0_01c", "v1_01c", "v0_02c", "v1_02c", "trades_cnt"
]

# ۴ بازه ثابت دستی (ساعت ایران)
BEST_SLOTS = [
    (30, 150),    # 00:30-02:30
    (210, 330),   # 03:30-05:30
    (450, 570),   # 07:30-09:30
    (930, 1050),  # 15:30-17:30
]


def utc_hour_to_iran_2h(h_utc: int) -> str:
    s = (h_utc * 60 + 210) % 1440
    e = (s + 120) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def append_rows_csv(csv_path: str, rows: list):
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        if rows:
            writer.writerows(rows)


async def fetch_json(session: aiohttp.ClientSession, url: str, params: dict, retries: int = 5):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status == 200:
                    return await resp.json()
                if resp.status == 429:
                    await asyncio.sleep(1.0 * (attempt + 1) + random.uniform(0.1, 0.6))
                    continue
                if resp.status in (400, 404):
                    return "NOT_FOUND"
        except Exception:
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def detect_asset_timeframe(session: aiohttp.ClientSession, asset: str, end_ts: int):
    """تشخیص خودکار وجود مارکت 5m (و در صورت نبودن، بررسی 15m)"""
    for tf, step in [("5m", 300), ("15m", 900)]:
        base = (end_ts // step) * step
        for k in range(1, 9):
            t = base - k * step
            ev = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": f"{asset}-updown-{tf}-{t}"}, retries=3)
            if isinstance(ev, list) and ev and ev[0].get("markets"):
                return tf, step
    return None, 0


async def fetch_candle(session: aiohttp.ClientSession, asset: str, tf: str, window_ts: int):
    nf_row = {
        "asset": asset.upper(), "tf": tf, "ts": window_ts, "status": "NF",
        "winner_idx": -1, "v0_01c": 0.0, "v1_01c": 0.0, "v0_02c": 0.0, "v1_02c": 0.0, "trades_cnt": 0
    }
    ev = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": f"{asset}-updown-{tf}-{window_ts}"})
    if ev is None:
        return "RETRY"
    if ev == "NOT_FOUND" or not isinstance(ev, list) or not ev or not ev[0].get("markets"):
        return nf_row

    m = ev[0]["markets"][0]
    if not m.get("closed", False):
        return nf_row

    condition_id = m.get("conditionId")
    try:
        t_ids = json.loads(m["clobTokenIds"]) if isinstance(m["clobTokenIds"], str) else m["clobTokenIds"]
        outs = json.loads(m["outcomes"]) if isinstance(m["outcomes"], str) else m["outcomes"]
        f_prices = json.loads(m["outcomePrices"]) if isinstance(m["outcomePrices"], str) else m["outcomePrices"]
    except Exception:
        return nf_row

    if not condition_id or len(t_ids) != 2 or len(f_prices) != 2:
        return nf_row

    side_map = {}
    winner_idx = -1
    for i in range(2):
        name = str(outs[i]).upper()
        if name in ("UP", "YES"):
            idx_norm = 0
        elif name in ("DOWN", "NO"):
            idx_norm = 1
        else:
            idx_norm = i
        side_map[str(t_ids[i])] = idx_norm
        side_map[name] = idx_norm
        if float(f_prices[i]) > 0.5:
            winner_idx = idx_norm
    if winner_idx not in (0, 1):
        return nf_row

    v01 = [0.0, 0.0]
    v02 = [0.0, 0.0]
    trades_cnt = 0
    cursor = None

    for _ in range(MAX_TRADE_PAGES):
        params = {"condition": condition_id, "limit": 1000, "taker_only": "false"}
        if cursor:
            params["cursor"] = cursor
        js = await fetch_json(session, TRADES_V2_URL, params)
        if js is None:
            return "RETRY"
        if js == "NOT_FOUND":
            return nf_row

        rows = js.get("data", []) if isinstance(js, dict) else js
        if not rows:
            break

        trades_cnt += len(rows)
        for t in rows:
            p = float(t.get("price", 1.0))
            if p <= 0.0 or p > 0.025:
                continue
            sz = float(t.get("size") or t.get("shares") or t.get("amount") or 5.0)
            s_idx = side_map.get(str(t.get("outcome", "")).upper())
            if s_idx is None:
                s_idx = side_map.get(str(t.get("token_id") or t.get("asset") or ""))
            if s_idx in (0, 1):
                if p <= 0.0101:
                    v01[s_idx] += max(sz, 100.0) if p < 0.0099 else sz
                if p <= 0.0201:
                    v02[s_idx] += max(sz, 100.0) if p < 0.0199 else sz

        pag = js.get("pagination", {}) if isinstance(js, dict) else {}
        cursor = pag.get("next_cursor")
        if not cursor or not pag.get("has_more"):
            break
    else:
        if cursor:
            return {
                "asset": asset.upper(), "tf": tf, "ts": window_ts, "status": "TRUNC",
                "winner_idx": winner_idx, "v0_01c": 0.0, "v1_01c": 0.0, "v0_02c": 0.0, "v1_02c": 0.0,
                "trades_cnt": trades_cnt
            }

    if trades_cnt == 0:
        return nf_row

    return {
        "asset": asset.upper(),
        "tf": tf,
        "ts": window_ts,
        "status": "OK",
        "winner_idx": winner_idx,
        "v0_01c": round(v01[0], 2),
        "v1_01c": round(v01[1], 2),
        "v0_02c": round(v02[0], 2),
        "v1_02c": round(v02[1], 2),
        "trades_cnt": trades_cnt,
    }


async def run_pass(session, asset: str, tf: str, ts_list: list, out_csv: str, concurrency: int, label: str):
    q = asyncio.Queue()
    for t in ts_list:
        q.put_nowait(t)

    buffer = []
    retry_list = []
    st = {"done": 0, "ok": 0, "wins": 0, "retry": 0}
    total = len(ts_list)
    t_s = time.time()
    stop_ev = asyncio.Event()

    async def worker():
        while not stop_ev.is_set():
            try:
                t_val = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await fetch_candle(session, asset, tf, t_val)
            st["done"] += 1
            if res == "RETRY":
                retry_list.append(t_val)
                st["retry"] += 1
            else:
                buffer.append(res)
                if res["status"] == "OK":
                    st["ok"] += 1
                    w = res["winner_idx"]
                    if (w == 0 and res["v0_01c"] >= DEFAULT_MIN_QUEUE) or (w == 1 and res["v1_01c"] >= DEFAULT_MIN_QUEUE):
                        st["wins"] += 1
                if len(buffer) >= 200:
                    batch = buffer[:]
                    buffer.clear()
                    append_rows_csv(out_csv, batch)
            q.task_done()

    async def logger():
        while not stop_ev.is_set():
            await asyncio.sleep(20.0)
            el = max(1.0, time.time() - t_s)
            rate = st["done"] / el
            rem = (total - st["done"]) / max(0.05, rate) / 60.0
            wr = st["wins"] / max(1, st["ok"]) * 100.0
            print(
                f"[{label}] {st['done']:,}/{total:,} ({st['done']/max(1,total)*100:5.1f}%) | "
                f"OK: {st['ok']:,} | Wins@1c: {st['wins']} ({wr:.2f}%) | Retry: {st['retry']} | "
                f"{rate:.1f}/s | باقی: ~{rem:.1f}m",
                flush=True,
            )

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    log_t = asyncio.create_task(logger())
    interrupted = False
    try:
        await asyncio.gather(*workers)
    except (KeyboardInterrupt, asyncio.CancelledError):
        interrupted = True
        stop_ev.set()
        for w in workers:
            w.cancel()
    finally:
        stop_ev.set()
        log_t.cancel()
        if buffer:
            append_rows_csv(out_csv, buffer)
            buffer.clear()

    return retry_list, interrupted


async def run_fetch_chunk(asset: str, chunk_id: int, total_chunks: int, days: int, end_ts: int):
    t0 = time.time()
    asset = asset.lower()
    out_csv = f"chunk_{asset}_{chunk_id}.csv"
    append_rows_csv(out_csv, [])

    connector = aiohttp.TCPConnector(limit=CONCURRENCY_PASS1 + 6, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        tf, step = await detect_asset_timeframe(session, asset, end_ts)
        if not tf:
            print(f"[{asset.upper()}] مارکت 5m یا 15m فعالی پیدا نشد؛ رد شد.", flush=True)
            return

        end_aligned = (end_ts // step) * step
        start_global = ((end_aligned - days * 86400) // step) * step
        all_ts = list(range(start_global, end_aligned + 1, step))

        chunk_size = math.ceil(len(all_ts) / total_chunks)
        my_ts = all_ts[chunk_id * chunk_size : (chunk_id + 1) * chunk_size]
        if not my_ts:
            return

        print(f"[{asset.upper()} {tf} | Chunk {chunk_id}/{total_chunks-1}] تعداد کندل: {len(my_ts):,}", flush=True)
        random.Random(300 + chunk_id).shuffle(my_ts)

        retry_1, stopped = await run_pass(session, asset, tf, my_ts, out_csv, CONCURRENCY_PASS1, f"{asset.upper()}-{tf}-C{chunk_id}-P1")
        if retry_1 and not stopped:
            retry_2, _ = await run_pass(session, asset, tf, retry_1, out_csv, CONCURRENCY_PASS2, f"{asset.upper()}-{tf}-C{chunk_id}-P2")
            print(f"[{asset.upper()} C{chunk_id}] پایان در {(time.time()-t0)/60:.1f} دقیقه | خطای نهایی: {len(retry_2)}", flush=True)


def eval_price_metrics(sub: pd.DataFrame, price: float, min_queue: float, shares: float):
    v0 = sub["v0_01c"].values if price < 0.015 else sub["v0_02c"].values
    v1 = sub["v1_01c"].values if price < 0.015 else sub["v1_02c"].values
    w = sub["winner_idx"].values

    f0 = v0 >= min_queue
    f1 = v1 >= min_queue
    filled = f0 | f1
    n_f = int(filled.sum())
    if n_f == 0:
        return None

    cost = (f0.astype(float) + f1.astype(float)) * (shares * price)
    payout = np.where(f0 & (w == 0), shares, 0.0) + np.where(f1 & (w == 1), shares, 0.0)
    pnl = payout - cost
    pnl_f = pnl[filled]
    wins = int((pnl_f > 0).sum())
    net = float(pnl_f.sum())
    tot_cost = float(cost[filled].sum())
    wr = wins / n_f * 100.0
    roi = (net / tot_cost * 100.0) if tot_cost > 0 else 0.0
    std = float(np.std(pnl_f, ddof=1)) if n_f > 1 else 0.0
    t_st = (float(np.mean(pnl_f)) / (std / math.sqrt(n_f))) if std > 0 else 0.0

    # سود واقع‌بینانه با ۲۰٪ جا ماندن در صف برنده‌ها
    net_20miss = net - 0.20 * wins * shares * (1.0 - price)

    # میانه حجم معامله‌شده روی سمت برنده در کندل‌های برنده (شاخص عمق نقدینگی)
    win_mask = ((f0 & (w == 0)) | (f1 & (w == 1)))
    win_vols = np.where(w[win_mask] == 0, v0[win_mask], v1[win_mask])
    med_vol = float(np.median(win_vols)) if len(win_vols) > 0 else 0.0

    return {
        "filled": n_f, "wins": wins, "wr": wr, "net": net,
        "net_20m": net_20miss, "roi": roi, "t_stat": t_st, "med_vol": med_vol,
        "pnl_vec": pnl, "filled_vec": filled, "win_vec": (pnl > 0).astype(int)
    }


def run_merge_and_report(chunks_dir: str):
    files = sorted(glob.glob(os.path.join(chunks_dir, "chunk_*.csv")))
    if not files:
        files = sorted(glob.glob("chunk_*.csv"))
    dfs = []
    for f in files:
        if os.path.getsize(f) > 0:
            d = pd.read_csv(f)
            if not d.empty:
                dfs.append(d)

    if not dfs:
        print("[!] هیچ دیتایی برای گزارش‌گیری پیدا نشد.")
        return

    raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["asset", "tf", "ts"], keep="last")
    raw = raw.sort_values(["asset", "ts"]).reset_index(drop=True)
    raw.to_csv(FINAL_CSV, index=False)

    ok_all = raw[raw["status"] == "OK"].copy().reset_index(drop=True)
    if ok_all.empty:
        print("[!] کندل سالمی وجود ندارد.")
        return

    dt_a = datetime.fromtimestamp(int(ok_all["ts"].min()), tz=timezone.utc).strftime("%Y-%m-%d")
    dt_b = datetime.fromtimestamp(int(ok_all["ts"].max()), tz=timezone.utc).strftime("%Y-%m-%d")

    # محاسبه تاریخ و دقیقه ایران برای فیلتر ۴ بازه ثابت
    ir_dates, ir_mods, utc_hours = [], [], []
    for ts in ok_all["ts"].values:
        dt_u = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_ir = dt_u.astimezone(TZ_IR)
        ir_dates.append(dt_ir.strftime("%Y-%m-%d"))
        ir_mods.append(dt_ir.hour * 60 + dt_ir.minute)
        utc_hours.append(dt_u.hour)
    ok_all["ir_date"] = ir_dates
    ok_all["ir_mod"] = ir_mods
    ok_all["utc_hour"] = utc_hours

    in_b4 = np.zeros(len(ok_all), dtype=bool)
    for ms, me in BEST_SLOTS:
        in_b4 |= (ok_all["ir_mod"].values >= ms) & (ok_all["ir_mod"].values < me)
    ok_all["in_best4"] = in_b4

    lines = []
    lines.append("=" * 116)
    lines.append(f"🚀 گزارش مقایسه چندارزی پلی‌مارکت روی $0.01 (BTC vs ETH vs SOL vs XRP | {dt_a} تا {dt_b} | {int(SHARES)} سهم)")
    lines.append("=" * 116)

    # =================== ۱. جدول مقایسه اصلی روی $0.01 (کل ۲۴ ساعت) ===================
    t1_rows = []
    for (asset, tf), g in ok_all.groupby(["asset", "tf"]):
        nf_c = int(((raw["asset"] == asset) & (raw["tf"] == tf) & (raw["status"] == "NF")).sum())
        tr_c = int(((raw["asset"] == asset) & (raw["tf"] == tf) & (raw["status"] == "TRUNC")).sum())
        m = eval_price_metrics(g, 0.01, DEFAULT_MIN_QUEUE, SHARES)
        if not m:
            continue
        cpd = 288.0 if tf == "5m" else 96.0
        scale_mo = (cpd * 30.0) / max(1, len(g))
        t1_rows.append({
            "Asset": asset,
            "TF": tf,
            "OK": len(g),
            "NF/TR": f"{nf_c}/{tr_c}",
            "Filled": m["filled"],
            "Wins": m["wins"],
            "WR%": round(m["wr"], 2),
            "ROI%": round(m["roi"], 1),
            "PnL_10sh": f"${m['net']:+.0f}",
            "Mo_Ideal": f"${m['net']*scale_mo:+.0f}",
            "Mo_20%Miss": f"${m['net_20m']*scale_mo:+.0f}",
            "MedWinVol": int(m["med_vol"]),
            "t_stat": round(m["t_stat"], 2),
        })

    df_t1 = pd.DataFrame(t1_rows).sort_values(by="WR%", ascending=False)
    lines.append("\n=== ۱. مقایسه مستقیم ارزها روی $0.01 (کل ۲۴ ساعت | شرط صف ≥ 15 سهم | ۱۰ سهم در هر سفارش) ===")
    lines.append(df_t1.to_string(index=False))

    # =================== ۲. تست حساسیت نقدینگی و عمق صف روی $0.01 ===================
    t2_rows = []
    for (asset, tf), g in ok_all.groupby(["asset", "tf"]):
        row = {"Asset": f"{asset} ({tf})"}
        for mq in [5.0, 15.0, 30.0, 50.0]:
            m = eval_price_metrics(g, 0.01, mq, SHARES)
            if m:
                row[f"Q>={int(mq)} (WR | PnL)"] = f"{m['wr']:.2f}% | ${m['net']:+.0f}"
            else:
                row[f"Q>={int(mq)} (WR | PnL)"] = "-"
        t2_rows.append(row)

    lines.append("\n=== ۲. تست واقعی عمق صف روی $0.01 (آیا با بزرگ‌تر شدن سفارش، وین‌ریت روی آلت‌کوین‌ها می‌ریزد؟) ===")
    lines.append(pd.DataFrame(t2_rows).to_string(index=False))

    # =================== ۳. عملکرد هر ارز در همان ۴ بازه دستی (۹۶ کندل) + سبد ترکیبی ===================
    t3_rows = []
    daily_pnl_map = {}
    daily_win_map = {}
    daily_cnt_map = {}
    for (asset, tf), g in ok_all.groupby(["asset", "tf"]):
        gb = g[g["in_best4"]].copy().reset_index(drop=True)
        if gb.empty:
            continue
        m = eval_price_metrics(gb, 0.01, DEFAULT_MIN_QUEUE, SHARES)
        if not m:
            continue
        cpd_b4 = 96.0 if tf == "5m" else 32.0
        scale_mo = (cpd_b4 * 30.0) / max(1, len(gb))

        gb["pnl"] = m["pnl_vec"]
        gb["win"] = m["win_vec"]
        gd = gb.groupby("ir_date").agg(n=("ts", "count"), pnl=("pnl", "sum"), w=("win", "sum"))
        min_d_n = 75 if tf == "5m" else 25
        gd_full = gd[gd["n"] >= min_d_n]
        green_pct = float((gd_full["pnl"] > 0).mean() * 100.0) if not gd_full.empty else 0.0

        if tf == "5m":
            daily_pnl_map[asset] = gd["pnl"]
            daily_win_map[asset] = gd["w"]
            daily_cnt_map[asset] = gd["n"]

        t3_rows.append({
            "Asset": f"{asset} ({tf})",
            "Candles": len(gb),
            "Wins": m["wins"],
            "WR%": round(m["wr"], 2),
            "ROI%": round(m["roi"], 1),
            "Mo_Ideal(10sh)": f"${m['net']*scale_mo:+.0f}",
            "Mo_20%Miss": f"${m['net_20m']*scale_mo:+.0f}",
            "GreenDays%": f"{green_pct:.1f}%",
            "t_stat": round(m["t_stat"], 2),
        })

    # محاسبه سبد ترکیبی ارزهای 5m در همان ۴ بازه ثابت
    if len(daily_pnl_map) >= 2:
        comb_pnl = pd.DataFrame(daily_pnl_map).dropna()
        comb_cnt = pd.DataFrame(daily_cnt_map).loc[comb_pnl.index]
        valid_days = comb_cnt.min(axis=1) >= 75
        comb_pnl = comb_pnl[valid_days]
        if not comb_pnl.empty:
            tot_daily = comb_pnl.sum(axis=1)
            green_comb = float((tot_daily > 0).mean() * 100.0)
            cum = np.cumsum(tot_daily.values)
            peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
            mdd_c = float(np.max(peak - cum))
            mo_comb_ideal = float(tot_daily.mean() * 30.0)

            # محاسبه ۲۰٪ خطای صف سبد
            comb_w = pd.DataFrame(daily_win_map).loc[comb_pnl.index].sum(axis=1)
            tot_daily_20m = tot_daily - 0.20 * comb_w * SHARES * 0.99
            mo_comb_20m = float(tot_daily_20m.mean() * 30.0)
            green_comb_20m = float((tot_daily_20m > 0).mean() * 100.0)

            t3_rows.append({
                "Asset": "⭐ سبد هم‌زمان (" + "+".join(sorted(daily_pnl_map.keys())) + ")",
                "Candles": int(comb_cnt.loc[comb_pnl.index].sum().sum()),
                "Wins": int(comb_w.sum()),
                "WR%": round(comb_w.sum() / comb_cnt.loc[comb_pnl.index].sum().sum() * 100.0, 2),
                "ROI%": 0.0,
                "Mo_Ideal(10sh)": f"${mo_comb_ideal:+.0f}",
                "Mo_20%Miss": f"${mo_comb_20m:+.0f}",
                "GreenDays%": f"{green_comb:.1f}% (20%m:{green_comb_20m:.0f}%)",
                "t_stat": round(mdd_c, 1),  # اینجا MaxDD دلاری سبد
            })

    lines.append("\n=== ۳. عملکرد هر ارز در ۴ بازه ثابت دستی (00:30 | 03:30 | 07:30 | 15:30 ایران) + سبد ترکیبی (۱۰ سهم) ===")
    lines.append("   [توجه: در ردیف آخر (سبد هم‌زمان)، ستون t_stat نشان‌دهنده حداکثر افت سرمایه MaxDD($) سبد است]")
    lines.append(pd.DataFrame(t3_rows).to_string(index=False))

    # =================== ۴. بهترین ۴ بازه ۲ ساعته اختصاصی هر ارز ===================
    lines.append("\n=== ۴. بهترین ۴ بازه ۲ ساعته اختصاصی برای هر ارز (ساعت ثابت ایران | ۱۰ سهم) ===")
    for (asset, tf), g in ok_all.groupby(["asset", "tf"]):
        m = eval_price_metrics(g, 0.01, DEFAULT_MIN_QUEUE, SHARES)
        if not m:
            continue
        g = g.copy()
        g["pnl"] = m["pnl_vec"]
        g["win"] = m["win_vec"]
        g["filled"] = m["filled_vec"].astype(int)
        slot_res = []
        for h in range(24):
            h2 = (h + 1) % 24
            gs = g[g["utc_hour"].isin([h, h2]) & (g["filled"] == 1)]
            if len(gs) < 50:
                continue
            ws = int(gs["win"].sum())
            ns = len(gs)
            ps = float(gs["pnl"].sum())
            slot_res.append((utc_hour_to_iran_2h(h), ws, ns, ws / ns * 100.0, ps))
        slot_res.sort(key=lambda x: (x[3], x[4]), reverse=True)
        top_str = " | ".join(f"{x[0]} ({x[1]}w/{x[2]} | {x[3]:.2f}% | ${x[4]:+.0f})" for x in slot_res[:4])
        lines.append(f"• {asset} ({tf}): {top_str}")

    # =================== ۵. مقایسه سریع روی $0.02 (برای همه ارزها) ===================
    t5_rows = []
    for (asset, tf), g in ok_all.groupby(["asset", "tf"]):
        m2 = eval_price_metrics(g, 0.02, DEFAULT_MIN_QUEUE, SHARES)
        if not m2:
            continue
        t5_rows.append({
            "Asset": f"{asset} ({tf})",
            "Filled@2c": m2["filled"],
            "Wins@2c": m2["wins"],
            "WR%@2c": round(m2["wr"], 2),
            "BE%": 2.04,
            "PnL_10sh": f"${m2['net']:+.0f}",
            "ROI%": round(m2["roi"], 1),
            "t_stat": round(m2["t_stat"], 2),
        })
    lines.append("\n=== ۵. بررسی جانبی روی $0.02 برای هر ۴ ارز (نقطه سربه‌سر: 2.04%) ===")
    lines.append(pd.DataFrame(t5_rows).to_string(index=False))

    report_text = "\n".join(lines)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_text)
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "report"], required=True)
    parser.add_argument("--asset", type=str, default="eth")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=2)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--end-ts", type=int, default=0)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    args = parser.parse_args()

    if args.mode == "fetch":
        end_ts = args.end_ts if args.end_ts > 0 else ((int(time.time()) // 300) * 300 - 600)
        asyncio.run(run_fetch_chunk(args.asset, args.chunk, args.total_chunks, args.days, end_ts))
    else:
        run_merge_and_report(args.chunks_dir)
