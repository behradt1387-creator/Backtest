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
from datetime import datetime, timezone
import numpy as np
import pandas as pd

# ===================== تنظیمات اسکنر تمام قیمت‌ها ($0.01 تا $0.45) =====================
CONCURRENCY_PASS1 = 12
CONCURRENCY_PASS2 = 6
MAX_TRADE_PAGES = 10
MIN_QUEUE_SHARES = 15.0      # حداقل حجم معامله‌شده در قیمت <= حد سفارش برای تایید پر شدن
SHARES = 5.0                 # ۵ سهم روی هر سمت
PRICES_TO_TEST = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

FINAL_CSV = "poly_all_prices_raw.csv"
REPORT_TXT = "report_all_prices.txt"
# ======================================================================================

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
CSV_FIELDS = ["ts", "status", "winner_idx", "min_p0", "min_p1", "trades_cnt"]


def utc_hour_to_iran_1h(h_utc: int) -> str:
    s = (h_utc * 60 + 210) % 1440
    e = (s + 60) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def append_rows_csv(csv_path: str, rows: list):
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        if rows:
            writer.writerows(rows)


def compute_min_fillable_price(ps_list: list, min_queue: float) -> float:
    """پایین‌ترین قیمتی که مجموع حجم معاملات در آن قیمت و پایین‌تر به حداقل صف (15 سهم) برسد"""
    if not ps_list:
        return 1.0
    ps_list.sort(key=lambda x: x[0])
    cum = 0.0
    for p, sz in ps_list:
        cum += sz
        if cum >= min_queue:
            return round(p, 4)
    return 1.0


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


async def fetch_candle_min_prices(session: aiohttp.ClientSession, window_ts: int):
    nf_row = {"ts": window_ts, "status": "NF", "winner_idx": -1, "min_p0": 1.0, "min_p1": 1.0, "trades_cnt": 0}
    ev = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": f"btc-updown-5m-{window_ts}"})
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
        idx_norm = 0 if name == "UP" else 1
        side_map[str(t_ids[i])] = idx_norm
        side_map[name] = idx_norm
        if float(f_prices[i]) > 0.5:
            winner_idx = idx_norm
    if winner_idx not in (0, 1):
        return nf_row

    trades_side = {0: [], 1: []}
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
            if p <= 0.0 or p >= 0.50:
                continue
            sz = float(t.get("size") or t.get("shares") or t.get("amount") or 5.0)
            s_idx = side_map.get(str(t.get("outcome", "")).upper())
            if s_idx is None:
                s_idx = side_map.get(str(t.get("token_id") or t.get("asset") or ""))
            if s_idx in (0, 1):
                trades_side[s_idx].append((p, sz))

        pag = js.get("pagination", {}) if isinstance(js, dict) else {}
        cursor = pag.get("next_cursor")
        if not cursor or not pag.get("has_more"):
            break
    else:
        if cursor:
            return {"ts": window_ts, "status": "TRUNC", "winner_idx": winner_idx, "min_p0": 1.0, "min_p1": 1.0, "trades_cnt": trades_cnt}

    if trades_cnt == 0:
        return nf_row

    min_p0 = compute_min_fillable_price(trades_side[0], MIN_QUEUE_SHARES)
    min_p1 = compute_min_fillable_price(trades_side[1], MIN_QUEUE_SHARES)
    return {
        "ts": window_ts,
        "status": "OK",
        "winner_idx": winner_idx,
        "min_p0": min_p0,
        "min_p1": min_p1,
        "trades_cnt": trades_cnt,
    }


async def run_pass(session, ts_list: list, out_csv: str, concurrency: int, label: str):
    q = asyncio.Queue()
    for t in ts_list:
        q.put_nowait(t)

    buffer = []
    retry_list = []
    st = {"done": 0, "ok": 0, "both35": 0, "retry": 0}
    total = len(ts_list)
    t_s = time.time()
    stop_ev = asyncio.Event()

    async def worker():
        while not stop_ev.is_set():
            try:
                t_val = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await fetch_candle_min_prices(session, t_val)
            st["done"] += 1
            if res == "RETRY":
                retry_list.append(t_val)
                st["retry"] += 1
            else:
                buffer.append(res)
                if res["status"] == "OK":
                    st["ok"] += 1
                    if res["min_p0"] <= 0.3501 and res["min_p1"] <= 0.3501:
                        st["both35"] += 1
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
            pct35 = (st["both35"] / max(1, st["ok"])) * 100.0
            print(
                f"[{label}] {st['done']:,}/{total:,} ({st['done']/max(1,total)*100:5.1f}%) | "
                f"OK: {st['ok']:,} | Both@35c: {pct35:.1f}% | Retry: {st['retry']} | "
                f"{rate:.2f}/s | باقی: ~{rem:.1f}m",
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


async def run_fetch_chunk(chunk_id: int, total_chunks: int, days: int, end_ts: int):
    t0 = time.time()
    out_csv = f"chunk_{chunk_id}.csv"
    append_rows_csv(out_csv, [])

    start_global = ((end_ts - days * 86400) // 300) * 300
    all_ts = list(range(start_global, end_ts + 1, 300))

    chunk_size = math.ceil(len(all_ts) / total_chunks)
    my_ts = all_ts[chunk_id * chunk_size : (chunk_id + 1) * chunk_size]
    if not my_ts:
        return

    print(f"[Chunk {chunk_id}/{total_chunks-1}] تعداد کندل: {len(my_ts):,}", flush=True)
    random.Random(200 + chunk_id).shuffle(my_ts)

    connector = aiohttp.TCPConnector(limit=CONCURRENCY_PASS1 + 6, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        retry_1, stopped = await run_pass(session, my_ts, out_csv, CONCURRENCY_PASS1, f"C{chunk_id}-Pass1")
        if retry_1 and not stopped:
            retry_2, _ = await run_pass(session, retry_1, out_csv, CONCURRENCY_PASS2, f"C{chunk_id}-Pass2")
            print(f"[Chunk {chunk_id}] پایان در {(time.time()-t0)/60:.1f} دقیقه | خطای نهایی: {len(retry_2)}", flush=True)


def run_merge_and_report(chunks_dir: str, single_csv: str = ""):
    if single_csv and os.path.exists(single_csv):
        raw = pd.read_csv(single_csv).drop_duplicates(subset=["ts"], keep="last")
    else:
        files = sorted(glob.glob(os.path.join(chunks_dir, "chunk_*.csv")))
        if not files:
            files = sorted(glob.glob("chunk_*.csv"))
        dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
        raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["ts"], keep="last")
        raw = raw.sort_values("ts").reset_index(drop=True)
        raw.to_csv(FINAL_CSV, index=False)

    ok = raw[raw["status"] == "OK"].copy().reset_index(drop=True)
    nf_cnt = int((raw["status"] == "NF").sum())
    tr_cnt = int((raw["status"] == "TRUNC").sum())
    n_ok = len(ok)

    dt_a = datetime.fromtimestamp(int(ok["ts"].min()), tz=timezone.utc).strftime("%Y-%m-%d")
    dt_b = datetime.fromtimestamp(int(ok["ts"].max()), tz=timezone.utc).strftime("%Y-%m-%d")

    m0 = ok["min_p0"].values
    m1 = ok["min_p1"].values
    w = ok["winner_idx"].values

    lines = []
    lines.append("=" * 116)
    lines.append(f"📊 گزارش خرید دوطرفه (Box) روی تمام قیمت‌ها از $0.01 تا $0.45 ({dt_a} تا {dt_b} | ۵ سهم از هر سمت)")
    lines.append(f"کندل سالم: {n_ok:,} | ناموجود(NF): {nf_cnt:,} | ناقص(TRUNC): {tr_cnt:,} | شرط صف: حداقل {int(MIN_QUEUE_SHARES)} سهم")
    lines.append("=" * 116)

    # ۱. جدول مقایسه کل قیمت‌ها از $0.01 تا $0.45
    p_rows = []
    for ep in PRICES_TO_TEST:
        f0 = m0 <= (ep + 1e-6)
        f1 = m1 <= (ep + 1e-6)
        filled_any = f0 | f1
        n_f = int(filled_any.sum())
        if n_f == 0:
            continue

        both = f0 & f1
        one_win = ((f0 & (~f1) & (w == 0)) | (f1 & (~f0) & (w == 1)))
        one_loss = ((f0 & (~f1) & (w == 1)) | (f1 & (~f0) & (w == 0)))

        cost = (f0.astype(float) + f1.astype(float)) * (SHARES * ep)
        payout = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
        pnl = payout - cost

        pnl_f = pnl[filled_any]
        net = float(pnl_f.sum())
        tot_cost = float(cost[filled_any].sum())
        both_pct = float(both[filled_any].sum()) / n_f * 100.0
        win_pct = float((pnl_f > 0).sum()) / n_f * 100.0
        be_pct = (ep / (1.0 - ep)) * 100.0
        roi = (net / tot_cost * 100.0) if tot_cost > 0 else 0.0
        std = float(np.std(pnl_f, ddof=1)) if n_f > 1 else 0.0
        t_st = (float(np.mean(pnl_f)) / (std / math.sqrt(n_f))) if std > 0 else 0.0
        est_mo_24h = (net / n_ok) * (288.0 * 30.0)

        p_rows.append({
            "Price": f"${ep:.2f}" + (" ◄" if abs(ep - 0.35) < 1e-6 else ""),
            "Filled": n_f,
            "BothFill%": round(both_pct, 2),
            "1SideWin": int(one_win.sum()),
            "1SideLoss": int(one_loss.sum()),
            "WinRate%": round(win_pct, 2),
            "BE_%": round(be_pct, 2),
            "Net_PnL(5sh)": f"${net:+.1f}",
            "ROI_%": round(roi, 2),
            "Est_Mo_24h": f"${est_mo_24h:+.0f}",
            "t_stat": round(t_st, 2),
            "Status": "✅ سودده" if net > 0 else "❌ زیان‌ده",
        })

    lines.append("\n=== ۱. مقایسه تمام قیمت‌های خرید دوطرفه (۵ سهم UP + ۵ سهم DOWN) ===")
    lines.append(pd.DataFrame(p_rows).to_string(index=False))

    # ۲. تفکیک ۲۴ ساعته اختصاصی برای $0.35 (ساعت ثابت ایران)
    ep = 0.35
    f0 = m0 <= (ep + 1e-6)
    f1 = m1 <= (ep + 1e-6)
    ok["filled35"] = (f0 | f1).astype(int)
    ok["both35"] = (f0 & f1).astype(int)
    ok["cost35"] = (f0.astype(float) + f1.astype(float)) * (SHARES * ep)
    ok["pnl35"] = (np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)) - ok["cost35"]
    ok["win35"] = (ok["pnl35"] > 0).astype(int)
    ok["utc_hour"] = [datetime.fromtimestamp(int(t), tz=timezone.utc).hour for t in ok["ts"].values]

    sub35 = ok[ok["filled35"] == 1]
    h_rows = []
    for h in range(24):
        g = sub35[sub35["utc_hour"] == h]
        n = len(g)
        if n == 0:
            continue
        b_cnt = int(g["both35"].sum())
        w_cnt = int(g["win35"].sum())
        net = float(g["pnl35"].sum())
        c = float(g["cost35"].sum())
        h_rows.append({
            "Iran_Fixed": utc_hour_to_iran_1h(h),
            "Candles": n,
            "BothFill": b_cnt,
            "BothFill%": round(b_cnt / n * 100.0, 2),
            "WinRate%": round(w_cnt / n * 100.0, 2),
            "Net_PnL(5sh)": round(net, 1),
            "ROI_%": round(net / c * 100.0, 2) if c > 0 else 0.0,
            "Status": "✅ سودده" if net > 0 else "❌ زیان‌ده",
        })

    df_h35 = pd.DataFrame(h_rows).sort_values(by=["BothFill%", "Net_PnL(5sh)"], ascending=False)
    lines.append("\n=== ۲. عملکرد ساعتی اختصاصی خرید دوطرفه روی $0.35 (نقطه سربه‌سر: 53.85% | مرتب بر اساس درصد هر دو سمت) ===")
    lines.append(df_h35.to_string(index=False))

    report_text = "\n".join(lines)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_text)
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "report"], required=True)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=6)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--end-ts", type=int, default=0)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()

    if args.mode == "fetch":
        end_ts = args.end_ts if args.end_ts > 0 else ((int(time.time()) // 300) * 300 - 600)
        asyncio.run(run_fetch_chunk(args.chunk, args.total_chunks, args.days, end_ts))
    else:
        run_merge_and_report(args.chunks_dir, args.csv)
