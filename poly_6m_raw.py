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
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

# ===================== تنظیمات دانلود موازی ۶ سروره =====================
CONCURRENCY_PASS1 = 12       # ۱۲ کارگر روی هر سرور (مجموعاً ۷۲ کارگر با ۶ IP مجزا)
CONCURRENCY_PASS2 = 6        # دور دوم آرام برای گرفتن کندل‌های خطادار 429
MAX_TRADE_PAGES = 10         # تا ۱۰,۰۰۰ معامله در هر کندل (ضد باگ برش)
MIN_QUEUE_SHARES = 15.0      # حداقل حجم معامله‌شده روی لیمیت برای تایید پر شدن در صف
SHARES = 5.0                 # حجم پایه گزارش (۵ سهم روی $0.01)

FINAL_CSV = "poly_6m_full_raw.csv"
REPORT_TXT = "report_6m.txt"
# ========================================================================

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
TZ_NY = ZoneInfo("America/New_York")
TZ_IR = ZoneInfo("Asia/Tehran")
CSV_FIELDS = ["ts", "status", "winner_idx", "f0_01c", "f1_01c", "f0_02c", "f1_02c", "trades_cnt"]


def utc_hour_to_iran_1h(h_utc: int) -> str:
    s = (h_utc * 60 + 210) % 1440
    e = (s + 60) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def utc_hour_to_iran_2h(h_utc: int) -> str:
    s = (h_utc * 60 + 210) % 1440
    e = (s + 120) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


def ny_2h_iran_labels(h_ny: int):
    d_w = datetime(2026, 12, 1, h_ny, 0, tzinfo=TZ_NY).astimezone(TZ_IR)
    d_w_e = datetime.fromtimestamp(d_w.timestamp() + 7200, tz=TZ_IR)
    d_s = datetime(2027, 6, 1, h_ny, 0, tzinfo=TZ_NY).astimezone(TZ_IR)
    d_s_e = datetime.fromtimestamp(d_s.timestamp() + 7200, tz=TZ_IR)
    return (
        f"{d_w.strftime('%H:%M')}-{d_w_e.strftime('%H:%M')}",
        f"{d_s.strftime('%H:%M')}-{d_s_e.strftime('%H:%M')}",
        f"{h_ny:02d}:00-{(h_ny + 2) % 24:02d}:00",
    )


def pearson_safe(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    return pearson_safe(rx, ry)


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


async def fetch_raw_candle(session: aiohttp.ClientSession, window_ts: int):
    nf_row = {"ts": window_ts, "status": "NF", "winner_idx": -1, "f0_01c": 0, "f1_01c": 0, "f0_02c": 0, "f1_02c": 0, "trades_cnt": 0}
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

    filled = {0: {0.01: False, 0.02: False}, 1: {0.01: False, 0.02: False}}
    cum_vol = {0: {0.01: 0.0, 0.02: 0.0}, 1: {0.01: 0.0, 0.02: 0.0}}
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
            if p > 0.025 or p <= 0.0:
                continue
            sz = float(t.get("size") or t.get("shares") or t.get("amount") or 5.0)
            s_idx = side_map.get(str(t.get("outcome", "")).upper())
            if s_idx is None:
                s_idx = side_map.get(str(t.get("token_id") or t.get("asset") or ""))
            if s_idx not in (0, 1):
                continue

            for ep in (0.01, 0.02):
                if not filled[s_idx][ep]:
                    if p < (ep - 1e-6):
                        filled[s_idx][ep] = True
                    elif p <= (ep + 1e-6):
                        cum_vol[s_idx][ep] += sz
                        if cum_vol[s_idx][ep] >= MIN_QUEUE_SHARES:
                            filled[s_idx][ep] = True

        if filled[0][0.01] and filled[1][0.01]:
            break

        pag = js.get("pagination", {}) if isinstance(js, dict) else {}
        cursor = pag.get("next_cursor")
        if not cursor or not pag.get("has_more"):
            break
    else:
        if not (filled[0][0.01] and filled[1][0.01]) and cursor:
            return {"ts": window_ts, "status": "TRUNC", "winner_idx": winner_idx, "f0_01c": 0, "f1_01c": 0, "f0_02c": 0, "f1_02c": 0, "trades_cnt": trades_cnt}

    if trades_cnt == 0:
        return nf_row

    return {
        "ts": window_ts,
        "status": "OK",
        "winner_idx": winner_idx,
        "f0_01c": 1 if filled[0][0.01] else 0,
        "f1_01c": 1 if filled[1][0.01] else 0,
        "f0_02c": 1 if filled[0][0.02] else 0,
        "f1_02c": 1 if filled[1][0.02] else 0,
        "trades_cnt": trades_cnt,
    }


async def run_pass(session, ts_list: list, out_csv: str, concurrency: int, label: str):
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
            res = await fetch_raw_candle(session, t_val)
            st["done"] += 1
            if res == "RETRY":
                retry_list.append(t_val)
                st["retry"] += 1
            else:
                buffer.append(res)
                if res["status"] == "OK":
                    st["ok"] += 1
                    w = res["winner_idx"]
                    if (w == 0 and res["f0_01c"] == 1) or (w == 1 and res["f1_01c"] == 1):
                        st["wins"] += 1
                if len(buffer) >= 200:
                    batch = buffer[:]
                    buffer.clear()
                    append_rows_csv(out_csv, batch)
            q.task_done()

    async def logger():
        while not stop_ev.is_set():
            await asyncio.sleep(25.0)
            el = max(1.0, time.time() - t_s)
            rate = st["done"] / el
            rem = (total - st["done"]) / max(0.05, rate) / 60.0
            print(
                f"[{label}] {st['done']:,}/{total:,} ({st['done']/max(1,total)*100:5.1f}%) | "
                f"OK: {st['ok']:,} | Wins(1c): {st['wins']} | Retry: {st['retry']} | "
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
        print(f"\n[{label}] توقف ایمن دریافت شد؛ ذخیره داده‌های جمع‌شده...", flush=True)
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
        print(f"[Chunk {chunk_id}] بازه خالی است.", flush=True)
        return

    dt_a = datetime.fromtimestamp(my_ts[0], tz=timezone.utc).strftime("%Y-%m-%d")
    dt_b = datetime.fromtimestamp(my_ts[-1], tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"[Chunk {chunk_id}/{total_chunks-1}] بازه UTC: {dt_a} تا {dt_b} | تعداد کندل: {len(my_ts):,}", flush=True)

    random.Random(100 + chunk_id).shuffle(my_ts)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY_PASS1 + 6, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        retry_1, stopped = await run_pass(session, my_ts, out_csv, CONCURRENCY_PASS1, f"C{chunk_id}-Pass1")
        if retry_1 and not stopped:
            print(f"[Chunk {chunk_id}] شروع دور ۲ آرام روی {len(retry_1):,} کندل خطادار...", flush=True)
            retry_2, _ = await run_pass(session, retry_1, out_csv, CONCURRENCY_PASS2, f"C{chunk_id}-Pass2")
            print(f"[Chunk {chunk_id}] پایان کامل در {(time.time()-t0)/60:.1f} دقیقه | خطای نهایی: {len(retry_2)}", flush=True)
        else:
            print(f"[Chunk {chunk_id}] پایان در {(time.time()-t0)/60:.1f} دقیقه", flush=True)


def build_24h_vectors(sub_df: pd.DataFrame):
    """استخراج بردار ۲۴ ساعته بر اساس ساعت خام UTC (بدون هیچ تغییری بابت ساعت تابستانی/زمستانی)"""
    cnt = np.zeros(24, dtype=float)
    wins = np.zeros(24, dtype=float)
    pnl = np.zeros(24, dtype=float)
    cost = np.zeros(24, dtype=float)
    for h in range(24):
        g = sub_df[sub_df["utc_hour"] == h]
        cnt[h] = len(g)
        wins[h] = float(g["win_01c"].sum())
        pnl[h] = float(g["pnl_01c"].sum())
        cost[h] = float(g["cost_01c"].sum())
    wr_1h = np.divide(wins, cnt, out=np.zeros_like(wins), where=cnt > 0) * 100.0
    # نسخه هموارشده ۲ ساعته برای حذف نویز ساعت‌های تکی در تست همبستگی
    cnt_2h = cnt + np.roll(cnt, -1)
    wins_2h = wins + np.roll(wins, -1)
    wr_2h = np.divide(wins_2h, cnt_2h, out=np.zeros_like(wins_2h), where=cnt_2h > 0) * 100.0
    return cnt, wins, wr_1h, wr_2h, pnl, cost


def eval_hours_set(sub_df: pd.DataFrame, hours_set: set):
    g = sub_df[sub_df["utc_hour"].isin(hours_set)]
    n = len(g)
    if n == 0:
        return dict(n=0, w=0, wr=0.0, pnl=0.0, roi=0.0, mo=0.0)
    w = int(g["win_01c"].sum())
    net = float(g["pnl_01c"].sum())
    c = float(g["cost_01c"].sum())
    mo = (net / n) * (len(hours_set) * 12.0 * 30.0)
    return dict(n=n, w=w, wr=round(w / n * 100.0, 2), pnl=round(net, 1), roi=round(net / c * 100.0, 1) if c > 0 else 0.0, mo=round(mo, 1))


def run_merge_and_report(chunks_dir: str, single_csv: str = ""):
    if single_csv and os.path.exists(single_csv):
        raw = pd.read_csv(single_csv).drop_duplicates(subset=["ts"], keep="last")
        src_desc = single_csv
    else:
        files = sorted(glob.glob(os.path.join(chunks_dir, "chunk_*.csv")))
        if not files:
            files = sorted(glob.glob("chunk_*.csv"))
        if not files:
            raise FileNotFoundError("هیچ فایل chunk_*.csv برای ادغام پیدا نشد!")
        dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
        raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["ts"], keep="last")
        raw = raw.sort_values("ts").reset_index(drop=True)
        raw.to_csv(FINAL_CSV, index=False)
        src_desc = f"ادغام {len(files)} سرور موازی"

    ok = raw[raw["status"] == "OK"].copy().reset_index(drop=True)
    nf_cnt = int((raw["status"] == "NF").sum())
    tr_cnt = int((raw["status"] == "TRUNC").sum())

    w = ok["winner_idx"].values
    for tag, ep in [("01c", 0.01), ("02c", 0.02)]:
        f0 = ok[f"f0_{tag}"].values == 1
        f1 = ok[f"f1_{tag}"].values == 1
        ok[f"filled_{tag}"] = (f0 | f1).astype(int)
        ok[f"cost_{tag}"] = (f0.astype(float) + f1.astype(float)) * (SHARES * ep)
        ok[f"payout_{tag}"] = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
        ok[f"pnl_{tag}"] = ok[f"payout_{tag}"] - ok[f"cost_{tag}"]
        ok[f"win_{tag}"] = (ok[f"pnl_{tag}"] > 0).astype(int)

    df = ok[ok["filled_01c"] == 1].copy().reset_index(drop=True)
    if df.empty:
        print("[!] دیتای پرشده‌ای برای تحلیل وجود ندارد.")
        return

    # استخراج هم‌زمان ساعت خام UTC (بدون تغییر فصلی) و برچسب فصل (EDT تابستان در برابر EST زمستان/نوامبر)
    utc_h, ny_h, months, tz_ny, ir_half, weekdays = [], [], [], [], [], []
    for ts in df["ts"].values:
        dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_ny = dt_utc.astimezone(TZ_NY)
        utc_h.append(dt_utc.hour)
        ny_h.append(dt_ny.hour)
        months.append(dt_utc.strftime("%Y-%m"))
        tz_ny.append(dt_ny.tzname())  # EDT = ماه‌های تابستانی آمریکا | EST = نوامبر به بعد (زمستان)
        ir_half.append("Iran_:00-:30" if dt_utc.minute >= 30 else "Iran_:30-:00")
        weekdays.append(dt_utc.strftime("%a"))

    df["utc_hour"] = utc_h
    df["ny_hour"] = ny_h
    df["month"] = months
    df["tz_ny"] = tz_ny
    df["ir_half"] = ir_half
    df["weekday"] = weekdays

    df_sum = df[df["tz_ny"] == "EDT"].copy()  # دوره تابستانی آمریکا (قبل از ۱ نوامبر)
    df_win = df[df["tz_ny"] == "EST"].copy()  # دوره زمستانی آمریکا (نوامبر و دسامبر)

    dt_first = datetime.fromtimestamp(int(df["ts"].min()), tz=timezone.utc).strftime("%Y-%m-%d")
    dt_last = datetime.fromtimestamp(int(df["ts"].max()), tz=timezone.utc).strftime("%Y-%m-%d")
    n_tot, w_tot = len(df), int(df["win_01c"].sum())
    pnl_tot, cost_tot = float(df["pnl_01c"].sum()), float(df["cost_01c"].sum())

    lines = []
    lines.append("=" * 116)
    lines.append(f"🔬 گزارش خام ۶ ماهه + آزمون علمی «تغییر ساعت تابستانی/زمستانی» ({dt_first} تا {dt_last} | {src_desc})")
    lines.append(f"کندل سالم پرشده(1c): {n_tot:,} (تابستان EDT: {len(df_sum):,} | زمستان/نوامبر EST: {len(df_win):,}) | NF: {nf_cnt:,} | TRUNC: {tr_cnt:,}")
    lines.append(f"کل ۲۴ ساعت روی $0.01 (۵ سهم): {w_tot:,} برد ({w_tot/n_tot*100:.2f}%) | سود کل: ${pnl_tot:+.1f} | ROI: {pnl_tot/cost_tot*100:+.1f}%")
    lines.append("=" * 116)

    # =================== بخش ۱: جدول خام ۲۴ ساعته بدون هیچ تغییر ساعت (مقایسه مستقیم تابستان و نوامبر) ===================
    if len(df_sum) >= 200 and len(df_win) >= 200:
        c_s, w_s, wr_s_1h, wr_s_2h, pnl_s, _ = build_24h_vectors(df_sum)
        c_w, w_w, wr_w_1h, wr_w_2h, pnl_w, _ = build_24h_vectors(df_win)

        # مرتب‌سازی از 00:30 تا 23:30 به وقت ثابت ایران (UTC+3:30)
        utc_order_ir = sorted(range(24), key=lambda h: (h * 60 + 210) % 1440)
        raw24_rows = []
        for h in utc_order_ir:
            h_prev = (h - 1) % 24  # ساعت ۱ ساعت زودتر در تابستان (برای مقایسه چشمی DST)
            raw24_rows.append({
                "Iran_Fixed": utc_hour_to_iran_1h(h),
                "UTC": f"{h:02d}h",
                "Winter_EST(W/N)": f"{int(w_w[h]):2d}/{int(c_w[h]):<4d}",
                "Winter_WR%": round(wr_w_1h[h], 2),
                "Sum_SameHr(W/N)": f"{int(w_s[h]):2d}/{int(c_s[h]):<4d}",
                "Sum_Same_WR%": round(wr_s_1h[h], 2),
                "Sum_1hEarlier_WR%": round(wr_s_1h[h_prev], 2),
                "Total_WR%": round((w_w[h] + w_s[h]) / max(1, c_w[h] + c_s[h]) * 100.0, 2),
            })
        lines.append("\n=== ۱. جدول خام ۲۴ ساعته به وقت ثابت ایران (بدون فرض DST) — مقایسه مستقیم نوامبر با تابستان ===")
        lines.append("   [راهنما: ستون Winter_WR% را یک‌بار با Sum_Same_WR% (ساعت ثابت) و یک‌بار با Sum_1hEarlier_WR% (شیفت ۱ ساعته DST) مقایسه کنید]")
        lines.append(pd.DataFrame(raw24_rows).to_string(index=False))

        # =================== بخش ۲: آزمون ریاضی همبستگی شیفت ساعت (Lag = -2 تا +2) ===================
        # نکته ریاضی: np.roll(wr_s, +1)[h] برابر با wr_s[h-1] است -> یعنی ساعت 17:00 UTC تابستان (13:00 EDT) مقابل 18:00 UTC زمستان (13:00 EST)
        lag_rows = []
        lag_scores = {}
        lag_desc = {
            -2: "کنترل (-2 ساعت)",
            -1: "کنترل جهت عکس (-1 ساعت)",
            0:  "⭐ مدل الف: ساعت ثابت ایران/UTC (بدون تغییر تابستانی)",
            1:  "⭐ مدل ب: ساعت محلی نیویورک/DST (تابستان ۱ ساعت زودتر در ایران)",
            2:  "کنترل (+2 ساعت)",
        }
        for lag in [-2, -1, 0, 1, 2]:
            s1_shifted = np.roll(wr_s_1h, lag)
            s2_shifted = np.roll(wr_s_2h, lag)
            r1 = pearson_safe(s1_shifted, wr_w_1h)
            sp1 = spearman_safe(s1_shifted, wr_w_1h)
            r2 = pearson_safe(s2_shifted, wr_w_2h)
            sp2 = spearman_safe(s2_shifted, wr_w_2h)
            lag_scores[lag] = (r1, r2, sp2)
            lag_rows.append({
                "Shift_Lag": f"{lag:+d}h",
                "Hypothesis": lag_desc[lag],
                "1h_Pearson": round(r1, 3),
                "1h_Spearman": round(sp1, 3),
                "2h_Pearson": round(r2, 3),
                "2h_Spearman": round(sp2, 3),
            })
        lines.append("\n=== ۲. آزمون علمی شیفت ساعت: آیا الگوی بازار واقعاً در تابستان ۱ ساعت جابه‌جا می‌شود؟ ===")
        lines.append("   [عدد مثبت بزرگ‌تر در 2h_Pearson و 1h_Pearson یعنی انطباق قوی‌تر بین الگوی تابستان و نوامبر]")
        lines.append(pd.DataFrame(lag_rows).to_string(index=False))

        # =================== بخش ۳: آزمون عملی انتقال سود (Cross-Season Transfer Test) ===================
        # الف) ۶ ساعت برتر نوامبر -> تست روی تابستان (بدون تغییر ساعت در برابر ۱ ساعت زودتر)
        top6_win = set(np.argsort(wr_w_1h)[-6:].tolist())
        top6_win_dst = {(h - 1) % 24 for h in top6_win}

        # ب) ۶ ساعت برتر تابستان -> تست روی نوامبر (بدون تغییر ساعت در برابر ۱ ساعت دیرتر)
        top6_sum = set(np.argsort(wr_s_1h)[-6:].tolist())
        top6_sum_dst = {(h + 1) % 24 for h in top6_sum}

        w2s_fixed = eval_hours_set(df_sum, top6_win)
        w2s_dst = eval_hours_set(df_sum, top6_win_dst)
        s2w_fixed = eval_hours_set(df_win, top6_sum)
        s2w_dst = eval_hours_set(df_win, top6_sum_dst)

        xfer_rows = [
            {"Test_Direction": "۱) ۶ ساعت برتر نوامبر -> اجرا در تابستان", "Clock_Rule": "مدل الف: ساعت ثابت ایران/UTC (0h)", "Candles": w2s_fixed["n"], "Wins": w2s_fixed["w"], "WR_%": w2s_fixed["wr"], "PnL($)": w2s_fixed["pnl"], "ROI_%": w2s_fixed["roi"], "Est_Mo($)": w2s_fixed["mo"]},
            {"Test_Direction": "۱) ۶ ساعت برتر نوامبر -> اجرا در تابستان", "Clock_Rule": "مدل ب: شیفت تابستانی آمریکا (-1h ایران)", "Candles": w2s_dst["n"], "Wins": w2s_dst["w"], "WR_%": w2s_dst["wr"], "PnL($)": w2s_dst["pnl"], "ROI_%": w2s_dst["roi"], "Est_Mo($)": w2s_dst["mo"]},
            {"Test_Direction": "۲) ۶ ساعت برتر تابستان -> اجرا در نوامبر", "Clock_Rule": "مدل الف: ساعت ثابت ایران/UTC (0h)", "Candles": s2w_fixed["n"], "Wins": s2w_fixed["w"], "WR_%": s2w_fixed["wr"], "PnL($)": s2w_fixed["pnl"], "ROI_%": s2w_fixed["roi"], "Est_Mo($)": s2w_fixed["mo"]},
            {"Test_Direction": "۲) ۶ ساعت برتر تابستان -> اجرا در نوامبر", "Clock_Rule": "مدل ب: شیفت زمستانی آمریکا (+1h ایران)", "Candles": s2w_dst["n"], "Wins": s2w_dst["w"], "WR_%": s2w_dst["wr"], "PnL($)": s2w_dst["pnl"], "ROI_%": s2w_dst["roi"], "Est_Mo($)": s2w_dst["mo"]},
        ]
        lines.append("\n=== ۳. آزمون عملی سود: بهترین ساعات یک فصل در فصل مقابل با کدام قانون ساعت پول بیشتری می‌سازند؟ ===")
        lines.append(pd.DataFrame(xfer_rows).to_string(index=False))

        # جمع‌بندی خودکار برنده بین ساعت ثابت و ساعت DST
        avg_fixed_wr = (w2s_fixed["wr"] + s2w_fixed["wr"]) / 2.0
        avg_dst_wr = (w2s_dst["wr"] + s2w_dst["wr"]) / 2.0
        r_fixed, r_dst = lag_scores[0][1], lag_scores[1][1]
        lines.append("\n>>> حکم خودکار آزمون ساعت تابستانی/زمستانی:")
        lines.append(f"    • مدل الف (ساعت ثابت ایران/UTC): همبستگی 2h = {r_fixed:+.3f} | میانگین وین‌ریت انتقال فصل = {avg_fixed_wr:.2f}%")
        lines.append(f"    • مدل ب (شیفت ۱ ساعته DST آمریکا): همبستگی 2h = {r_dst:+.3f} | میانگین وین‌ریت انتقال فصل = {avg_dst_wr:.2f}%")
        if (r_dst > r_fixed + 0.05) and (avg_dst_wr > avg_fixed_wr):
            lines.append("    ✅ نتیجه: بازار واقعاً از «ساعت محلی نیویورک (DST)» تبعیت می‌کند؛ در تابستان ساعت اجرا ۱ ساعت زودتر به وقت ایران می‌شود.")
        elif (r_fixed > r_dst + 0.05) and (avg_fixed_wr > avg_dst_wr):
            lines.append("    ✅ نتیجه: بازار از «ساعت ثابت جهانی (UTC/ایران)» تبعیت می‌کند؛ مردم کاری به تغییر ساعت ندارند و ساعت ایران در کل سال ثابت می‌ماند!")
        else:
            lines.append("    ⚖️ نتیجه: اختلاف دو مدل کم یا ترکیبی است (مثلاً ساعات آسیا ثابت و ساعات آمریکا با DST جابه‌جا می‌شوند) — هر دو جدول پایین را مقایسه کنید.")

    # =================== بخش ۴: بهترین بازه‌های ۲ ساعته در مدل الف (ساعت ثابت ایران / بدون DST) ===================
    def build_2h_table(hour_col: str, mode: str):
        rows = []
        for h in range(24):
            sub = df[df[hour_col].isin([h, (h + 1) % 24])]
            if len(sub) < 50:
                continue
            s_edt, s_est = sub[sub["tz_ny"] == "EDT"], sub[sub["tz_ny"] == "EST"]
            n, wins = len(sub), int(sub["win_01c"].sum())
            net, cost = float(sub["pnl_01c"].sum()), float(sub["cost_01c"].sum())
            p_edt = float(s_edt["pnl_01c"].sum()) if len(s_edt) > 0 else 0.0
            p_est = float(s_est["pnl_01c"].sum()) if len(s_est) > 0 else 0.0
            std = float(np.std(sub["pnl_01c"].values, ddof=1)) if n > 1 else 0.0
            t_st = (float(np.mean(sub["pnl_01c"].values)) / (std / math.sqrt(n))) if std > 0 else 0.0
            mo_avg = (net / n) * (24.0 * 30.0)
            stable = 1 if (p_edt > 0 and p_est > 0) else 0

            if mode == "FIXED_UTC":
                lbl_1 = utc_hour_to_iran_2h(h)
                lbl_2 = f"{h:02d}:00-{(h+2)%24:02d}:00 UTC"
                rows.append({
                    "Iran_AllYear": lbl_1, "UTC_2h": lbl_2,
                    "Candles": n, "Wins": wins, "WR_%": round(wins / n * 100.0, 2),
                    "Total_PnL": round(net, 1), "Mo_Avg($)": round(mo_avg, 1),
                    "ROI_%": round(net / cost * 100.0, 1),
                    "Summer_EDT": round(p_edt, 1), "Winter_EST": round(p_est, 1),
                    "t_stat": round(t_st, 2),
                    "Status": "⭐ هردوفصل" if stable else ("✅ مثبت" if net > 0 else "❌ منفی"),
                    "_h1": h, "_h2": (h + 1) % 24, "_st": stable,
                })
            else:
                ir_w, ir_s, ny_lbl = ny_2h_iran_labels(h)
                rows.append({
                    "Iran_Winter": ir_w, "Iran_Summer": ir_s, "NY_2h": ny_lbl,
                    "Candles": n, "Wins": wins, "WR_%": round(wins / n * 100.0, 2),
                    "Total_PnL": round(net, 1), "Mo_Avg($)": round(mo_avg, 1),
                    "ROI_%": round(net / cost * 100.0, 1),
                    "Summer_EDT": round(p_edt, 1), "Winter_EST": round(p_est, 1),
                    "t_stat": round(t_st, 2),
                    "Status": "⭐ هردوفصل" if stable else ("✅ مثبت" if net > 0 else "❌ منفی"),
                    "_h1": h, "_h2": (h + 1) % 24, "_st": stable,
                })
        return pd.DataFrame(rows).sort_values(by=["_st", "t_stat", "Total_PnL"], ascending=False).reset_index(drop=True)

    df_fixed_2h = build_2h_table("utc_hour", "FIXED_UTC")
    df_dst_2h = build_2h_table("ny_hour", "NY_DST")

    lines.append("\n=== ۴-الف) بهترین بازه‌های ۲ ساعته در «مدل الف: ساعت ثابت ایران در کل سال (بدون تغییر DST)» ===")
    lines.append(df_fixed_2h.drop(columns=["_h1", "_h2", "_st"]).head(12).to_string(index=False))

    lines.append("\n=== ۴-ب) بهترین بازه‌های ۲ ساعته در «مدل ب: ساعت محلی نیویورک (با تغییر ۱ ساعته DST)» ===")
    lines.append(df_dst_2h.drop(columns=["_h1", "_h2", "_st"]).head(12).to_string(index=False))

    # =================== بخش ۵: مقایسه نهایی ۳ بازه برتر غیرهم‌پوشان در هر دو مدل ===================
    def pick_top3(df_t, hour_col, name_col):
        chosen_h, names = set(), []
        for _, r in df_t.iterrows():
            hrs = {int(r["_h1"]), int(r["_h2"])}
            if not (hrs & chosen_h):
                chosen_h |= hrs
                names.append(r[name_col])
            if len(names) == 3:
                break
        sub = df[df[hour_col].isin(chosen_h)]
        n, wins = len(sub), int(sub["win_01c"].sum())
        net, cost = float(sub["pnl_01c"].sum()), float(sub["cost_01c"].sum())
        std = float(np.std(sub["pnl_01c"].values, ddof=1)) if n > 1 else 0.0
        t_st = (float(np.mean(sub["pnl_01c"].values)) / (std / math.sqrt(n))) if std > 0 else 0.0
        m_pos = int((sub.groupby("month")["pnl_01c"].sum() > 0).sum())
        m_tot = int(sub["month"].nunique())
        mo_ideal = (net / n) * (72.0 * 30.0)
        mo_20 = ((wins * 0.80 * SHARES - cost) / n) * (72.0 * 30.0)
        return {
            "Model": f"{'ثابت ایران' if hour_col=='utc_hour' else 'DST نیویورک'}: {' | '.join(names)}",
            "Candles": n, "Wins": wins, "WR_%": round(wins / n * 100.0, 2),
            "Total_PnL": f"${net:+.1f}", "Mo_Ideal": f"${mo_ideal:+.1f}", "Mo_20%Miss": f"${mo_20:+.1f}",
            "ROI_%": round(net / cost * 100.0, 1), "Green_Mo": f"{m_pos}/{m_tot}", "t_stat": round(t_st, 2),
        }

    lines.append("\n=== ۵. دوئل نهایی ۳ بازه برتر غیرهم‌پوشان: مدل ساعت ثابت ایران در برابر مدل DST نیویورک ===")
    lines.append(pd.DataFrame([
        pick_top3(df_fixed_2h, "utc_hour", "Iran_AllYear"),
        pick_top3(df_dst_2h, "ny_hour", "Iran_Winter"),
    ]).to_string(index=False))

    # =================== بخش ۶: آزمون قانون :00-:30 ایران + روزهای هفته ===================
    a, b = df[df["ir_half"] == "Iran_:00-:30"], df[df["ir_half"] == "Iran_:30-:00"]
    p1, p2 = a["win_01c"].mean(), b["win_01c"].mean()
    pp = (a["win_01c"].sum() + b["win_01c"].sum()) / len(df)
    z_h = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / len(a) + 1 / len(b)))
    lines.append("\n=== ۶. آزمون قانون نیم‌ساعت اول ایران (:00-:30) و تفکیک روزهای هفته (کل ۶ ماه) ===")
    lines.append(f"• :00-:30 ایران: {int(a['win_01c'].sum()):,}/{len(a):,} ({p1*100:.2f}%) | "
                 f":30-:00 ایران: {int(b['win_01c'].sum()):,}/{len(b):,} ({p2*100:.2f}%) | z-score: {z_h:+.2f}")

    day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    d_grp = df.groupby("weekday").agg(
        Candles=("filled_01c", "sum"),
        Wins=("win_01c", "sum"),
        Cost=("cost_01c", lambda x: round(x.sum(), 1)),
        Net_PnL=("pnl_01c", lambda x: round(x.sum(), 1)),
    ).reindex([d for d in day_order if d in df["weekday"].unique()])
    d_grp["WR_%"] = (d_grp["Wins"] / d_grp["Candles"] * 100.0).round(2)
    d_grp["ROI_%"] = (d_grp["Net_PnL"] / d_grp["Cost"] * 100.0).round(1)
    lines.append(d_grp.to_string())

    report_text = "\n".join(lines)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_text)
    print("\n" + report_text, flush=True)
    print(f"\n✅ گزارش نهایی آماده شد: {REPORT_TXT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "report"], required=True)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=6)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--end-ts", type=int, default=0)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--csv", type=str, default="")
    args = parser.parse_args()

    if args.mode == "fetch":
        end_ts = args.end_ts if args.end_ts > 0 else ((int(time.time()) // 300) * 300 - 600)
        asyncio.run(run_fetch_chunk(args.chunk, args.total_chunks, args.days, end_ts))
    else:
        run_merge_and_report(args.chunks_dir, args.csv)
