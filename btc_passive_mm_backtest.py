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

LEVELS = [0.49, 0.48, 0.47, 0.46, 0.45, 0.42, 0.40, 0.35, 0.30, 0.20, 0.10, 0.05, 0.01]
CONCURRENCY = 12
MAX_PAGES = 12
TZ_IR = timezone(timedelta(hours=3, minutes=30))
BEST4_SLOTS = [(30, 150), (210, 330), (450, 570), (930, 1050)]

CSV_FIELDS = ["ts", "winner_idx", "trades_cnt", "truncated", "min_up", "min_dn"]
for _lv in LEVELS:
    _tag = f"{int(round(_lv * 100)):02d}"
    CSV_FIELDS.extend([f"v_up_{_tag}", f"v_dn_{_tag}"])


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
                    await asyncio.sleep(0.8 * (attempt + 1) + random.uniform(0.1, 0.4))
                    continue
                if resp.status in (400, 404):
                    return None
        except Exception:
            await asyncio.sleep(0.4 * (attempt + 1))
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
        p_up = float(prices[up_idx])
        p_dn = float(prices[dn_idx])
    except Exception:
        return None

    if p_up > 0.9:
        winner_idx = 0
    elif p_dn > 0.9:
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
                # فقط معاملات از لحظه باز شدن کندل به بعد (برای حذف نویز قبل از شروع)
                if t_ts > 0 and t_ts < ts - 2:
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
                pts.append((up_p, sz))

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
        pts = [(up_p, sz / 2.0) for up_p, sz in pts]

    if not pts:
        return None

    up_arr = np.array([x[0] for x in pts], dtype=np.float64)
    dn_arr = 1.0 - up_arr
    sz_arr = np.array([x[1] for x in pts], dtype=np.float64)

    row = {
        "ts": ts,
        "winner_idx": winner_idx,
        "trades_cnt": len(pts),
        "truncated": trunc,
        "min_up": round(float(up_arr.min()), 4),
        "min_dn": round(float(dn_arr.min()), 4),
    }
    for lv in LEVELS:
        tag = f"{int(round(lv * 100)):02d}"
        row[f"v_up_{tag}"] = round(float(sz_arr[up_arr <= lv + 0.0005].sum()), 1)
        row[f"v_dn_{tag}"] = round(float(sz_arr[dn_arr <= lv + 0.0005].sum()), 1)
    return row


async def run_fetch(days: int, chunk_id: int, total_chunks: int):
    out_csv = f"mm_chunk_{chunk_id}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    now_ts = int(time.time())
    end_ts = ((now_ts // 300) - 2) * 300
    start_ts = end_ts - days * 86400
    all_ts = list(range(start_ts, end_ts + 1, 300))
    my_ts = [t for i, t in enumerate(all_ts) if i % total_chunks == chunk_id]
    print(f"[Chunk {chunk_id}/{total_chunks-1}] تعداد کندل برای دانلود: {len(my_ts)}", flush=True)

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 6, ssl=False)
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
            if done % 100 == 0 or done == len(my_ts):
                rate = done / max(1.0, time.time() - t0)
                print(f"  [Chunk {chunk_id}] {done}/{len(my_ts)} | سالم: {ok_cnt} | {rate:.1f} c/s", flush=True)
            return res

        for i in range(0, len(my_ts), 80):
            batch = await asyncio.gather(*(worker(t) for t in my_ts[i : i + 80]))
            rows = [r for r in batch if r is not None]
            if rows:
                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerows(rows)


def simulate_level(df: pd.DataFrame, lv: float, mode: str, shares: float = 5.0, min_vol: float = 10.0):
    """شبیه‌سازی دقیق خرید دوطرفه بدون کنسل روی سطح قیمتی lv"""
    tag = f"{int(round(lv * 100)):02d}"
    w = df["winner_idx"].values

    if mode == "touch":
        # خوش‌بینانه: لمس قیمت با حداقل حجم min_vol
        f_up = (df["min_up"].values <= lv + 0.0005) & (df[f"v_up_{tag}"].values >= min_vol)
        f_dn = (df["min_dn"].values <= lv + 0.0005) & (df[f"v_dn_{tag}"].values >= min_vol)
    else:
        # واقع‌بینانه: عبور کامل قیمت به ۱ سنت پایین‌تر (تضمین پر شدن صف)
        if lv <= 0.011:
            # برای $0.01 پایین‌تر وجود ندارد؛ شرط حجم بالا (>=200 سهم) می‌گذاریم
            f_up = (df["min_up"].values <= 0.0105) & (df["v_up_01"].values >= 200.0)
            f_dn = (df["min_dn"].values <= 0.0105) & (df["v_dn_01"].values >= 200.0)
        else:
            f_up = df["min_up"].values <= (lv - 0.0095)
            f_dn = df["min_dn"].values <= (lv - 0.0095)

    active = f_up | f_dn
    n_act = int(active.sum())
    if n_act < 50:
        return None

    both = f_up & f_dn
    only_win = (f_up & (~f_dn) & (w == 0)) | (f_dn & (~f_up) & (w == 1))
    only_lose = (f_up & (~f_dn) & (w == 1)) | (f_dn & (~f_up) & (w == 0))

    cost = (f_up.astype(float) + f_dn.astype(float)) * lv * shares
    payout = ((f_up & (w == 0)).astype(float) + (f_dn & (w == 1)).astype(float)) * shares
    pnl = payout - cost

    # محاسبه آمار فقط روی کل کندل‌ها (مرتب‌شده زمانی)
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum))
    min_eq = float(np.min(np.insert(cum, 0, 0.0)))

    # طولانی‌ترین رشته باخت پشت‌سرهم
    max_ls = cur_ls = 0
    for val in pnl[active]:
        if val < 0:
            cur_ls += 1
            if cur_ls > max_ls:
                max_ls = cur_ls
        else:
            cur_ls = 0

    tot_cost = float(cost.sum())
    tot_pnl = float(pnl.sum())
    roi = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

    act_pnl = pnl[active]
    std = float(np.std(act_pnl, ddof=1)) if n_act > 1 else 0.0
    t_st = float(np.mean(act_pnl) / (std / math.sqrt(n_act))) if std > 0 else 0.0

    # تعداد سهم پرشده برای تخمین اینکه چقدر Maker Rebate لازم است تا سربه‌سر شود
    filled_shares = float((f_up.astype(float) + f_dn.astype(float)).sum() * shares)
    pnl_per_share_c = (tot_pnl / filled_shares * 100.0) if filled_shares > 0 else 0.0

    total_days = max(1.0, (df["ts"].max() - df["ts"].min()) / 86400.0)
    mo_pnl = tot_pnl / total_days * 30.0
    wk_pnl = tot_pnl / total_days * 7.0

    both_pct = float(both.sum() / n_act * 100.0)
    be_pct = lv / (1.0 - lv) * 100.0

    return {
        "Level": f"${lv:.2f}",
        "Active": n_act,
        "Both%": round(both_pct, 2),
        "BE%": round(be_pct, 2),
        "Gap%": f"{both_pct - be_pct:+.2f}%",
        "1SideLose%": round(float(only_lose.sum() / n_act * 100.0), 2),
        "ROI%": round(roi, 2),
        "c/Share": f"{pnl_per_share_c:+.2f}c",
        "Wk_5sh": f"${wk_pnl:+.1f}",
        "Mo_5sh": f"${mo_pnl:+.0f}",
        "MDD($)": round(mdd, 1),
        "MinEq($)": round(min_eq, 1),
        "MaxLoseStr": max_ls,
        "t_stat": round(t_st, 2),
    }


def run_analyze(chunks_dir: str, out_txt: str):
    files = sorted(glob.glob(os.path.join(chunks_dir, "mm_chunk_*.csv")))
    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    if not dfs:
        print("[!] دیتایی یافت نشد.", flush=True)
        return

    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["ts"], keep="last")
    df = df.sort_values("ts").reset_index(drop=True)
    df.to_csv("poly_passive_mm_raw.csv", index=False)

    dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in df["ts"].values]
    dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
    ir_mod = np.array([d.hour * 60 + d.minute for d in dt_ir])
    in_b4 = np.zeros(len(df), dtype=bool)
    for ms, me in BEST4_SLOTS:
        in_b4 |= (ir_mod >= ms) & (ir_mod < me)
    df["in_best4"] = in_b4

    d_start = dt_utc[0].strftime("%Y-%m-%d")
    d_end = dt_utc[-1].strftime("%Y-%m-%d")
    total_days = max(1.0, (df["ts"].max() - df["ts"].min()) / 86400.0)
    trunc_pct = df["truncated"].mean() * 100.0

    lines = []
    lines.append("=" * 124)
    lines.append(f"⚖️ بک‌تست خرید دوطرفه بدون کنسل ($0.49 تا $0.01) روی BTC 5m ({d_start} تا {d_end} | {len(df):,} کندل | {total_days:.1f} روز)")
    lines.append(f"   حجم ثابت تست: ۵ سهم هر سمت | میانه معاملات هر کندل: {int(df['trades_cnt'].median()):,} | درصد کندل بریده‌شده: {trunc_pct:.2f}%")
    lines.append("=" * 124)

    # جدول ۱: حالت خوش‌بینانه (Touch - نفر اول صف)
    t1 = [r for lv in LEVELS if (r := simulate_level(df, lv, mode="touch", shares=5.0, min_vol=10.0))]
    lines.append("\n=== ۱. حالت خوش‌بینانه (Touch: فرض نفر اول صف، پر شدن با لمس قیمت + حداقل ۱۰ سهم معامله) ===")
    lines.append("   [Both%: درصد کندل‌هایی که هر دو سمت پر شدند | BE%: حداقل لازم برای سربه‌سر | c/Share: سود/ضرر به سنت روی هر سهم پرشده]")
    lines.append(pd.DataFrame(t1).to_string(index=False))

    # جدول ۲: حالت واقع‌بینانه (Cross-Through -1c)
    t2 = [r for lv in LEVELS if (r := simulate_level(df, lv, mode="cross", shares=5.0))]
    lines.append("\n=== ۲. حالت واقع‌بینانه (Cross -1c: عبور کامل قیمت به ۱ سنت پایین‌تر برای تضمین پر شدن صف؛ برای $0.01 حجم>=200) ===")
    lines.append(pd.DataFrame(t2).to_string(index=False))

    # جدول ۳: مقایسه نیمه اول در برابر نیمه دوم + ۴ بازه برتر (روی سطوح کلیدی)
    split_ts = int(np.median(df["ts"].values))
    h1 = df[df["ts"] < split_ts].reset_index(drop=True)
    h2 = df[df["ts"] >= split_ts].reset_index(drop=True)
    b4 = df[df["in_best4"]].reset_index(drop=True)

    key_lvs = [0.48, 0.45, 0.40, 0.35, 0.30, 0.20, 0.10, 0.01]
    t3 = []
    for lv in key_lvs:
        r_h1 = simulate_level(h1, lv, "touch", 5.0)
        r_h2 = simulate_level(h2, lv, "touch", 5.0)
        r_b4 = simulate_level(b4, lv, "touch", 5.0)
        r_cr = simulate_level(df, lv, "cross", 5.0)
        if r_h1 and r_h2 and r_b4 and r_cr:
            t3.append({
                "Level": f"${lv:.2f}",
                "Touch_1stHalf_ROI": f"{r_h1['ROI%']:+.2f}%",
                "Touch_2ndHalf_ROI": f"{r_h2['ROI%']:+.2f}%",
                "Touch_Best4_ROI": f"{r_b4['ROI%']:+.2f}%",
                "Touch_Best4_Wk5sh": r_b4["Wk_5sh"],
                "Cross_All_ROI": f"{r_cr['ROI%']:+.2f}%",
                "Cross_All_Wk5sh": r_cr["Wk_5sh"],
                "Survives_$9.39?(Touch)": "✅" if r_h1["MinEq($)"] > -9.39 and r_h2["MinEq($)"] > -9.39 else "❌",
            })
    lines.append("\n=== ۳. تست پایداری سطوح کلیدی (نیمه اول در برابر نیمه دوم + ۴ بازه برتر + بقا با $9.39) ===")
    lines.append(pd.DataFrame(t3).to_string(index=False))

    # جدول ۴: تست باختِ یک‌طرفه روی ۴۸ و ۴۵ سنت (هر چند کندل یک‌بار یک‌طرفه می‌خوریم؟)
    lines.append("\n=== ۴. آناتومی دقیق $0.48 و $0.45 (تعداد دقیق برد ۲طرفه، باخت ۱طرفه و تاثیر احتمالی Maker Rebate) ===")
    for lv in [0.48, 0.45]:
        for md_lbl, md in [("Touch (نفر اول صف)", "touch"), ("Cross -1c (واقع‌بینانه)", "cross")]:
            r = simulate_level(df, lv, md, 5.0)
            if r:
                lines.append(
                    f"• ${lv:.2f} [{md_lbl}]: دوطرفه={r['Both%']}% (لازم={r['BE%']}%) | "
                    f"باخت یک‌طرفه={r['1SideLose%']}% | سود/ضرر هر سهم={r['c/Share']} | "
                    f"هفتگی(۵سهم)={r['Wk_5sh']} | حداکثر افت={r['MDD($)']}$ | t-stat={r['t_stat']}"
                )

    out = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "analyze"], required=True)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=6)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--out", type=str, default="btc_passive_mm_report.txt")
    args = parser.parse_args()

    if args.mode == "fetch":
        asyncio.run(run_fetch(args.days, args.chunk, args.total_chunks))
    else:
        run_analyze(args.chunks_dir, args.out)
