import io
import os
import csv
import glob
import json
import time
import math
import random
import zipfile
import asyncio
import argparse
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from scipy.special import ndtr

GAMMA_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
BINANCE_VISION_BASE = "https://data.binance.vision/data/spot"
BINANCE_API_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

ASSET_TO_SYM = {
    "btc": "BTCUSDT",
    "eth": "ETHUSDT",
    "sol": "SOLUSDT",
    "xrp": "XRPUSDT",
}

CONCURRENCY = 6
MAX_PAGES = 10
LATENCY_SEC = 2  # تاخیر واقعی ثبت/کنسل سفارش روی سرور (+2 ثانیه)
MIN_FILL_VOL = 10.0  # حداقل حجم معامله (سهم) برای معتبر دانستن قیمت لمس‌شده

P1_WINDOWS = [0, 30, 60, 90, 120, 150, 180]
P3_SECS = [245, 255, 265, 270, 275, 280, 285, 290]
ALL_SNAP_SECS = [30, 60, 90, 120, 150, 180, 210] + P3_SECS

TZ_IR = timezone(timedelta(hours=3, minutes=30))
DEAD_IR_HOURS = {2, 12, 19, 22}

CSV_FIELDS = (
    [
        "asset", "ts", "winner_idx", "trades_cnt", "truncated",
        "t_up_1c", "t_dn_1c", "t_up_1c_q200", "t_dn_1c_q200",
        "vol_up_1c", "vol_dn_1c", "both_2c",
    ]
    + [f"p_up_{s}" for s in ALL_SNAP_SECS]
    + [f"w_min_up_{s}" for s in P1_WINDOWS]
    + [f"w_max_up_{s}" for s in P1_WINDOWS]
    + [f"min_up_after_{s}" for s in P3_SECS]
    + [f"min_dn_after_{s}" for s in P3_SECS]
)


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


def taker_fee(price: float) -> float:
    """فرمول دقیق کارمزد تیکر کریپتوی پلی‌مارکت در ۲۰۲۶ (دلار به ازای هر سهم)"""
    p = min(0.999, max(0.001, float(price)))
    return 0.07 * p * (1.0 - p)


def min_price_with_vol(prices: np.ndarray, sizes: np.ndarray, min_vol: float) -> float:
    """کمترین قیمتی که حداقل min_vol سهم در آن قیمت یا پایین‌تر معامله شده باشد"""
    if len(prices) == 0:
        return 1.0
    order = np.argsort(prices)
    cs = np.cumsum(sizes[order])
    idx = int(np.searchsorted(cs, min_vol))
    if idx >= len(prices):
        return 1.0
    return round(float(prices[order[idx]]), 4)


def max_price_with_vol(prices: np.ndarray, sizes: np.ndarray, min_vol: float) -> float:
    """بیشترین قیمتی که حداقل min_vol سهم در آن قیمت یا بالاتر معامله شده باشد"""
    if len(prices) == 0:
        return 0.0
    order = np.argsort(prices)[::-1]
    cs = np.cumsum(sizes[order])
    idx = int(np.searchsorted(cs, min_vol))
    if idx >= len(prices):
        return 0.0
    return round(float(prices[order[idx]]), 4)


async def fetch_json(session, url, params, retries=4):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status == 200:
                    return await resp.json()
                if resp.status == 429:
                    await asyncio.sleep(1.0 * (attempt + 1) + random.uniform(0.2, 0.7))
                    continue
                if resp.status in (400, 404):
                    return None
        except Exception:
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def fetch_single_candle(session: aiohttp.ClientSession, asset: str, ts: int):
    ev = await fetch_json(session, GAMMA_URL, {"slug": f"{asset}-updown-5m-{ts}"}, retries=3)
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
    sec_arr = np.array([x[0] for x in pts], dtype=np.int16)
    up_arr = np.array([x[1] for x in pts], dtype=np.float64)
    dn_arr = 1.0 - up_arr
    sz_arr = np.array([x[2] for x in pts], dtype=np.float64)

    # آمار تله $0.01 و $0.02
    t_up_1c = t_dn_1c = t_up_q200 = t_dn_q200 = 999
    vol_up_1c = vol_dn_1c = 0.0
    hit_up_2c = hit_dn_2c = False

    snaps = {s: np.nan for s in ALL_SNAP_SECS}
    snap_idx = 0
    last_up_p = np.nan

    for sec, up_p, sz in pts:
        while snap_idx < len(ALL_SNAP_SECS) and sec > ALL_SNAP_SECS[snap_idx]:
            snaps[ALL_SNAP_SECS[snap_idx]] = last_up_p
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

    while snap_idx < len(ALL_SNAP_SECS):
        snaps[ALL_SNAP_SECS[snap_idx]] = last_up_p
        snap_idx += 1

    row = {
        "asset": asset,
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
    for s in ALL_SNAP_SECS:
        v = snaps[s]
        row[f"p_up_{s}"] = round(float(v), 4) if np.isfinite(v) else ""

    # پنجره‌های ۳۰ ثانیه‌ای فاز ۱ (با لحاظ +2s تاخیر ثبت سفارش و حداقل حجم ۱۰ سهم)
    for t0 in P1_WINDOWS:
        m_w = (sec_arr >= t0 + LATENCY_SEC) & (sec_arr <= t0 + 30)
        row[f"w_min_up_{t0}"] = min_price_with_vol(up_arr[m_w], sz_arr[m_w], MIN_FILL_VOL)
        row[f"w_max_up_{t0}"] = max_price_with_vol(up_arr[m_w], sz_arr[m_w], MIN_FILL_VOL)

    # کمترین قیمت واقعیِ معامله‌شده پس از هر ایستگاه فاز ۳ (در بازه [s + LATENCY, 298])
    for s in P3_SECS:
        m_a = (sec_arr >= s + LATENCY_SEC) & (sec_arr <= 298)
        row[f"min_up_after_{s}"] = min_price_with_vol(up_arr[m_a], sz_arr[m_a], MIN_FILL_VOL)
        row[f"min_dn_after_{s}"] = min_price_with_vol(dn_arr[m_a], sz_arr[m_a], MIN_FILL_VOL)

    return row


async def run_fetch(asset: str, start_date: str, part: int, total_parts: int, stride: int):
    out_csv = f"twap_{asset}_p{part}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    dt_start = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start_ts = (int(dt_start.timestamp()) // 300) * 300
    end_ts = ((int(time.time()) // 300) - 2) * 300

    all_ts = list(range(start_ts, end_ts + 1, 300 * max(1, stride)))
    my_ts = [t for i, t in enumerate(all_ts) if i % total_parts == part]
    print(f"[{asset.upper()} | Part {part}/{total_parts-1}] از {start_date} | کل کندل‌ها: {len(my_ts)} (stride={stride})", flush=True)

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 4, ssl=False)
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0
    ok_cnt = 0
    t0 = time.time()

    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        async def worker(t_val: int):
            nonlocal done, ok_cnt
            async with sem:
                res = await fetch_single_candle(session, asset, t_val)
            done += 1
            if res is not None:
                ok_cnt += 1
            if done % 200 == 0 or done == len(my_ts):
                rate = done / max(1.0, time.time() - t0)
                print(f"  [{asset.upper()}-p{part}] {done}/{len(my_ts)} | سالم: {ok_cnt} | {rate:.2f} c/s", flush=True)
            return res

        for i in range(0, len(my_ts), 60):
            batch = await asyncio.gather(*(worker(t) for t in my_ts[i : i + 60]))
            rows = [r for r in batch if r is not None]
            if rows:
                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerows(rows)


# ===================== دانلودر فوق‌سریع قیمت‌های ۱ ثانیه‌ای (1s) بایننس =====================

async def download_zip_bytes(session: aiohttp.ClientSession, url: str):
    for attempt in range(3):
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    return await resp.read()
                if resp.status == 404:
                    return None
        except Exception:
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


def parse_binance_zip_into_array(raw_bytes: bytes, arr: np.ndarray, base_ts: int):
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            fname = zf.namelist()[0]
            with zf.open(fname) as f:
                sub = pd.read_csv(f, header=None, usecols=[0, 4], dtype={0: np.int64, 4: np.float64})
    except Exception:
        return 0
    if sub.empty:
        return 0
    t_col = sub[0].values.astype(np.int64)
    p_col = sub[4].values.astype(np.float64)
    # نرمال‌سازی تایم‌استمپ (پشتیبانی از ثانیه، میلی‌ثانیه و میکروثانیه ۲۰۲۵+)
    if t_col[0] > 10**14:
        t_col = t_col // 1_000_000
    elif t_col[0] > 10**11:
        t_col = t_col // 1_000
    idx = t_col - base_ts
    valid = (idx >= 0) & (idx < len(arr))
    arr[idx[valid]] = p_col[valid]
    return int(valid.sum())


async def load_binance_1s_stream(session: aiohttp.ClientSession, sym: str, min_ts: int, max_ts: int):
    """ساخت آرایه پیوسته قیمت ۱ ثانیه‌ای از آرشیو زیپ data.binance.vision + تکمیل روزهای آخر"""
    base_ts = min_ts - 3600
    end_ts = max_ts + 600
    span = (end_ts - base_ts) + 1
    arr = np.full(span, np.nan, dtype=np.float64)

    dt_s = datetime.fromtimestamp(base_ts, tz=timezone.utc)
    dt_e = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    # فهرست ماه‌های مورد نیاز
    months = []
    cur_y, cur_m = dt_s.year, dt_s.month
    while (cur_y, cur_m) <= (dt_e.year, dt_e.month):
        months.append((cur_y, cur_m))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1

    loaded_secs = 0
    missing_months = []
    for y, m in months:
        url = f"{BINANCE_VISION_BASE}/monthly/klines/{sym}/1s/{sym}-1s-{y:04d}-{m:02d}.zip"
        raw = await download_zip_bytes(session, url)
        if raw:
            n_ok = parse_binance_zip_into_array(raw, arr, base_ts)
            loaded_secs += n_ok
            print(f"  [1s ZIP] {sym} {y:04d}-{m:02d}: {n_ok:,} ثانیه لود شد", flush=True)
        else:
            missing_months.append((y, m))

    # دانلود زیپ‌های روزانه برای ماه جاری (یا ماه‌هایی که زیپ ماهانه‌شان هنوز منتشر نشده)
    sem = asyncio.Semaphore(6)
    daily_tasks = []
    for y, m in missing_months:
        d_cur = datetime(y, m, 1, tzinfo=timezone.utc)
        while d_cur.month == m and d_cur <= dt_e + timedelta(days=1):
            if d_cur + timedelta(days=1) >= dt_s:
                url = f"{BINANCE_VISION_BASE}/daily/klines/{sym}/1s/{sym}-1s-{d_cur.year:04d}-{d_cur.month:02d}-{d_cur.day:02d}.zip"
                daily_tasks.append((d_cur.strftime("%Y-%m-%d"), url))
            d_cur += timedelta(days=1)

    async def grab_day(dlbl, url):
        async with sem:
            raw = await download_zip_bytes(session, url)
            if raw:
                return parse_binance_zip_into_array(raw, arr, base_ts)
            return 0

    if daily_tasks:
        res_days = await asyncio.gather(*(grab_day(dl, u) for dl, u in daily_tasks))
        loaded_secs += sum(res_days)
        print(f"  [1s Daily ZIP] {sym}: {sum(res_days):,} ثانیه از {len(daily_tasks)} روز لود شد", flush=True)

    # اگر ثانیه‌های انتهایی امروز هنوز زیپ نشده‌اند (یا در صورت نبود زیپ)، با API تکمیل می‌کنیم
    nan_idx = np.where(np.isnan(arr))[0]
    if len(nan_idx) > 0:
        # تکمیل با کندل‌های 1m در بازه‌های خالی (به‌خصوص آخرین ۲۴ ساعت)
        chosen_api = None
        for api_u in BINANCE_API_URLS:
            chk = await fetch_json(session, api_u, {"symbol": sym, "interval": "1m", "limit": 2}, retries=2)
            if isinstance(chk, list) and chk:
                chosen_api = api_u
                break
        if chosen_api:
            # پیدا کردن بلوک‌های خالی بزرگ‌تر از ۵ دقیقه
            gaps = []
            g_start = int(nan_idx[0])
            prev = g_start
            for k in nan_idx[1:]:
                ik = int(k)
                if ik > prev + 300:
                    if prev - g_start >= 120:
                        gaps.append((base_ts + g_start, base_ts + prev))
                    g_start = ik
                prev = ik
            if prev - g_start >= 120:
                gaps.append((base_ts + g_start, base_ts + prev))

            for gs, ge in gaps:
                step_ms = 60_000
                chunk_span = 1000 * step_ms
                for s_ms in range(gs * 1000, ge * 1000 + 1, chunk_span):
                    e_ms = min(s_ms + chunk_span - step_ms, ge * 1000)
                    data = await fetch_json(
                        session, chosen_api,
                        {"symbol": sym, "interval": "1m", "startTime": s_ms, "endTime": e_ms, "limit": 1000},
                        retries=3,
                    )
                    if isinstance(data, list):
                        for row in data:
                            mts = int(row[0]) // 1000
                            c_px = float(row[4])
                            off = mts - base_ts
                            if 0 <= off < len(arr):
                                arr[off : min(len(arr), off + 60)] = c_px

    cov_pct = float(np.isfinite(arr).mean() * 100.0)
    arr = pd.Series(arr).ffill().bfill().values
    print(f"  [1s Ready] {sym} | پوشش مستقیم قیمت: {cov_pct:.2f}% | طول آرایه: {len(arr):,} ثانیه", flush=True)
    return arr, base_ts, cov_pct


def enrich_asset_with_1s(adf: pd.DataFrame, arr: np.ndarray, base_ts: int):
    """محاسبه دقیق احتمال آپشن آسیایی 60s TWAP بدون هیچ نگاه به آینده و با خطای عددی صفر"""
    adf = adf.sort_values("ts").reset_index(drop=True)
    i0 = (adf["ts"].values - base_ts).astype(np.int64)

    # ۱. قیمت شروع K = میانگین دقیق ۶۰ ثانیه پایانی کندل قبلی [ts-60, ts-1]
    k_mat = arr[i0[:, None] + np.arange(-60, 0)[None, :]]
    K = k_mat.mean(axis=1)

    # ۲. میانگین ۶۰ ثانیه پایانی همین کندل (فقط برای راستی‌آزمایی اوراکل — هرگز در معامله استفاده نمی‌شود!)
    fin_mat = arr[i0[:, None] + np.arange(240, 300)[None, :]]
    twap_final = fin_mat.mean(axis=1)
    oracle_pred_up = (twap_final >= K).astype(int)
    oracle_match_pct = float(((oracle_pred_up == 1) == (adf["winner_idx"].values == 0)).mean() * 100.0)

    # ۳. نوسان واقعی ۱ ثانیه‌ای در ۳۰ دقیقه قبل از شروع کندل [ts-1800, ts-1] (صفر نگاه به آینده)
    dS = np.diff(arr, prepend=arr[0])
    cs_d = np.cumsum(np.insert(dS, 0, 0.0))
    cs_d2 = np.cumsum(np.insert(dS * dS, 0, 0.0))
    m1 = (cs_d[i0] - cs_d[i0 - 1800]) / 1800.0
    m2 = (cs_d2[i0] - cs_d2[i0 - 1800]) / 1800.0
    sig_1s = np.sqrt(np.maximum(m2 - m1 * m1, 1e-12))
    # کف منطقی برای نوسان (جلوگیری از تقسیم بر اعداد نزدیک صفر در لحظات سکون مطلق)
    min_sig = K * 0.000015
    sig_1s = np.maximum(sig_1s, min_sig)

    adf["K_twap"] = K
    adf["sig_1s"] = sig_1s

    # ۴. احتمال آپشن آسیایی و پرش شوک برای فاز ۱ (0..180s) با زمان موثر tau_eff = 260 - t
    for t0 in P1_WINDOWS:
        s_t0 = arr[i0 + t0]
        s_prev10 = arr[i0 + t0 - 10]
        sd_t0 = sig_1s * math.sqrt(260.0 - t0)
        z_t0 = (s_t0 - K) / sd_t0
        adf[f"fair_up_{t0}"] = ndtr(z_t0)
        adf[f"jump_{t0}"] = np.abs(s_t0 - s_prev10) / (sig_1s * math.sqrt(10.0))

    # ۵. احتمال دقیق آپشن آسیایی در ایستگاه‌های فاز ۳ (ثانیه 245 تا 290)
    #    E[A_T | F_t] = (u/60)*S_bar_u + (r/60)*S_t ,  SD = sig_1s * r^(3/2) / (60 * sqrt(3))
    for s in P3_SECS:
        u = s - 240
        r = 300 - s
        s_bar_u = fin_mat[:, :u].mean(axis=1)  # فقط ثانیه‌های [240 .. 240+u-1] -> صفر نگاه به آینده!
        s_t = fin_mat[:, u - 1]
        e_at = (u / 60.0) * s_bar_u + (r / 60.0) * s_t
        sd_at = sig_1s * (r ** 1.5) / (60.0 * math.sqrt(3.0))
        z_s = (e_at - K) / sd_at
        adf[f"z_{s}"] = z_s
        adf[f"fair_up_{s}"] = ndtr(z_s)

    # ویژگی‌های زمانی و DNA (برای موتور ۳)
    dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in adf["ts"].values]
    dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
    adf["utc_min"] = [d.minute for d in dt_utc]
    adf["ir_hour"] = [d.hour for d in dt_ir]
    adf["ym"] = [d.strftime("%Y-%m") for d in dt_utc]
    adf["day_id"] = (adf["ts"].values // 86400).astype(np.int64)

    base_win = ((adf["t_up_1c"].values <= 300) & (adf["winner_idx"].values == 0)) | (
        (adf["t_dn_1c"].values <= 300) & (adf["winner_idx"].values == 1)
    )
    prev_win = pd.Series(base_win.astype(int)).shift(1).fillna(0).values
    prev_2c = adf["both_2c"].shift(1).fillna(0).values
    adf["prune_ok"] = (prev_win == 0) & (prev_2c == 0) & (adf["utc_min"].values != 25) & (~adf["ir_hour"].isin(DEAD_IR_HOURS).values)

    return adf, oracle_match_pct


# ===================== موتورهای شبیه‌سازی (فاز ۳، فاز ۱ و تله $0.01) =====================

def sim_engine1_twap_sniper(df: pd.DataFrame, z_min: float, min_edge: float, max_entry: float, mode: str, shares: float = 30.0):
    """
    موتور ۱ (فاز ۳): شکار خطای قیمت‌گذاری TWAP در ۶۰ ثانیه پایانی.
    در هر کندل حداکثر ۱ معامله (اولین ایستگاه معتبر از 245 تا 290).
    mode:
      - 'maker_cross': سفارش postOnly (کارمزد ۰٪)، پر شدن فقط با عبور ۱ سنت به پایین (واقع‌بینانه + Adverse Selection)
      - 'maker_touch': سفارش postOnly (کارمزد ۰٪)، پر شدن با لمس قیمت
      - 'taker': خرید فوری روی p_mkt + 0.01 اسلیپیج + کارمزد دقیق ۲۰۲۶
    """
    n = len(df)
    w = df["winner_idx"].values
    filled = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    cost = np.zeros(n, dtype=np.float64)
    pnl = np.zeros(n, dtype=np.float64)
    entries = np.zeros(n, dtype=np.float64)

    for s in P3_SECS:
        rem = ~filled
        if not rem.any():
            break
        z = df[f"z_{s}"].values
        f_up = df[f"fair_up_{s}"].values
        p_up = pd.to_numeric(df[f"p_up_{s}"], errors="coerce").values
        min_up_a = df[f"min_up_after_{s}"].values
        min_dn_a = df[f"min_dn_after_{s}"].values

        valid_p = rem & np.isfinite(p_up) & (p_up > 0.01) & (p_up < 0.99)
        p_dn = 1.0 - p_up
        f_dn = 1.0 - f_up

        # کاندید سمت UP
        c_up = valid_p & (z >= z_min) & (p_up <= max_entry) & ((f_up - p_up) >= min_edge)
        # کاندید سمت DOWN
        c_dn = valid_p & (z <= -z_min) & (p_dn <= max_entry) & ((f_dn - p_dn) >= min_edge)

        for is_up, cand, f_side, p_side, min_a, win_val in [
            (True, c_up, f_up, p_up, min_up_a, 0),
            (False, c_dn, f_dn, p_dn, min_dn_a, 1),
        ]:
            if not cand.any():
                continue
            if mode == "taker":
                ep = np.minimum(0.99, p_side + 0.01)
                fee = 0.07 * ep * (1.0 - ep)
                eff_cost = ep + fee
                # فقط اگر بعد از کسر کارمزد و اسلیپیج هنوز لبه مثبت باشد
                ok = cand & ((f_side - eff_cost) >= min_edge * 0.5) & (ep <= max_entry + 0.01)
                if not ok.any():
                    continue
                is_w = w == win_val
                filled[ok] = True
                won[ok] = is_w[ok]
                entries[ok] = ep[ok]
                cost[ok] = eff_cost[ok] * shares
                pnl[ok] = np.where(is_w[ok], (1.0 - eff_cost[ok]) * shares, -eff_cost[ok] * shares)
            else:
                bid = np.minimum(max_entry, np.minimum(p_side, np.floor((f_side - min_edge) * 100.0) / 100.0))
                bid = np.maximum(0.01, bid)
                if mode == "maker_cross":
                    hit = cand & (min_a <= bid - 0.0095)
                else:
                    hit = cand & (min_a <= bid + 0.0005)
                if not hit.any():
                    continue
                is_w = w == win_val
                filled[hit] = True
                won[hit] = is_w[hit]
                entries[hit] = bid[hit]
                cost[hit] = bid[hit] * shares
                pnl[hit] = np.where(is_w[hit], (1.0 - bid[hit]) * shares, -bid[hit] * shares)

    return filled, won, cost, pnl, entries


def sim_engine2_phase1_mm(df: pd.DataFrame, half_spread: float, skew_step: float, jump_cut: float, shares: float = 15.0):
    """
    موتور ۲ (فاز ۱، 0:00 تا 3:30): مارکت‌میکینگ پویا بر پایه قیمت منصفانه (tau_eff = 260-t)
    + شیب موجودی + ترمز شوک ۱۰ ثانیه‌ای + تخلیه اجباری سمت یک‌طرفه در 3:30 (با اسلیپیج ۱ سنت و کارمزد تیکر)
    """
    n = len(df)
    inv = np.zeros(n, dtype=np.int8)      # +1 = لانگ UP، -1 = لانگ DOWN، 0 = خنثی
    entry_px = np.zeros(n, dtype=np.float64)
    pnl = np.zeros(n, dtype=np.float64)
    cost = np.zeros(n, dtype=np.float64)
    active = np.zeros(n, dtype=bool)
    pairs_done = np.zeros(n, dtype=np.int16)

    for t0 in P1_WINDOWS:
        fair_up = df[f"fair_up_{t0}"].values
        jump = df[f"jump_{t0}"].values
        w_min_up = df[f"w_min_up_{t0}"].values
        w_min_dn = 1.0 - df[f"w_max_up_{t0}"].values

        ok_q = (jump < jump_cut) & (fair_up >= 0.20) & (fair_up <= 0.80)
        if not ok_q.any():
            continue

        bid_up = np.floor((fair_up - half_spread) * 100.0) / 100.0
        bid_dn = np.floor(((1.0 - fair_up) - half_spread) * 100.0) / 100.0

        # شیب موجودی: اگر سمت UP داریم، برای کامل کردن جفت، قیمت خرید DOWN را بالا می‌بریم
        bid_dn_skew = np.minimum(0.95, bid_dn + skew_step)
        bid_up_skew = np.minimum(0.95, bid_up + skew_step)

        # حالت الف: خنثی (inv == 0) -> کاشت دوطرفه (Cross -1c)
        m0 = ok_q & (inv == 0) & (bid_up >= 0.05) & (bid_dn >= 0.05)
        f_u0 = m0 & (w_min_up <= bid_up - 0.0095)
        f_d0 = m0 & (w_min_dn <= bid_dn - 0.0095)

        both0 = f_u0 & f_d0
        if both0.any():
            pnl[both0] += (1.0 - bid_up[both0] - bid_dn[both0]) * shares
            cost[both0] += (bid_up[both0] + bid_dn[both0]) * shares
            active[both0] = True
            pairs_done[both0] += 1

        only_u0 = f_u0 & (~f_d0)
        if only_u0.any():
            inv[only_u0] = 1
            entry_px[only_u0] = bid_up[only_u0]
            cost[only_u0] += bid_up[only_u0] * shares
            active[only_u0] = True

        only_d0 = f_d0 & (~f_u0)
        if only_d0.any():
            inv[only_d0] = -1
            entry_px[only_d0] = bid_dn[only_d0]
            cost[only_d0] += bid_dn[only_d0] * shares
            active[only_d0] = True

        # حالت ب: لانگ UP (inv == +1) -> تلاش برای تکمیل جفت با DOWN
        m_u = ok_q & (inv == 1) & (bid_dn_skew >= 0.05) & (~only_u0)
        fill_d = m_u & (w_min_dn <= bid_dn_skew - 0.0095)
        if fill_d.any():
            pnl[fill_d] += (1.0 - entry_px[fill_d] - bid_dn_skew[fill_d]) * shares
            cost[fill_d] += bid_dn_skew[fill_d] * shares
            inv[fill_d] = 0
            entry_px[fill_d] = 0.0
            pairs_done[fill_d] += 1

        # حالت ج: لانگ DOWN (inv == -1) -> تلاش برای تکمیل جفت با UP
        m_d = ok_q & (inv == -1) & (bid_up_skew >= 0.05) & (~only_d0)
        fill_u = m_d & (w_min_up <= bid_up_skew - 0.0095)
        if fill_u.any():
            pnl[fill_u] += (1.0 - entry_px[fill_u] - bid_up_skew[fill_u]) * shares
            cost[fill_u] += bid_up_skew[fill_u] * shares
            inv[fill_u] = 0
            entry_px[fill_u] = 0.0
            pairs_done[fill_u] += 1

    # فاز ۲ (دقیقه 3:30 = ثانیه 210): تخلیه اجباری هر موجودی یک‌طرفه باقی‌مانده قبل از گاما
    p_exit_up = pd.to_numeric(df["p_up_210"], errors="coerce").values
    fallback_up = df["fair_up_180"].values
    p_exit_up = np.where(np.isfinite(p_exit_up), p_exit_up, fallback_up)

    stuck_u = inv == 1
    if stuck_u.any():
        ex_p = np.maximum(0.01, p_exit_up[stuck_u] - 0.01)  # اسلیپیج فروش ۱ سنت
        fee = 0.07 * ex_p * (1.0 - ex_p)
        pnl[stuck_u] += (ex_p - fee - entry_px[stuck_u]) * shares

    stuck_d = inv == -1
    if stuck_d.any():
        ex_p = np.maximum(0.01, (1.0 - p_exit_up[stuck_d]) - 0.01)
        fee = 0.07 * ex_p * (1.0 - ex_p)
        pnl[stuck_d] += (ex_p - fee - entry_px[stuck_d]) * shares

    won = active & (pnl > 0)
    return active, won, cost, pnl


def sim_engine3_tail_1c(df: pd.DataFrame, mode: str, queue_mode: str = "touch", shares: float = 10.0, use_prune: bool = True):
    """
    موتور ۳: تله $0.01 با کنسل هوشمند بر اساس قفل شدن میانگین ۶۰ ثانیه‌ای (TWAP Lock Cancel)
    """
    t_up = df["t_up_1c"].values if queue_mode == "touch" else df["t_up_1c_q200"].values
    t_dn = df["t_dn_1c"].values if queue_mode == "touch" else df["t_dn_1c_q200"].values
    w = df["winner_idx"].values
    allow = df["prune_ok"].values if use_prune else np.ones(len(df), dtype=bool)

    if mode == "passive":
        lim_up = np.full(len(df), 300, dtype=np.int16)
        lim_dn = np.full(len(df), 300, dtype=np.int16)
    elif mode == "time_270":
        lim_up = np.full(len(df), 270 + LATENCY_SEC, dtype=np.int16)
        lim_dn = np.full(len(df), 270 + LATENCY_SEC, dtype=np.int16)
    elif mode == "twap_lock":
        # هر وقت در ایستگاه‌های 255، 270 یا 280 احتمال TWAP یک سمت زیر 0.2% (|Z|>=2.9) رفت، آن سمت را کنسل کن
        lim_up = np.full(len(df), 300, dtype=np.int16)
        lim_dn = np.full(len(df), 300, dtype=np.int16)
        for s, z_thr in [(255, 2.8), (270, 2.4), (280, 1.8)]:
            z = df[f"z_{s}"].values
            t_eff = min(300, s + LATENCY_SEC)
            lim_up = np.where((z <= -z_thr) & (lim_up > t_eff), t_eff, lim_up)
            lim_dn = np.where((z >= z_thr) & (lim_dn > t_eff), t_eff, lim_dn)
    else:
        raise ValueError(mode)

    f_up = allow & (t_up <= lim_up)
    f_dn = allow & (t_dn <= lim_dn)
    active = f_up | f_dn
    won = (f_up & (w == 0)) | (f_dn & (w == 1))
    cost = (f_up.astype(np.float64) + f_dn.astype(np.float64)) * 0.01 * shares
    payout = ((f_up & (w == 0)).astype(np.float64) + (f_dn & (w == 1)).astype(np.float64)) * shares
    pnl = payout - cost
    return active, won, cost, pnl


def summarize_perf(pnl: np.ndarray, cost: np.ndarray, active: np.ndarray, won: np.ndarray, ts: np.ndarray):
    n_act = int(active.sum())
    days = max(1.0, (int(ts.max()) - int(ts.min())) / 86400.0) if len(ts) > 1 else 1.0
    if n_act == 0:
        return {"tr_d": 0.0, "wr": 0.0, "roi": 0.0, "mo": 0.0, "wk": 0.0, "mdd": 0.0, "t_st": 0.0, "tot": 0.0}
    tot = float(pnl.sum())
    tot_c = float(cost.sum())
    wr = float(won.sum() / n_act * 100.0)
    roi = float(tot / tot_c * 100.0) if tot_c > 0 else 0.0
    mo = tot / days * 30.0
    wk = tot / days * 7.0

    # مرتب‌سازی زمانی واقعی (برای سبد چندارزی ضروری است)
    order = np.argsort(ts, kind="mergesort")
    p_ord = pnl[order]
    cum = np.cumsum(p_ord)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum))

    ap = pnl[active]
    std = float(np.std(ap, ddof=1)) if n_act > 1 else 0.0
    t_st = float(np.mean(ap) / (std / math.sqrt(n_act))) if std > 0 else 0.0
    return {"tr_d": n_act / days, "wr": wr, "roi": roi, "mo": mo, "wk": wk, "mdd": mdd, "t_st": t_st, "tot": tot}


def monte_carlo_portfolio(pnl_by_day: np.ndarray, start_usd: float, n_sims: int = 5000, horizon_days: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_d = len(pnl_by_day)
    if n_d < 7:
        return None
    idx = rng.integers(0, n_d, size=(n_sims, horizon_days))
    paths = pnl_by_day[idx]
    cum = np.cumsum(paths, axis=1)
    eq = start_usd + cum
    min_eq = np.minimum(start_usd, eq.min(axis=1))
    busted = min_eq <= 0.0

    # حداکثر افت سرمایه در ماه
    eq_full = np.hstack([np.full((n_sims, 1), start_usd), eq])
    peaks = np.maximum.accumulate(eq_full, axis=1)
    mdds = (peaks - eq_full).max(axis=1)

    mo_pnl = cum[:, -1]
    wk_idx = rng.integers(0, n_d, size=(n_sims, 7))
    wk_pnl = pnl_by_day[wk_idx].sum(axis=1)

    return {
        "Bust%": round(float(busted.mean() * 100.0), 1),
        "Prob>=$1000/Mo": round(float((mo_pnl >= 1000.0).mean() * 100.0), 1),
        "Med_Mo$": f"${float(np.median(mo_pnl)):+.0f}",
        "P10_Mo$": f"${float(np.quantile(mo_pnl, 0.10)):+.0f}",
        "Worst5%_Wk$": f"${float(np.quantile(wk_pnl, 0.05)):+.0f}",
        "Med_MDD$": round(float(np.median(mdds)), 0),
        "P95_MDD$": round(float(np.quantile(mdds, 0.95)), 0),
    }


async def run_analyze(chunks_dir: str, out_txt: str):
    files = sorted(glob.glob(os.path.join(chunks_dir, "twap_*.csv")))
    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    if not dfs:
        print("[!] هیچ فایل دیتایی پیدا نشد.", flush=True)
        return

    raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["asset", "ts"], keep="last")
    raw = raw.sort_values(["asset", "ts"]).reset_index(drop=True)
    raw.to_csv("poly_twap_3phase_raw.csv", index=False)

    audit_rows = []
    enriched_parts = []

    connector = aiohttp.TCPConnector(limit=10, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        for asset in ["btc", "eth", "sol", "xrp"]:
            adf = raw[raw["asset"] == asset].copy()
            if len(adf) < 100:
                continue
            sym = ASSET_TO_SYM[asset]
            min_ts, max_ts = int(adf["ts"].min()), int(adf["ts"].max())
            print(f"\n[Analyze] لود قیمت‌های ۱ ثانیه‌ای برای {sym} ({len(adf):,} کندل)...", flush=True)
            arr, base_ts, cov_pct = await load_binance_1s_stream(session, sym, min_ts, max_ts)
            adf, o_match = enrich_asset_with_1s(adf, arr, base_ts)
            del arr  # آزادسازی فوری رم

            d0 = datetime.fromtimestamp(min_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            d1 = datetime.fromtimestamp(max_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            audit_rows.append({
                "Asset": asset.upper(),
                "From": d0,
                "To": d1,
                "Candles": len(adf),
                "Med_Trades": int(adf["trades_cnt"].median()),
                "Trunc%": round(float(adf["truncated"].mean() * 100.0), 2),
                "1s_Cov%": round(cov_pct, 1),
                "Oracle_Match%": round(o_match, 2),
            })
            enriched_parts.append(adf)

    if not enriched_parts:
        print("[!] دیتای معتبری برای تحلیل وجود نداشت.", flush=True)
        return

    df = pd.concat(enriched_parts, ignore_index=True).sort_values(["ts", "asset"]).reset_index(drop=True)
    ts_all = df["ts"].values
    split_ts = int(np.median(ts_all))
    m_h1 = ts_all < split_ts
    m_h2 = ts_all >= split_ts

    d_start = datetime.fromtimestamp(int(ts_all.min()), tz=timezone.utc).strftime("%Y-%m-%d")
    d_mid = datetime.fromtimestamp(split_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    d_end = datetime.fromtimestamp(int(ts_all.max()), tz=timezone.utc).strftime("%Y-%m-%d")
    total_days = max(1.0, (int(ts_all.max()) - int(ts_all.min())) / 86400.0)

    lines = []
    lines.append("=" * 132)
    lines.append(f"🚀 بک‌تست کامل موتور ۳-فازه آپشن آسیایی (Chainlink 60s TWAP) | {d_start} تا {d_end} ({total_days:.1f} روز | {len(df):,} کندل)")
    lines.append(f"   • نیمه اول (Train / انتخاب پارامتر): {d_start} تا {d_mid} | نیمه دوم (Out-of-Sample / تست کور): {d_mid} تا {d_end}")
    lines.append(f"   • تاخیر واقعی اجرا: +{LATENCY_SEC}s | حداقل حجم پر شدن: {int(MIN_FILL_VOL)} سهم | کارمزد Maker=0% (بدون احتساب Rebate) | کارمزد Taker=0.07*p*(1-p)")
    lines.append("=" * 132)

    lines.append("\n=== ۰. راستی‌آزمایی دیتای ۴ ارز و درصد تطابق فرمول 60s TWAP با اوراکل رسمی پلی‌مارکت ===")
    lines.append(pd.DataFrame(audit_rows).to_string(index=False))

    # =================== بخش ۱: موتور ۱ — اسنایپر فاز ۳ (TWAP Endgame) ===================
    e1_configs = [
        ("Maker Cross-1c | Z>=2.0 | Edge>=4c | Max $0.92", 2.0, 0.04, 0.92, "maker_cross"),
        ("Maker Cross-1c | Z>=2.5 | Edge>=3c | Max $0.93", 2.5, 0.03, 0.93, "maker_cross"),
        ("Maker Cross-1c | Z>=2.5 | Edge>=5c | Max $0.92", 2.5, 0.05, 0.92, "maker_cross"),
        ("Maker Cross-1c | Z>=2.8 | Edge>=3c | Max $0.94", 2.8, 0.03, 0.94, "maker_cross"),
        ("Maker Cross-1c | Z>=3.0 | Edge>=4c | Max $0.93", 3.0, 0.04, 0.93, "maker_cross"),
        ("Maker Cross-1c | Z>=3.0 | Edge>=6c | Max $0.90", 3.0, 0.06, 0.90, "maker_cross"),
        ("Maker Touch    | Z>=2.5 | Edge>=4c | Max $0.93", 2.5, 0.04, 0.93, "maker_touch"),
        ("Maker Touch    | Z>=2.8 | Edge>=3c | Max $0.94", 2.8, 0.03, 0.94, "maker_touch"),
        ("Taker +1c+Fee  | Z>=2.5 | Edge>=4c | Max $0.92", 2.5, 0.04, 0.92, "taker"),
        ("Taker +1c+Fee  | Z>=3.0 | Edge>=5c | Max $0.92", 3.0, 0.05, 0.92, "taker"),
    ]
    e1_rows = []
    best_e1_cfg = None
    best_e1_score = -1e9
    e1_cache = {}
    for nm, zm, me, mx, md in e1_configs:
        act, won, cost, pnl, ent = sim_engine1_twap_sniper(df, zm, me, mx, md, shares=30.0)
        s_all = summarize_perf(pnl, cost, act, won, ts_all)
        s_1 = summarize_perf(pnl[m_h1], cost[m_h1], act[m_h1], won[m_h1], ts_all[m_h1])
        s_2 = summarize_perf(pnl[m_h2], cost[m_h2], act[m_h2], won[m_h2], ts_all[m_h2])
        avg_e = float(ent[act].mean()) if act.any() else 0.0
        edge_c = float(pnl.sum() / max(1.0, act.sum() * 30.0) * 100.0)
        e1_rows.append({
            "Engine1_Config (All 4 Coins | 30sh)": nm,
            "Fills/D": round(s_all["tr_d"], 1),
            "AvgPx": f"${avg_e:.2f}",
            "WR_All%": round(s_all["wr"], 2),
            "WR_H1%": round(s_1["wr"], 2),
            "WR_H2%": round(s_2["wr"], 2),
            "c/Sh": f"{edge_c:+.2f}c",
            "ROI%": round(s_all["roi"], 2),
            "Mo_30sh": f"${s_all['mo']:+.0f}",
            "H2_Mo$": f"${s_2['mo']:+.0f}",
            "MDD$": round(s_all["mdd"], 0),
            "t_stat": round(s_all["t_st"], 2),
        })
        e1_cache[nm] = (act, won, cost, pnl)
        # انتخاب بهترین کانفیگ واقع‌بینانه (فقط maker_cross یا taker) صرفاً بر اساس نیمه اول (بدون نگاه به نیمه دوم!)
        if md in ("maker_cross", "taker") and s_1["t_st"] > best_e1_score and s_1["tr_d"] >= 3.0:
            best_e1_score = s_1["t_st"]
            best_e1_cfg = (nm, zm, me, mx, md)

    lines.append("\n=== ۱. موتور ۱ — اسنایپر قفل‌شدن TWAP در دقیقه آخر (مقایسه Maker واقع‌بینانه، Maker خوش‌بینانه و Taker با کارمزد ۲۰۲۶) ===")
    lines.append(pd.DataFrame(e1_rows).to_string(index=False))

    # =================== بخش ۲: موتور ۲ — مارکت‌میکینگ پویا (فاز ۱: 0:00 تا 3:30) ===================
    e2_configs = [
        ("Phase1 MM (Cross-1c) | HalfSpread 2c | Skew 1c | Jump<2.2", 0.02, 0.01, 2.2),
        ("Phase1 MM (Cross-1c) | HalfSpread 3c | Skew 1c | Jump<2.2", 0.03, 0.01, 2.2),
        ("Phase1 MM (Cross-1c) | HalfSpread 4c | Skew 2c | Jump<2.0", 0.04, 0.02, 2.0),
        ("Phase1 MM (Cross-1c) | HalfSpread 5c | Skew 2c | Jump<1.8", 0.05, 0.02, 1.8),
        ("Phase1 MM (Cross-1c) | HalfSpread 6c | Skew 2c | Jump<1.5", 0.06, 0.02, 1.5),
    ]
    e2_rows = []
    best_e2_cfg = None
    best_e2_score = -1e9
    for nm, hs, sk, jc in e2_configs:
        act, won, cost, pnl = sim_engine2_phase1_mm(df, hs, sk, jc, shares=15.0)
        s_all = summarize_perf(pnl, cost, act, won, ts_all)
        s_1 = summarize_perf(pnl[m_h1], cost[m_h1], act[m_h1], won[m_h1], ts_all[m_h1])
        s_2 = summarize_perf(pnl[m_h2], cost[m_h2], act[m_h2], won[m_h2], ts_all[m_h2])
        e2_rows.append({
            "Engine2_Phase1_MM (All 4 Coins | 15sh)": nm,
            "Act/D": round(s_all["tr_d"], 1),
            "WR_All%": round(s_all["wr"], 1),
            "ROI%": round(s_all["roi"], 2),
            "H1_Mo$": f"${s_1['mo']:+.0f}",
            "H2_Mo$": f"${s_2['mo']:+.0f}",
            "All_Mo$": f"${s_all['mo']:+.0f}",
            "MDD$": round(s_all["mdd"], 0),
            "t_stat": round(s_all["t_st"], 2),
        })
        if s_1["t_st"] > best_e2_score:
            best_e2_score = s_1["t_st"]
            best_e2_cfg = (nm, hs, sk, jc)

    lines.append("\n=== ۲. موتور ۲ — مارکت‌میکینگ پویای فاز ۱ (0:00 تا 3:30 با فرمول tau=260-t و خروج اجباری 3:30 + کارمزد تیکر) ===")
    lines.append(pd.DataFrame(e2_rows).to_string(index=False))

    # =================== بخش ۳: موتور ۳ — تله $0.01 با کنسل هوشمند TWAP ===================
    e3_configs = [
        ("پایه ۲۴ ساعته $0.01 بدون کنسل [Touch]", "passive", "touch", False),
        ("$0.01 + حذف مناطق مُرده DNA [Touch]", "passive", "touch", True),
        ("$0.01 + کنسل زمانی T-30s + DNA [Touch]", "time_270", "touch", True),
        ("$0.01 + کنسل هوشمند قفل TWAP + DNA [Touch]", "twap_lock", "touch", True),
        ("پایه ۲۴ ساعته $0.01 بدون کنسل [صف >=200]", "passive", "q200", False),
        ("$0.01 + کنسل هوشمند قفل TWAP + DNA [صف >=200]", "twap_lock", "q200", True),
    ]
    e3_rows = []
    for nm, md, qm, pr in e3_configs:
        act, won, cost, pnl = sim_engine3_tail_1c(df, md, qm, shares=10.0, use_prune=pr)
        s_all = summarize_perf(pnl, cost, act, won, ts_all)
        s_1 = summarize_perf(pnl[m_h1], cost[m_h1], act[m_h1], won[m_h1], ts_all[m_h1])
        s_2 = summarize_perf(pnl[m_h2], cost[m_h2], act[m_h2], won[m_h2], ts_all[m_h2])
        e3_rows.append({
            "Engine3_Tail_1c (All 4 Coins | 10sh)": nm,
            "Fill/D": round(s_all["tr_d"], 1),
            "WR_All%": round(s_all["wr"], 2),
            "WR_H1%": round(s_1["wr"], 2),
            "WR_H2%": round(s_2["wr"], 2),
            "ROI%": round(s_all["roi"], 1),
            "H1_Mo$": f"${s_1['mo']:+.0f}",
            "H2_Mo$": f"${s_2['mo']:+.0f}",
            "All_Mo$": f"${s_all['mo']:+.0f}",
            "MDD$": round(s_all["mdd"], 1),
            "t_stat": round(s_all["t_st"], 2),
        })
    lines.append("\n=== ۳. موتور ۳ — تله $0.01 ارتقایافته با کنسل هوشمند قفل TWAP (روی هر ۴ ارز | ۱۰ سهم) ===")
    lines.append(pd.DataFrame(e3_rows).to_string(index=False))

    # =================== بخش ۴: مقایسه عملکرد ۴ ارز (BTC vs ETH vs SOL vs XRP) ===================
    if best_e1_cfg is None:
        best_e1_cfg = e1_configs[1]
    _, zm_b, me_b, mx_b, md_b = best_e1_cfg
    _, hs_b, sk_b, jc_b = best_e2_cfg

    coin_rows = []
    for asset in ["btc", "eth", "sol", "xrp"]:
        sub = df[df["asset"] == asset].reset_index(drop=True)
        if len(sub) < 100:
            continue
        ts_s = sub["ts"].values
        a1, w1, c1, p1, _ = sim_engine1_twap_sniper(sub, zm_b, me_b, mx_b, md_b, shares=30.0)
        s1 = summarize_perf(p1, c1, a1, w1, ts_s)
        a2, w2, c2, p2 = sim_engine2_phase1_mm(sub, hs_b, sk_b, jc_b, shares=15.0)
        s2 = summarize_perf(p2, c2, a2, w2, ts_s)
        a3, w3, c3, p3 = sim_engine3_tail_1c(sub, "twap_lock", "touch", shares=10.0, use_prune=True)
        s3 = summarize_perf(p3, c3, a3, w3, ts_s)
        a3q, w3q, c3q, p3q = sim_engine3_tail_1c(sub, "twap_lock", "q200", shares=10.0, use_prune=True)
        s3q = summarize_perf(p3q, c3q, a3q, w3q, ts_s)
        coin_rows.append({
            "Coin": asset.upper(),
            "E1_Fill/D": round(s1["tr_d"], 1),
            "E1_WR%": round(s1["wr"], 1),
            "E1_Mo(30sh)": f"${s1['mo']:+.0f}",
            "E1_t": round(s1["t_st"], 2),
            "E2_MM_Mo(15sh)": f"${s2['mo']:+.0f}",
            "E3_Touch_WR%": round(s3["wr"], 2),
            "E3_Touch_Mo(10sh)": f"${s3['mo']:+.0f}",
            "E3_Q200_Mo(10sh)": f"${s3q['mo']:+.0f}",
        })
    lines.append(f"\n=== ۴. مقایسه ارزها (BTC در برابر ETH/SOL/XRP) | موتور ۱ منتخب نیمه اول: {best_e1_cfg[0]} ===")
    lines.append(pd.DataFrame(coin_rows).to_string(index=False))

    # =================== بخش ۵: سبد ترکیبی واقع‌بینانه برای هدف $1,000 در ماه ===================
    # فقط موتورهایی که در نیمه اول (Train) سودده بوده‌اند (t > 0.5) وارد سبد می‌شوند (ضد-Overfitting)
    a1_u, w1_u, c1_u, p1_u, _ = sim_engine1_twap_sniper(df, zm_b, me_b, mx_b, md_b, shares=1.0)
    a2_u, w2_u, c2_u, p2_u = sim_engine2_phase1_mm(df, hs_b, sk_b, jc_b, shares=1.0)
    a3t_u, w3t_u, c3t_u, p3t_u = sim_engine3_tail_1c(df, "twap_lock", "touch", shares=1.0, use_prune=True)
    a3q_u, w3q_u, c3q_u, p3q_u = sim_engine3_tail_1c(df, "twap_lock", "q200", shares=1.0, use_prune=True)

    use_e1 = summarize_perf(p1_u[m_h1], c1_u[m_h1], a1_u[m_h1], w1_u[m_h1], ts_all[m_h1])["t_st"] > 0.5
    use_e2 = summarize_perf(p2_u[m_h1], c2_u[m_h1], a2_u[m_h1], w2_u[m_h1], ts_all[m_h1])["t_st"] > 0.5
    use_e3 = summarize_perf(p3q_u[m_h1], c3q_u[m_h1], a3q_u[m_h1], w3q_u[m_h1], ts_all[m_h1])["t_st"] > 0.5

    tiers = [
        ("سطح ۱: سرمایه $300  (واقع‌بینانه: Cross-1c + Q200)", 300, 15.0 if use_e1 else 0.0, 10.0 if use_e2 else 0.0, 10.0 if use_e3 else 0.0, "q200"),
        ("سطح ۲: سرمایه $500  (واقع‌بینانه: Cross-1c + Q200)", 500, 30.0 if use_e1 else 0.0, 15.0 if use_e2 else 0.0, 15.0 if use_e3 else 0.0, "q200"),
        ("سطح ۳: سرمایه $1000 (واقع‌بینانه: Cross-1c + Q200)", 1000, 60.0 if use_e1 else 0.0, 25.0 if use_e2 else 0.0, 25.0 if use_e3 else 0.0, "q200"),
        ("سطح ۳: سرمایه $1000 (نفر اول صف: Cross-1c + Touch)", 1000, 60.0 if use_e1 else 0.0, 25.0 if use_e2 else 0.0, 25.0 if use_e3 else 0.0, "touch"),
    ]
    # اگر موتور ۱ و ۲ در نیمه اول منفی بودند، نسخه خالص موتور ۳ روی ۴ ارز را هم نشان می‌دهیم
    if not (use_e1 or use_e2):
        tiers.append(("جایگزین خالص: فقط تله $0.01 هوشمند ۴ ارز (۳۰ سهم | $500)", 500, 0.0, 0.0, 30.0, "q200"))

    port_rows = []
    mc_rows = []
    best_tier_pnl = None
    best_tier_label = ""
    for lbl, cap, s1_sh, s2_sh, s3_sh, qm in tiers:
        p3_ref = p3q_u if qm == "q200" else p3t_u
        c3_ref = c3q_u if qm == "q200" else c3t_u
        a3_ref = a3q_u if qm == "q200" else a3t_u
        w3_ref = w3q_u if qm == "q200" else w3t_u

        p_tot = p1_u * s1_sh + p2_u * s2_sh + p3_ref * s3_sh
        c_tot = c1_u * s1_sh + c2_u * s2_sh + c3_ref * s3_sh
        a_tot = (a1_u if s1_sh > 0 else False) | (a2_u if s2_sh > 0 else False) | (a3_ref if s3_sh > 0 else False)
        w_tot = a_tot & (p_tot > 0)

        sa = summarize_perf(p_tot, c_tot, a_tot, w_tot, ts_all)
        s_h1 = summarize_perf(p_tot[m_h1], c_tot[m_h1], a_tot[m_h1], w_tot[m_h1], ts_all[m_h1])
        s_h2 = summarize_perf(p_tot[m_h2], c_tot[m_h2], a_tot[m_h2], w_tot[m_h2], ts_all[m_h2])

        port_rows.append({
            "Portfolio_Tier": lbl,
            "Shares(E1/E2/E3)": f"{int(s1_sh)}/{int(s2_sh)}/{int(s3_sh)}",
            "Act/D": round(sa["tr_d"], 1),
            "WR%": round(sa["wr"], 1),
            "H1_Mo$": f"${s_h1['mo']:+.0f}",
            "H2_Mo$(OOS)": f"${s_h2['mo']:+.0f}",
            "All_Mo$": f"${sa['mo']:+.0f}",
            "MDD$": round(sa["mdd"], 0),
            "t_stat": round(sa["t_st"], 2),
        })

        # جمع PnL روزانه برای مونت‌کارلو (روی کل دوره و به تفکیک تست کور H2)
        day_df = pd.DataFrame({"day": df["day_id"].values, "pnl": p_tot, "h2": m_h2})
        d_h2 = day_df[day_df["h2"]].groupby("day")["pnl"].sum().values
        mc = monte_carlo_portfolio(d_h2, start_usd=float(cap), n_sims=5000, horizon_days=30)
        if mc:
            mc_rows.append({"Tier (OOS H2 Monte Carlo 30d)": lbl, **mc})

        if cap == 1000 and qm == "q200":
            best_tier_pnl = p_tot
            best_tier_label = lbl

    lines.append(f"\n=== ۵. شبیه‌سازی سبد ترکیبی (موتورهای قبول‌شده در نیمه اول: E1={'✅' if use_e1 else '❌'} | E2={'✅' if use_e2 else '❌'} | E3={'✅' if use_e3 else '❌'}) ===")
    lines.append(pd.DataFrame(port_rows).to_string(index=False))

    lines.append("\n=== ۶. شبیه‌سازی مونت‌کارلو ۵,۰۰۰ مسیره (۳۰ روزه روی نیمه دوم Out-of-Sample) ===")
    lines.append(pd.DataFrame(mc_rows).to_string(index=False))

    # گزارش ماه‌به‌ماه کل دوره (از اوت ۲۰۲۶ تا دسامبر ۲۰۲۶)
    if best_tier_pnl is not None:
        df["port_pnl"] = best_tier_pnl
        df["e1_pnl"] = p1_u * (60.0 if use_e1 else 0.0)
        df["e2_pnl"] = p2_u * (25.0 if use_e2 else 0.0)
        df["e3_pnl"] = p3q_u * (25.0 if use_e3 else 0.0)
        mo_rows = []
        for ym, g in df.groupby("ym"):
            p_g = g["port_pnl"].values
            cum = np.cumsum(p_g)
            peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
            mo_rows.append({
                "Month": ym,
                "Days": g["day_id"].nunique(),
                "Candles": len(g),
                "E1_TWAP$": f"${g['e1_pnl'].sum():+.0f}",
                "E2_MM$": f"${g['e2_pnl'].sum():+.0f}",
                "E3_1cQ200$": f"${g['e3_pnl'].sum():+.0f}",
                "Total_Mo$": f"${p_g.sum():+.0f}",
                "MDD$": round(float(np.max(peak - cum)), 0),
            })
        lines.append(f"\n=== ۷. کارنامه ماه‌به‌ماه از ۱۴ اوت ۲۰۲۶ تا امروز ({best_tier_label}) ===")
        lines.append(pd.DataFrame(mo_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "analyze"], required=True)
    parser.add_argument("--asset", type=str, default="btc")
    parser.add_argument("--start-date", type=str, default="2026-08-14")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--total-parts", type=int, default=4)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--out", type=str, default="twap_3phase_backtest_report.txt")
    args = parser.parse_args()

    if args.mode == "fetch":
        asyncio.run(run_fetch(args.asset, args.start_date, args.part, args.total_parts, args.stride))
    else:
        asyncio.run(run_analyze(args.chunks_dir, args.out))
