import os
import re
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

# ===================== تنظیمات آزمایشگاه ۱ ساله آب‌وهوا =====================
GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
OPEN_METEO_FC_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

CONCURRENCY_FETCH = 10
MAX_TRADE_PAGES = 6
SNAP_HOURS = [24, 18, 12, 6, 3, 1]

MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
MONTH_LIST = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december"
]

# مختصات ایستگاه‌های فرودگاهی مرجع پلی‌مارکت برای دریافت پیش‌بینی تاریخی Open-Meteo
CITY_COORDS = {
    "nyc": (40.7769, -73.8740, "fahrenheit"),
    "new york": (40.7769, -73.8740, "fahrenheit"),
    "new york city": (40.7769, -73.8740, "fahrenheit"),
    "london": (51.5053, 0.0553, "celsius"),
    "seoul": (37.4602, 126.4407, "celsius"),
    "chicago": (41.9742, -87.9073, "fahrenheit"),
    "miami": (25.7959, -80.2870, "fahrenheit"),
    "dallas": (32.8471, -96.8518, "fahrenheit"),
    "atlanta": (33.6407, -84.4277, "fahrenheit"),
    "seattle": (47.4502, -122.3088, "fahrenheit"),
    "toronto": (43.6777, -79.6248, "celsius"),
    "buenos aires": (-34.8222, -58.5358, "celsius"),
    "ankara": (40.1281, 32.9951, "celsius"),
    "wellington": (-41.3272, 174.8053, "celsius"),
    "sao paulo": (-23.4356, -46.4731, "celsius"),
    "paris": (49.0097, 2.5479, "celsius"),
    "tokyo": (35.5494, 139.7798, "celsius"),
    "los angeles": (33.9416, -118.4085, "fahrenheit"),
    "phoenix": (33.4342, -112.0116, "fahrenheit"),
    "denver": (39.8561, -104.6737, "fahrenheit"),
    "austin": (30.1975, -97.6664, "fahrenheit"),
    "boston": (42.3656, -71.0096, "fahrenheit"),
    "houston": (29.9902, -95.3368, "fahrenheit"),
}

CITY_ALIASES = {
    "new york": "nyc",
    "new york city": "nyc",
    "new-york": "nyc",
    "new-york-city": "nyc",
    "buenos-aires": "buenos aires",
    "sao-paulo": "sao paulo",
    "são paulo": "sao paulo",
    "los-angeles": "los angeles",
}

CSV_FIELDS = [
    "event_id", "slug", "city", "event_date", "end_ts", "ref_ts",
    "num_buckets", "bucket_idx", "bucket_title", "low_temp", "high_temp", "temp_unit",
    "winner", "trades_cnt", "total_vol",
    "first_y", "min_y", "max_y",
    "vol_y01", "vol_y02", "vol_y03", "vol_y05", "vol_y10",
    "vol_n05", "vol_n10", "vol_n15", "vol_n20",
]
for _h in SNAP_HOURS:
    CSV_FIELDS.extend([f"sig_p_{_h}", f"exec_p_{_h}", f"exec_v_{_h}"])
# ===========================================================================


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
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        return 0


def normalize_city(raw_city: str) -> str:
    c = re.sub(r"[^a-zA-Z\s\-]", "", raw_city.lower()).strip()
    c = re.sub(r"\s+", " ", c)
    return CITY_ALIASES.get(c, c.replace("-", " "))


def parse_temp_bucket(title: str, question: str = ""):
    """استخراج بازه عددی دما و واحد (F/C) از عنوان هر گزینه"""
    txt = (title or "").strip()
    q_txt = (question or "").strip()
    comb = f"{txt} {q_txt}".lower()

    unit = "C" if ("°c" in comb or "celsius" in comb or re.search(r"\d\s*c\b", txt.lower())) else "F"
    t_low = txt.lower().replace("−", "-").replace("–", "-").replace("—", "-")

    # 1. بازه دوعددی (مثلاً 36-37°F یا -4 to -3°C)
    m_rng = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*[fc])?\s*(?:to|-)\s*(-?\d+(?:\.\d+)?)", t_low)
    if m_rng:
        a, b = float(m_rng.group(1)), float(m_rng.group(2))
        lo, hi = min(a, b), max(a, b)
        return lo, hi, unit, (lo + hi) / 2.0

    # 2. کران بالا (مثلاً 35°F or below)
    m_num = re.search(r"(-?\d+(?:\.\d+)?)", t_low)
    if not m_num:
        return np.nan, np.nan, unit, 0.0
    val = float(m_num.group(1))

    if any(k in t_low for k in ("below", "lower", "less", "under", "<")):
        return -999.0, val, unit, val - 0.5
    if any(k in t_low for k in ("higher", "above", "more", "over", ">", "+")):
        return val, 999.0, unit, val + 0.5
    return val, val, unit, val


def extract_event_meta(ev: dict):
    """تشخیص اینکه آیا این ایونت یک مارکت دمای روزانه چندگزینه‌ای معتبر است یا نه"""
    title = str(ev.get("title") or "")
    slug = str(ev.get("slug") or "")
    markets = ev.get("markets") or []
    if len(markets) < 3:
        return None

    tl = title.lower()
    sl = slug.lower()
    if "temperature" not in tl and "temperature" not in sl:
        return None
    if any(bad in tl for bad in ("average", "global", "hottest year", "record", "month", "decade", "2026 be")):
        return None

    # بررسی وجود حداقل ۳ ساب‌مارکت بسته با برچسب دمایی
    parsed_markets = []
    winners_cnt = 0
    end_ts = parse_ts(ev.get("endDate"))

    for m in markets:
        if not m.get("closed", False):
            continue
        cid = m.get("conditionId")
        t_ids = safe_json_list(m.get("clobTokenIds"))
        outs = safe_json_list(m.get("outcomes"))
        prices = safe_json_list(m.get("outcomePrices"))
        if not cid or len(t_ids) != 2 or len(prices) != 2:
            continue

        g_title = str(m.get("groupItemTitle") or m.get("question") or "")
        q_str = str(m.get("question") or "")
        lo, hi, unit, sort_k = parse_temp_bucket(g_title, q_str)
        if np.isnan(lo):
            continue

        # تشخیص توکن YES و برنده بودن این بازه
        yes_idx = 0
        for i in range(2):
            if str(outs[i]).upper() == "YES":
                yes_idx = i
                break
        no_idx = 1 - yes_idx

        try:
            p_yes = float(prices[yes_idx])
            p_no = float(prices[no_idx])
        except Exception:
            continue

        if p_yes > 0.9:
            is_win = 1
            winners_cnt += 1
        elif p_no > 0.9:
            is_win = 0
        else:
            continue

        m_end = parse_ts(m.get("endDate"))
        if end_ts == 0 and m_end > 0:
            end_ts = m_end

        parsed_markets.append({
            "cid": str(cid),
            "yes_tid": str(t_ids[yes_idx]),
            "no_tid": str(t_ids[no_idx]),
            "title": g_title,
            "low_temp": lo,
            "high_temp": hi,
            "temp_unit": unit,
            "sort_k": sort_k,
            "winner": is_win,
        })

    if len(parsed_markets) < 3 or winners_cnt != 1 or end_ts == 0:
        return None

    parsed_markets.sort(key=lambda x: x["sort_k"])

    # استخراج نام شهر
    city = "unknown"
    m_city = re.search(r"temperature in\s+([a-zA-Z\s\-]+?)\s+on\s+", title, re.IGNORECASE)
    if m_city:
        city = normalize_city(m_city.group(1))
    else:
        m_slug_c = re.search(r"temperature-in-([a-z\-]+?)-on-", slug, re.IGNORECASE)
        if m_slug_c:
            city = normalize_city(m_slug_c.group(1))

    # استخراج تاریخ دقیق روزِ رویداد
    dt_end = datetime.fromtimestamp(end_ts, tz=timezone.utc)
    event_date = dt_end.strftime("%Y-%m-%d")
    m_dt = re.search(r"\bon\s+([a-zA-Z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?", title, re.IGNORECASE)
    if m_dt:
        mon_num = MONTH_MAP.get(m_dt.group(1).lower())
        day_num = int(m_dt.group(2))
        yr_num = int(m_dt.group(3)) if m_dt.group(3) else dt_end.year
        # مدیریت مرز تغییر سال (دسامبر/ژانویه)
        if mon_num:
            if not m_dt.group(3):
                if mon_num == 12 and dt_end.month == 1:
                    yr_num -= 1
                elif mon_num == 1 and dt_end.month == 12:
                    yr_num += 1
            try:
                event_date = datetime(yr_num, mon_num, day_num).strftime("%Y-%m-%d")
            except ValueError:
                pass

    return {
        "event_id": str(ev.get("id") or slug),
        "slug": slug,
        "city": city,
        "event_date": event_date,
        "end_ts": end_ts,
        "buckets": parsed_markets,
    }


async def fetch_json(session: aiohttp.ClientSession, url: str, params: dict, retries: int = 4):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    return await resp.json()
                if resp.status == 429:
                    await asyncio.sleep(1.0 * (attempt + 1) + random.uniform(0.1, 0.5))
                    continue
                if resp.status in (400, 404):
                    return None
        except Exception:
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


# ==============================================================================
# مرحله ۱: کشف تمام ایونت‌های دمای روزانه ۱ سال گذشته در پلی‌مارکت
# ==============================================================================

async def discover_weather_events(days: int, out_json: str):
    now_ts = int(time.time())
    cutoff_ts = now_ts - days * 86400
    seen_ids = set()
    catalog = []

    connector = aiohttp.TCPConnector(limit=15, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        # روش ۱: صفحه‌بندی مستقیم با تگ‌های weather و temperature
        for tag_slug in ["weather", "temperature"]:
            print(f"[Discover] اسکن Gamma API با tag_slug={tag_slug} ...", flush=True)
            old_pages_streak = 0
            for page in range(150):
                offset = page * 100
                params = {
                    "tag_slug": tag_slug,
                    "closed": "true",
                    "limit": 100,
                    "offset": offset,
                    "order": "id",
                    "ascending": "false",
                }
                evs = await fetch_json(session, GAMMA_EVENTS_URL, params, retries=3)
                if not isinstance(evs, list) or not evs:
                    # اگر order پشتیبانی نشد یک بار بدون order تست کن
                    if page == 0:
                        params.pop("order", None)
                        params.pop("ascending", None)
                        evs = await fetch_json(session, GAMMA_EVENTS_URL, params, retries=3)
                    if not isinstance(evs, list) or not evs:
                        break

                max_end_in_page = 0
                added = 0
                for ev in evs:
                    e_ts = parse_ts(ev.get("endDate"))
                    if e_ts > max_end_in_page:
                        max_end_in_page = e_ts
                    if e_ts == 0 or e_ts < cutoff_ts or e_ts > now_ts:
                        continue
                    meta = extract_event_meta(ev)
                    if meta and meta["event_id"] not in seen_ids:
                        seen_ids.add(meta["event_id"])
                        catalog.append(meta)
                        added += 1

                if page % 10 == 0 or added > 0:
                    print(f"  [tag={tag_slug} | p={page}] مجموع کشف‌شده: {len(catalog)} (+{added})", flush=True)

                if max_end_in_page > 0 and max_end_in_page < cutoff_ts:
                    old_pages_streak += 1
                    if old_pages_streak >= 3:
                        break
                else:
                    old_pages_streak = 0

                if len(evs) < 100:
                    break

        # روش ۲ (پشتیبان): اگر تعداد کمی پیدا شد، اسکن مستقیم اسلاگ شهرهای معروف برای کل ۱ سال
        if len(catalog) < 200:
            print("[Discover] اجرای اسکن پشتیبان اسلاگ شهرهای اصلی...", flush=True)
            cities = ["nyc", "london", "seoul", "chicago", "miami", "dallas", "atlanta", "seattle", "toronto", "buenos-aires"]
            sem = asyncio.Semaphore(15)
            base_dt = datetime.now(timezone.utc) - timedelta(days=1)

            async def probe_slug(slug_s: str):
                async with sem:
                    evs = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": slug_s}, retries=2)
                    if isinstance(evs, list) and evs:
                        meta = extract_event_meta(evs[0])
                        if meta and meta["event_id"] not in seen_ids:
                            seen_ids.add(meta["event_id"])
                            catalog.append(meta)

            tasks = []
            for d_off in range(days):
                dt = base_dt - timedelta(days=d_off)
                mon = MONTH_LIST[dt.month - 1]
                for c in cities:
                    tasks.append(probe_slug(f"highest-temperature-in-{c}-on-{mon}-{dt.day}"))
                    tasks.append(probe_slug(f"highest-temperature-in-{c}-on-{mon}-{dt.day}-{dt.year}"))

            for i in range(0, len(tasks), 300):
                await asyncio.gather(*tasks[i : i + 300])
                print(f"  [Slug Probe] {min(i+300, len(tasks))}/{len(tasks)} | کشف‌شده: {len(catalog)}", flush=True)

    catalog.sort(key=lambda x: (x["event_date"], x["city"], x["event_id"]))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(catalog, f)

    city_counts = pd.Series([x["city"] for x in catalog]).value_counts().to_dict() if catalog else {}
    print(f"\n[Discover] ✅ پایان کشف: {len(catalog)} ایونت دمای روزانه پیدا شد.", flush=True)
    print(f"[Discover] شهرها: {city_counts}", flush=True)


# ==============================================================================
# مرحله ۲: دانلود تاریخچه معاملات همه بازه‌های هر ایونت (روی ۶ سرور موازی)
# ==============================================================================

async def fetch_bucket_trades(session: aiohttp.ClientSession, b: dict):
    """دانلود معاملات واقعی یک بازه دمایی و نرمال‌سازی قیمت به سمت YES"""
    cid = b["cid"]
    yes_tid = b["yes_tid"]
    no_tid = b["no_tid"]

    async def pull(taker_only: str):
        trades = []
        cursor = None
        for _ in range(MAX_TRADE_PAGES):
            params = {"condition": cid, "limit": 1000, "taker_only": taker_only}
            if cursor:
                params["cursor"] = cursor
            js = await fetch_json(session, TRADES_V2_URL, params, retries=4)
            if not js:
                break
            rows = js.get("data", []) if isinstance(js, dict) else js
            if not isinstance(rows, list) or not rows:
                break
            for t in rows:
                ts = parse_ts(t.get("timestamp") or t.get("match_time") or t.get("created_at"))
                if ts == 0:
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
                if oc == "YES" or tid == yes_tid:
                    yp = p
                elif oc == "NO" or tid == no_tid:
                    yp = 1.0 - p
                else:
                    yp = p
                yp = min(0.999, max(0.001, yp))
                trades.append((ts, yp, sz))

            pag = js.get("pagination", {}) if isinstance(js, dict) else {}
            cursor = pag.get("next_cursor")
            if not cursor or not pag.get("has_more"):
                break
        return trades

    tr = await pull("true")
    vol_div = 1.0
    if not tr:
        tr = await pull("false")
        vol_div = 2.0  # جلوگیری از دوباره‌شماری در حالت taker_only=false
    if vol_div > 1.0 and tr:
        tr = [(ts, yp, sz / vol_div) for ts, yp, sz in tr]
    tr.sort(key=lambda x: x[0])
    return tr


def summarize_event_rows(ev: dict, buckets_trades: list) -> list:
    """تبدیل معاملات کل بازه‌های یک ایونت به ردیف‌های ساختاریافته بدون نگاه به آینده"""
    all_last_ts = [tr[-1][0] for tr in buckets_trades if tr]
    if not all_last_ts:
        return []

    max_tr_ts = max(all_last_ts)
    end_ts = int(ev["end_ts"])
    # مرجع پایان بازار: آخرین معامله واقعی (محدود به ۱۲ ساعت پس از endDate برای حذف نویز پس از تسویه)
    ref_ts = min(max_tr_ts, end_ts + 43200) if end_ts > 0 else max_tr_ts
    n_b = len(ev["buckets"])

    out_rows = []
    for idx, (b, tr) in enumerate(zip(ev["buckets"], buckets_trades)):
        if tr:
            ts_arr = np.array([x[0] for x in tr], dtype=np.int64)
            p_arr = np.array([x[1] for x in tr], dtype=np.float64)
            v_arr = np.array([x[2] for x in tr], dtype=np.float64)
            # حذف معاملات پرتِ بعد از ref_ts
            valid = ts_arr <= ref_ts
            ts_arr, p_arr, v_arr = ts_arr[valid], p_arr[valid], v_arr[valid]
        else:
            ts_arr = np.array([], dtype=np.int64)
            p_arr = np.array([], dtype=np.float64)
            v_arr = np.array([], dtype=np.float64)

        row = {
            "event_id": ev["event_id"],
            "slug": ev["slug"],
            "city": ev["city"],
            "event_date": ev["event_date"],
            "end_ts": end_ts,
            "ref_ts": ref_ts,
            "num_buckets": n_b,
            "bucket_idx": idx,
            "bucket_title": b["title"],
            "low_temp": b["low_temp"],
            "high_temp": b["high_temp"],
            "temp_unit": b["temp_unit"],
            "winner": b["winner"],
            "trades_cnt": int(len(ts_arr)),
            "total_vol": round(float(v_arr.sum()), 2) if len(v_arr) else 0.0,
            "first_y": round(float(p_arr[0]), 4) if len(p_arr) else np.nan,
            "min_y": round(float(p_arr.min()), 4) if len(p_arr) else np.nan,
            "max_y": round(float(p_arr.max()), 4) if len(p_arr) else np.nan,
            "vol_y01": round(float(v_arr[p_arr <= 0.0105].sum()), 2) if len(p_arr) else 0.0,
            "vol_y02": round(float(v_arr[p_arr <= 0.0205].sum()), 2) if len(p_arr) else 0.0,
            "vol_y03": round(float(v_arr[p_arr <= 0.0305].sum()), 2) if len(p_arr) else 0.0,
            "vol_y05": round(float(v_arr[p_arr <= 0.0505].sum()), 2) if len(p_arr) else 0.0,
            "vol_y10": round(float(v_arr[p_arr <= 0.1005].sum()), 2) if len(p_arr) else 0.0,
            "vol_n05": round(float(v_arr[p_arr >= 0.0495].sum()), 2) if len(p_arr) else 0.0,
            "vol_n10": round(float(v_arr[p_arr >= 0.0995].sum()), 2) if len(p_arr) else 0.0,
            "vol_n15": round(float(v_arr[p_arr >= 0.1495].sum()), 2) if len(p_arr) else 0.0,
            "vol_n20": round(float(v_arr[p_arr >= 0.1995].sum()), 2) if len(p_arr) else 0.0,
        }

        # اسنپ‌شات‌های زمانی بدون نگاه به آینده:
        # sig_p_H = آخرین قیمت قبل از T-H | exec_p_H = میانگین وزنی قیمت اجرا در ۲ ساعت بعد از T-H
        for h in SNAP_HOURS:
            cut_ts = ref_ts - h * 3600
            win_end = min(ref_ts, cut_ts + 7200)
            if len(ts_arr):
                m_sig = ts_arr <= cut_ts
                sig_p = round(float(p_arr[m_sig][-1]), 4) if np.any(m_sig) else np.nan
                m_ex = (ts_arr > cut_ts) & (ts_arr <= win_end)
                if np.any(m_ex):
                    ev_sum = float(v_arr[m_ex].sum())
                    ex_p = round(float(np.sum(p_arr[m_ex] * v_arr[m_ex]) / ev_sum), 4) if ev_sum > 0 else np.nan
                    ex_v = round(ev_sum, 2)
                else:
                    ex_p, ex_v = np.nan, 0.0
            else:
                sig_p, ex_p, ex_v = np.nan, np.nan, 0.0
            row[f"sig_p_{h}"] = sig_p
            row[f"exec_p_{h}"] = ex_p
            row[f"exec_v_{h}"] = ex_v

        out_rows.append(row)
    return out_rows


async def run_fetch_chunk(catalog_json: str, chunk_id: int, total_chunks: int):
    out_csv = f"weather_chunk_{chunk_id}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    if not os.path.exists(catalog_json):
        print(f"[Chunk {chunk_id}] کاتالوگ پیدا نشد.", flush=True)
        return

    with open(catalog_json, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    my_evs = [ev for i, ev in enumerate(catalog) if i % total_chunks == chunk_id]
    print(f"[Chunk {chunk_id}/{total_chunks-1}] تعداد ایونت اختصاصی: {len(my_evs)}", flush=True)
    if not my_evs:
        return

    connector = aiohttp.TCPConnector(limit=CONCURRENCY_FETCH + 6, ssl=False)
    sem = asyncio.Semaphore(CONCURRENCY_FETCH)
    done = 0
    buf = []
    t0 = time.time()

    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        async def process_ev(ev):
            nonlocal done
            async with sem:
                tr_list = await asyncio.gather(*(fetch_bucket_trades(session, b) for b in ev["buckets"]))
            rows = summarize_event_rows(ev, tr_list)
            done += 1
            if done % 25 == 0 or done == len(my_evs):
                rate = done / max(1.0, time.time() - t0)
                print(f"  [Chunk {chunk_id}] {done}/{len(my_evs)} ایونت | {rate:.1f} ev/s", flush=True)
            return rows

        for i in range(0, len(my_evs), 40):
            batch_res = await asyncio.gather(*(process_ev(e) for e in my_evs[i : i + 40]))
            for rlist in batch_res:
                buf.extend(rlist)
            if buf:
                with open(out_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerows(buf)
                buf.clear()


# ==============================================================================
# مرحله ۳: دریافت پیش‌بینی تاریخی Open-Meteo + تحلیل جامع ۱ ساله ۵ خانواده استراتژی
# ==============================================================================

async def fetch_open_meteo_forecasts(cities: list, min_date: str, max_date: str) -> dict:
    """دانلود پیش‌بینی تاریخی دمای بیشینه روزانه از Open-Meteo بدون نیاز به API Key"""
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    end_d = min(max_date, yesterday)
    fc_map = {}

    connector = aiohttp.TCPConnector(limit=8, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        for city in sorted(set(cities)):
            if city not in CITY_COORDS:
                continue
            lat, lon, unit = CITY_COORDS[city]
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": min_date,
                "end_date": end_d,
                "daily": "temperature_2m_max",
                "temperature_unit": unit,
                "timezone": "auto",
            }
            js = await fetch_json(session, OPEN_METEO_FC_URL, params, retries=3)
            if isinstance(js, dict) and "daily" in js:
                dates = js["daily"].get("time") or []
                temps = js["daily"].get("temperature_2m_max") or []
                cnt = 0
                for d_str, t_val in zip(dates, temps):
                    if t_val is not None:
                        fc_map[(city, d_str)] = float(t_val)
                        cnt += 1
                print(f"[Open-Meteo] {city}: {cnt} روز پیش‌بینی تاریخی دریافت شد.", flush=True)
    return fc_map


def eval_trades_table(name: str, tdf: pd.DataFrame, split_date: str, total_days: float, stake_note: str):
    """ارزیابی استاندارد هر استراتژی روی کل ۱ سال + مقایسه ۶ ماه اول و دوم + MDD و t-stat"""
    if tdf is None or len(tdf) < 25:
        return None
    n = len(tdf)
    wins = int(tdf["win"].sum())
    wr = wins / n * 100.0
    tot_cost = float(tdf["cost"].sum())
    tot_pnl = float(tdf["pnl"].sum())
    roi = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

    # تفکیک نیمه اول (۶ ماه اول) و نیمه دوم (۶ ماه اخیر)
    h1 = tdf[tdf["event_date"] < split_date]
    h2 = tdf[tdf["event_date"] >= split_date]
    roi1 = (float(h1["pnl"].sum()) / float(h1["cost"].sum()) * 100.0) if (len(h1) >= 10 and h1["cost"].sum() > 0) else np.nan
    roi2 = (float(h2["pnl"].sum()) / float(h2["cost"].sum()) * 100.0) if (len(h2) >= 10 and h2["cost"].sum() > 0) else np.nan

    pnl_arr = tdf["pnl"].values
    std = float(np.std(pnl_arr, ddof=1)) if n > 1 else 0.0
    t_st = (float(np.mean(pnl_arr)) / (std / math.sqrt(n))) if std > 0 else 0.0

    # آمار روزبه‌روز (روزهای سبز و افت سرمایه واقعی)
    day_s = tdf.groupby("event_date")["pnl"].sum().sort_index()
    green_pct = float((day_s > 0).mean() * 100.0) if len(day_s) > 0 else 0.0
    cum = np.cumsum(day_s.values)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0

    # سود ماهانه واقعی (هم کل ۱ سال و هم ۶ ماه اخیر)
    mo_all = (tot_pnl / max(1.0, total_days)) * 30.0
    mo_2nd = (float(h2["pnl"].sum()) / max(1.0, total_days / 2.0)) * 30.0 if len(h2) > 0 else 0.0

    if not np.isnan(roi1) and not np.isnan(roi2):
        if roi1 >= 15.0 and roi2 >= 15.0 and t_st >= 2.5:
            status = "🔥 طلایی (هر ۲ نیمه)"
        elif roi1 > 3.0 and roi2 > 3.0 and t_st >= 1.8:
            status = "✅ پایدار و سودده"
        elif roi1 > 5.0 and roi2 <= 0.0:
            status = "⚠️ پچ‌شده در ۶ ماه اخیر"
        elif roi2 > 5.0 and roi1 <= 0.0:
            status = "🟡 جدید (فقط نیمه دوم)"
        else:
            status = "❌ زیان‌ده/بی‌لبه"
    else:
        status = "➖ نمونه کم"

    return {
        "Strategy": name,
        "Stake": stake_note,
        "Tr/Day": round(n / max(1.0, total_days), 1),
        "Trades": n,
        "WR%": round(wr, 1),
        "ROI%": round(roi, 1),
        "1st6M%": round(roi1, 1) if not np.isnan(roi1) else -999.0,
        "2nd6M%": round(roi2, 1) if not np.isnan(roi2) else -999.0,
        "Mo_1Y": f"${mo_all:+.0f}",
        "Mo_Last6M": f"${mo_2nd:+.0f}",
        "GreenD%": f"{green_pct:.0f}%",
        "MDD($)": round(mdd, 1),
        "t_stat": round(t_st, 2),
        "Status": status,
    }


def make_limit_yes_trades(df: pd.DataFrame, price: float, vol_col: str, min_vol: float, shares: float, extra_mask=None) -> pd.DataFrame:
    m = (df[vol_col].values >= min_vol)
    if extra_mask is not None:
        m = m & np.asarray(extra_mask, dtype=bool)
    sub = df[m]
    if sub.empty:
        return pd.DataFrame()
    cost = np.full(len(sub), shares * price)
    payout = np.where(sub["winner"].values == 1, shares, 0.0)
    return pd.DataFrame({
        "event_date": sub["event_date"].values,
        "city": sub["city"].values,
        "cost": cost,
        "payout": payout,
        "pnl": payout - cost,
        "win": (payout > cost).astype(int),
    })


def make_limit_no_trades(df: pd.DataFrame, no_price: float, vol_col: str, min_vol: float, stake_usd: float, extra_mask=None) -> pd.DataFrame:
    m = (df[vol_col].values >= min_vol)
    if extra_mask is not None:
        m = m & np.asarray(extra_mask, dtype=bool)
    sub = df[m]
    if sub.empty:
        return pd.DataFrame()
    shares = stake_usd / no_price
    cost = np.full(len(sub), stake_usd)
    payout = np.where(sub["winner"].values == 0, shares, 0.0)
    return pd.DataFrame({
        "event_date": sub["event_date"].values,
        "city": sub["city"].values,
        "cost": cost,
        "payout": payout,
        "pnl": payout - cost,
        "win": (payout > cost).astype(int),
    })


def make_timed_yes_trades(df: pd.DataFrame, h: int, p_lo: float, p_hi: float, min_vol: float, stake_usd: float, extra_mask=None) -> pd.DataFrame:
    sig_col = f"sig_p_{h}"
    ex_p_col = f"exec_p_{h}"
    ex_v_col = f"exec_v_{h}"
    sig_p = df[sig_col].values
    ex_p = df[ex_p_col].values
    ex_v = df[ex_v_col].values

    m = (
        np.isfinite(sig_p) & np.isfinite(ex_p) &
        (sig_p >= p_lo) & (sig_p <= p_hi) &
        (ex_p >= 0.005) & (ex_p <= 0.995) &
        (ex_v >= min_vol)
    )
    if extra_mask is not None:
        m = m & np.asarray(extra_mask, dtype=bool)
    sub = df[m]
    if sub.empty:
        return pd.DataFrame()
    ep = sub[ex_p_col].values
    shares = stake_usd / ep
    cost = np.full(len(sub), stake_usd)
    payout = np.where(sub["winner"].values == 1, shares, 0.0)
    return pd.DataFrame({
        "event_date": sub["event_date"].values,
        "city": sub["city"].values,
        "cost": cost,
        "payout": payout,
        "pnl": payout - cost,
        "win": (payout > cost).astype(int),
    })


def make_timed_no_trades(df: pd.DataFrame, h: int, y_lo: float, y_hi: float, min_vol: float, stake_usd: float, extra_mask=None) -> pd.DataFrame:
    sig_col = f"sig_p_{h}"
    ex_p_col = f"exec_p_{h}"
    ex_v_col = f"exec_v_{h}"
    sig_p = df[sig_col].values
    ex_p = df[ex_p_col].values
    ex_v = df[ex_v_col].values

    m = (
        np.isfinite(sig_p) & np.isfinite(ex_p) &
        (sig_p >= y_lo) & (sig_p <= y_hi) &
        (ex_p >= 0.005) & (ex_p <= 0.995) &
        (ex_v >= min_vol)
    )
    if extra_mask is not None:
        m = m & np.asarray(extra_mask, dtype=bool)
    sub = df[m]
    if sub.empty:
        return pd.DataFrame()
    no_ep = 1.0 - sub[ex_p_col].values
    shares = stake_usd / no_ep
    cost = np.full(len(sub), stake_usd)
    payout = np.where(sub["winner"].values == 0, shares, 0.0)
    return pd.DataFrame({
        "event_date": sub["event_date"].values,
        "city": sub["city"].values,
        "cost": cost,
        "payout": payout,
        "pnl": payout - cost,
        "win": (payout > cost).astype(int),
    })


async def run_analyze(chunks_dir: str, out_txt: str):
    files = sorted(glob.glob(os.path.join(chunks_dir, "weather_chunk_*.csv")))
    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    if not dfs:
        msg = "[!] هیچ دیتایی در chunkها پیدا نشد."
        print(msg, flush=True)
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(msg)
        return

    raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["event_id", "bucket_idx"], keep="last")
    raw = raw.sort_values(["event_date", "event_id", "bucket_idx"]).reset_index(drop=True)
    raw.to_csv("poly_weather_1y_raw.csv", index=False)

    # فیلتر ایونت‌های کاملاً سالم (دقیقاً یک برنده و حداقل ۳ بازه دمایی)
    ev_win_sum = raw.groupby("event_id")["winner"].sum()
    valid_evs = ev_win_sum[ev_win_sum == 1].index
    df = raw[raw["event_id"].isin(valid_evs)].copy().reset_index(drop=True)

    if df.empty:
        msg = "[!] هیچ ایونت معتبرِ تسویه‌شده‌ای برای تحلیل وجود ندارد."
        print(msg, flush=True)
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(msg)
        return

    min_d, max_d = str(df["event_date"].min()), str(df["event_date"].max())
    d0 = datetime.strptime(min_d, "%Y-%m-%d")
    d1 = datetime.strptime(max_d, "%Y-%m-%d")
    total_days = max(1.0, float((d1 - d0).days + 1))
    ev_dates = sorted(df["event_date"].unique())
    split_date = ev_dates[len(ev_dates) // 2]

    # محاسبه شاخص فاووریت در هر ایونت (در زمان‌های T-18h، T-12h، T-6h) برای تشخیص همسایه‌ها و بازه‌های دور
    for h in [18, 12, 6]:
        col = f"sig_p_{h}"
        fav_idx = (
            df.dropna(subset=[col])
            .sort_values([col, "total_vol"], ascending=[False, False])
            .drop_duplicates("event_id")
            .set_index("event_id")["bucket_idx"]
        )
        df[f"dist_fav_{h}"] = (df["bucket_idx"] - df["event_id"].map(fav_idx)).abs()

    # دانلود پیش‌بینی تاریخی Open-Meteo و تطبیق با بازه‌های دمایی
    fc_map = await fetch_open_meteo_forecasts(df["city"].unique().tolist(), min_d, max_d)
    fc_vals = [fc_map.get((c, d), np.nan) for c, d in zip(df["city"].values, df["event_date"].values)]
    df["fc_temp"] = fc_vals
    fc_arr = df["fc_temp"].values
    lo_arr = df["low_temp"].values
    hi_arr = df["high_temp"].values
    # تطبیق بازه پیش‌بینی با درنظر گرفتن گرد شدن دمای ایستگاه (±0.5 درجه)
    df["fc_hit"] = (
        np.isfinite(fc_arr) &
        (fc_arr >= (lo_arr - 0.5)) &
        (fc_arr <= (hi_arr + 0.5))
    )
    # فاصله بازه از پیش‌بینی مدل (برای خرید همسایه پیش‌بینی)
    mid_arr = np.where(lo_arr < -900, hi_arr - 0.5, np.where(hi_arr > 900, lo_arr + 0.5, (lo_arr + hi_arr) / 2.0))
    df["fc_diff"] = np.abs(fc_arr - mid_arr)

    n_events = df["event_id"].nunique()
    n_cities = df["city"].nunique()
    ev_vol = df.groupby("event_id")["total_vol"].sum()

    lines = []
    lines.append("=" * 124)
    lines.append(f"🌦️ گزارش جامع بک‌تست ۱ ساله مارکت‌های آب‌وهوای پلی‌مارکت ({min_d} تا {max_d} | {n_events:,} ایونت | {len(df):,} بازه | {n_cities} شهر)")
    lines.append(f"   میانه حجم معاملات هر ایونت: {ev_vol.median():,.0f} سهم | مرز مقایسه ۶ ماه اول/دوم: {split_date}")
    lines.append("=" * 124)

    # =================== جدول ۱: شکار ارزان (Lotto / Tail YES) ===================
    t1_defs = [
        ("1A) خرید لیمیت YES روی $0.01 (همه بازه‌ها | صف≥20)", make_limit_yes_trades(df, 0.01, "vol_y01", 20.0, 20.0), "20sh ($0.20)"),
        ("1B) خرید لیمیت YES روی $0.02 (همه بازه‌ها | صف≥20)", make_limit_yes_trades(df, 0.02, "vol_y02", 20.0, 20.0), "20sh ($0.40)"),
        ("1C) خرید لیمیت YES روی $0.03 (همه بازه‌ها | صف≥20)", make_limit_yes_trades(df, 0.03, "vol_y03", 20.0, 20.0), "20sh ($0.60)"),
        ("1D) خرید لیمیت YES روی $0.05 (همه بازه‌ها | صف≥20)", make_limit_yes_trades(df, 0.05, "vol_y05", 20.0, 20.0), "20sh ($1.00)"),
        ("1E) خرید لیمیت YES روی $0.10 (همه بازه‌ها | صف≥20)", make_limit_yes_trades(df, 0.10, "vol_y10", 20.0, 20.0), "20sh ($2.00)"),
        ("1F) همسایه فاووریت (±1 بازه در T-18h) روی YES≤$0.03", make_limit_yes_trades(df, 0.03, "vol_y03", 20.0, 20.0, df["dist_fav_18"] == 1), "20sh ($0.60)"),
        ("1G) همسایه فاووریت (±1 بازه در T-18h) روی YES≤$0.05", make_limit_yes_trades(df, 0.05, "vol_y05", 20.0, 20.0, df["dist_fav_18"] == 1), "20sh ($1.00)"),
        ("1H) شکار ارزان زمان‌دار (T-18h | YES بین $0.02-$0.08)", make_timed_yes_trades(df, 18, 0.02, 0.08, 15.0, 1.0), "$1/tr"),
        ("1I) شکار ارزان زمان‌دار (T-12h | YES بین $0.02-$0.08)", make_timed_yes_trades(df, 12, 0.02, 0.08, 15.0, 1.0), "$1/tr"),
    ]
    t1_rows = [r for nm, td, st in t1_defs if (r := eval_trades_table(nm, td, split_date, total_days, st))]
    lines.append("\n=== ۱. خانواده اول: شکار بازه‌های ارزان و خطای پیش‌بینی (Lotto / Tail YES) ===")
    if t1_rows:
        lines.append(pd.DataFrame(t1_rows).to_string(index=False))

    # =================== جدول ۲: فروش گزینه‌های بعید (BUY NO) + شکار ساعات آخر ===================
    t2_defs = [
        ("2A) فروش گزینه‌های پرت (BUY NO در T-18h | YES $0.04-$0.15)", make_timed_no_trades(df, 18, 0.04, 0.15, 15.0, 2.0), "$2/tr"),
        ("2B) فروش گزینه‌های پرت دور از فاووریت (dist≥2 | T-18h)", make_timed_no_trades(df, 18, 0.04, 0.18, 15.0, 2.0, df["dist_fav_18"] >= 2), "$2/tr"),
        ("2C) فروش گزینه‌های پرت (BUY NO در T-12h | YES $0.04-$0.15)", make_timed_no_trades(df, 12, 0.04, 0.15, 15.0, 2.0), "$2/tr"),
        ("2D) لیمیت BUY NO روی $0.90 (وقتی YES≥$0.10 | dist≥2)", make_limit_no_trades(df, 0.90, "vol_n10", 20.0, 2.0, df["dist_fav_18"] >= 2), "$2/tr"),
        ("2E) شکار فاووریت میانی (T-18h | YES بین $0.35-$0.65)", make_timed_yes_trades(df, 18, 0.35, 0.65, 15.0, 2.0), "$2/tr"),
        ("2F) شکار فاووریت قوی (T-12h | YES بین $0.60-$0.85)", make_timed_yes_trades(df, 12, 0.60, 0.85, 15.0, 2.0), "$2/tr"),
        ("2G) شکار ساعات آخر METAR (T-6h | YES بین $0.82-$0.94)", make_timed_yes_trades(df, 6, 0.82, 0.94, 15.0, 2.0), "$2/tr"),
        ("2H) شکار ساعات آخر METAR (T-3h | YES بین $0.85-$0.96)", make_timed_yes_trades(df, 3, 0.85, 0.96, 15.0, 2.0), "$2/tr"),
        ("2I) شکار قطعی دقیقه ۹۰ (T-1h | YES بین $0.90-$0.98)", make_timed_yes_trades(df, 1, 0.90, 0.98, 15.0, 2.0), "$2/tr"),
    ]
    t2_rows = [r for nm, td, st in t2_defs if (r := eval_trades_table(nm, td, split_date, total_days, st))]
    lines.append("\n=== ۲. خانواده دوم: فروش گزینه‌های بعید (BUY NO) و شکار نتایج تقریباً قطعی ساعات آخر ===")
    if t2_rows:
        lines.append(pd.DataFrame(t2_rows).to_string(index=False))

    # =================== جدول ۳: استراتژی مدل هواشناسی Open-Meteo + Straddle ۲-بازه ===================
    # محاسبه Straddle: خرید هم‌زمان ۲ بازه برتر در T-12h وقتی جمع قیمتشان < 0.78
    strad_rows = []
    for ev_id, g in df.groupby("event_id"):
        g_ok = g.dropna(subset=["sig_p_12", "exec_p_12"])
        g_ok = g_ok[g_ok["exec_v_12"] >= 15.0]
        if len(g_ok) < 2:
            continue
        top2 = g_ok.nlargest(2, "sig_p_12")
        if top2["sig_p_12"].sum() <= 0.78 and top2["exec_p_12"].sum() <= 0.85:
            # سرمایه‌گذاری مساوی برای دریافت پرداخت یکسان در صورت برد هر کدام
            p_sum = float(top2["exec_p_12"].sum())
            shares_eq = 2.0 / p_sum
            won_any = int(top2["winner"].sum() >= 1)
            pay = shares_eq if won_any else 0.0
            strad_rows.append({
                "event_date": top2["event_date"].iloc[0],
                "city": top2["city"].iloc[0],
                "cost": 2.0,
                "payout": pay,
                "pnl": pay - 2.0,
                "win": won_any,
            })
    df_strad = pd.DataFrame(strad_rows)

    fc_hit_mask = df["fc_hit"].values
    fc_near_mask = np.isfinite(df["fc_diff"].values) & (df["fc_diff"].values <= 1.5)
    t3_defs = [
        ("3A) مدل Open-Meteo (T-18h | بازه پیش‌بینی با YES≤$0.40)", make_timed_yes_trades(df, 18, 0.02, 0.40, 15.0, 2.0, fc_hit_mask), "$2/tr"),
        ("3B) مدل Open-Meteo (T-18h | بازه پیش‌بینی با YES≤$0.60)", make_timed_yes_trades(df, 18, 0.02, 0.60, 15.0, 2.0, fc_hit_mask), "$2/tr"),
        ("3C) مدل Open-Meteo (T-12h | بازه پیش‌بینی با YES≤$0.45)", make_timed_yes_trades(df, 12, 0.02, 0.45, 15.0, 2.0, fc_hit_mask), "$2/tr"),
        ("3D) مدل Open-Meteo (T-12h | بازه پیش‌بینی با YES≤$0.70)", make_timed_yes_trades(df, 12, 0.02, 0.70, 15.0, 2.0, fc_hit_mask), "$2/tr"),
        ("3E) مدل Open-Meteo ارزان‌یاب (T-12h | فاصله≤1.5° و YES≤$0.20)", make_timed_yes_trades(df, 12, 0.02, 0.20, 15.0, 2.0, fc_near_mask), "$2/tr"),
        ("3F) خلاف مدل (BUY NO در T-12h وقتی مدل >3° دور است | YES≥$0.08)", make_timed_no_trades(df, 12, 0.08, 0.35, 15.0, 2.0, np.isfinite(df["fc_diff"].values) & (df["fc_diff"].values >= 3.0)), "$2/tr"),
        ("3G) Straddle دو بازه برتر (T-12h | جمع قیمت ≤ $0.78)", df_strad, "$2/ev"),
    ]
    t3_rows = [r for nm, td, st in t3_defs if (r := eval_trades_table(nm, td, split_date, total_days, st))]
    lines.append("\n=== ۳. خانواده سوم: لبه مدل هواشناسی (Open-Meteo در برابر قیمت پلی‌مارکت) + Straddle ===")
    if t3_rows:
        lines.append(pd.DataFrame(t3_rows).to_string(index=False))

    # =================== جدول ۴: انتخاب بهترین استراتژی + روند ماه‌به‌ماه (تشخیص پچ) ===================
    all_candidates = t1_defs + t2_defs + t3_defs
    best_name, best_td, best_score = None, None, -999.0
    for nm, td, _ in all_candidates:
        if td is None or len(td) < 50:
            continue
        r = eval_trades_table(nm, td, split_date, total_days, "")
        if r and r["t_stat"] > best_score and r["2nd6M%"] > 0:
            best_score = r["t_stat"]
            best_name = nm
            best_td = td

    if best_td is not None:
        bt = best_td.copy()
        bt["month"] = bt["event_date"].str.slice(0, 7)
        m_rows = []
        for mo, g in bt.groupby("month"):
            c_sum = float(g["cost"].sum())
            p_sum = float(g["pnl"].sum())
            m_rows.append({
                "Month": mo,
                "Trades": len(g),
                "Wins": int(g["win"].sum()),
                "WR%": round(float(g["win"].mean() * 100.0), 1),
                "ROI%": round(p_sum / c_sum * 100.0, 1) if c_sum > 0 else 0.0,
                "NetPnL": f"${p_sum:+.1f}",
            })
        lines.append(f"\n=== ۴. روند ماه‌به‌ماه قوی‌ترین استراتژی کشف‌شده ({best_name}) — بررسی سلامت و پچ نشدن ===")
        lines.append(pd.DataFrame(m_rows).to_string(index=False))

        # =================== جدول ۵: رتبه‌بندی شهرها روی استراتژی برتر + $0.03 لیمیت ===================
        c_rows = []
        lotto3 = make_limit_yes_trades(df, 0.03, "vol_y03", 20.0, 20.0)
        for city, g_ev in df.groupby("city"):
            n_ev_c = g_ev["event_id"].nunique()
            if n_ev_c < 15:
                continue
            med_v = float(g_ev.groupby("event_id")["total_vol"].sum().median())
            gb = bt[bt["city"] == city]
            gl = lotto3[lotto3["city"] == city] if not lotto3.empty else pd.DataFrame()
            b_roi = (float(gb["pnl"].sum()) / float(gb["cost"].sum()) * 100.0) if (len(gb) >= 10 and gb["cost"].sum() > 0) else np.nan
            l_roi = (float(gl["pnl"].sum()) / float(gl["cost"].sum()) * 100.0) if (len(gl) >= 10 and gl["cost"].sum() > 0) else np.nan
            c_rows.append({
                "City": city,
                "Events": n_ev_c,
                "MedEvVol": int(med_v),
                "BestStrat_Tr": len(gb),
                "BestStrat_ROI%": round(b_roi, 1) if not np.isnan(b_roi) else -999.0,
                "BestStrat_PnL": f"${gb['pnl'].sum():+.1f}" if len(gb) else "$0",
                "Lotto3c_ROI%": round(l_roi, 1) if not np.isnan(l_roi) else -999.0,
            })
        if c_rows:
            lines.append("\n=== ۵. رتبه‌بندی شهرها (نقدینگی و سوددهی استراتژی برتر در هر شهر) ===")
            lines.append(pd.DataFrame(c_rows).sort_values("BestStrat_ROI%", ascending=False).to_string(index=False))

    # =================== جدول ۶: تست عمق صف روی شکار ارزان ($0.01 تا $0.05) ===================
    q_rows = []
    for p_val, v_col in [(0.01, "vol_y01"), (0.02, "vol_y02"), (0.03, "vol_y03"), (0.05, "vol_y05")]:
        qr = {"Entry_Price": f"YES <= ${p_val:.2f}"}
        for mv in [10.0, 25.0, 50.0, 150.0]:
            td = make_limit_yes_trades(df, p_val, v_col, mv, 10.0)
            if td is not None and len(td) >= 20:
                roi_v = td["pnl"].sum() / td["cost"].sum() * 100.0
                wr_v = td["win"].mean() * 100.0
                qr[f"Vol>={int(mv)} (WR|ROI)"] = f"{wr_v:.1f}% | {roi_v:+.0f}%"
            else:
                qr[f"Vol>={int(mv)} (WR|ROI)"] = "-"
        q_rows.append(qr)
    lines.append("\n=== ۶. تست عمق صف و نقدینگی روی شکار ارزان آب‌وهوا ===")
    lines.append(pd.DataFrame(q_rows).to_string(index=False))

    final_text = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(final_text)
    print("\n" + final_text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["discover", "fetch", "analyze"], required=True)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--catalog", type=str, default="weather_catalog.json")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=6)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--out", type=str, default="weather_1y_master_report.txt")
    args = parser.parse_args()

    if args.mode == "discover":
        asyncio.run(discover_weather_events(args.days, args.catalog))
    elif args.mode == "fetch":
        asyncio.run(run_fetch_chunk(args.catalog, args.chunk, args.total_chunks))
    else:
        asyncio.run(run_analyze(args.chunks_dir, args.out))
