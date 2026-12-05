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
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

# ===================== تنظیمات آزمایشگاه جامع بیت‌کوین =====================
SHARES = 10.0                 # مبنای محاسبه سود: ۱۰ سهم روی $0.01
ENTRY_PRICE = 0.01
DEFAULT_MIN_QUEUE = 15.0      # شرط صف استاندارد
CONCURRENCY_PASS1 = 12
CONCURRENCY_PASS2 = 6
MAX_TRADE_PAGES = 10

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
TZ_IR = timezone(timedelta(hours=3, minutes=30))
TZ_NY = ZoneInfo("America/New_York")

MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december"
]

TF_CSV_FIELDS = [
    "tf", "ts", "status", "winner_idx",
    "v0_01c", "v1_01c", "v0_02c", "v1_02c", "trades_cnt"
]
# ===========================================================================


def append_rows_csv(csv_path: str, rows: list):
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TF_CSV_FIELDS)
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
                    await asyncio.sleep(1.0 * (attempt + 1) + random.uniform(0.1, 0.5))
                    continue
                if resp.status in (400, 404):
                    return "NOT_FOUND"
        except Exception:
            await asyncio.sleep(0.4 * (attempt + 1))
    return None


# ==============================================================================
# بخش ۱: دانلود دیتای ۵ دقیقه‌ای بایننس + آزمایشگاه فیلترها روی فایل ۶ ماهه BTC 5m
# ==============================================================================

async def fetch_binance_5m_klines(start_ts: int, end_ts: int) -> pd.DataFrame:
    """دانلود سریع کندل‌های ۵ دقیقه‌ای BTCUSDT از اندپوینت رسمی بدون تحریم بایننس"""
    endpoints = [
        ("https://data-api.binance.vision/api/v3/klines", "BTCUSDT"),
        ("https://api.binance.us/api/v3/klines", "BTCUSDT"),
        ("https://api.binance.com/api/v3/klines", "BTCUSDT"),
    ]
    step_ms = 300_000
    chunk_span = 1000 * step_ms
    starts = list(range(start_ts * 1000, end_ts * 1000 + 1, chunk_span))

    connector = aiohttp.TCPConnector(limit=10, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        chosen_url, chosen_sym = None, None
        for url, sym in endpoints:
            test = await fetch_json(session, url, {"symbol": sym, "interval": "5m", "limit": 2}, retries=2)
            if isinstance(test, list) and len(test) > 0:
                chosen_url, chosen_sym = url, sym
                print(f"[Binance] اندپوینت متصل شد: {url}", flush=True)
                break

        if not chosen_url:
            print("[Binance] ⚠️ خطا در اتصال به API بایننس؛ تست‌های مبتنی بر بایننس رد می‌شوند.", flush=True)
            return pd.DataFrame()

        sem = asyncio.Semaphore(6)
        all_rows = []

        async def grab(s_ms: int):
            e_ms = min(s_ms + chunk_span - step_ms, end_ts * 1000)
            async with sem:
                data = await fetch_json(
                    session, chosen_url,
                    {"symbol": chosen_sym, "interval": "5m", "startTime": s_ms, "endTime": e_ms, "limit": 1000},
                    retries=4
                )
                if isinstance(data, list):
                    for k in data:
                        all_rows.append((
                            int(k[0]) // 1000,
                            float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])
                        ))

        await asyncio.gather(*(grab(s) for s in starts))

    if not all_rows:
        return pd.DataFrame()

    bdf = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "vol"])
    bdf = bdf.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    return bdf


def build_lagged_binance_features(bdf: pd.DataFrame) -> pd.DataFrame:
    """ساخت ویژگی‌های کاملاً بدون نگاه به آینده (همه شاخص‌ها مربوط به قبل از شروع کندل ts)"""
    full_idx = np.arange(int(bdf["ts"].min()), int(bdf["ts"].max()) + 1, 300)
    g = bdf.set_index("ts").reindex(full_idx)

    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["vol"]
    rng_pct = (h - l) / o * 100.0
    body_pct = (c - o).abs() / o * 100.0
    wick_ratio = (rng_pct - body_pct) / rng_pct.replace(0, np.nan)
    is_green = (c > o).astype(float)
    is_red = (c < o).astype(float)
    ret_5m = (c - o) / o * 100.0

    # تعداد کندل‌های هم‌رنگ متوالیِ منتهی به کندل قبلی (shift 1)
    g_prev = is_green.shift(1).fillna(0).values
    r_prev = is_red.shift(1).fillna(0).values
    streak_g = np.zeros(len(g), dtype=int)
    streak_r = np.zeros(len(g), dtype=int)
    cg = cr = 0
    for i in range(len(g)):
        if g_prev[i] == 1:
            cg += 1; cr = 0
        elif r_prev[i] == 1:
            cr += 1; cg = 0
        else:
            cg = cr = 0
        streak_g[i] = cg
        streak_r[i] = cr

    feat = pd.DataFrame(index=g.index)
    feat["btc_open"] = o  # قیمت لحظه باز شدن کندل فعلی (دقیقاً در ثانیه 0 معلوم است)

    # شاخص‌های کندل قبلی و پنجره ۱ ساعته گذشته (همگی shift(1))
    prev_rng = rng_pct.shift(1)
    ma12_rng = prev_rng.rolling(12, min_periods=6).mean()
    ma48_rng = prev_rng.rolling(48, min_periods=24).mean()
    prev_vol = v.shift(1)
    ma12_vol = prev_vol.rolling(12, min_periods=6).mean()

    feat["prev_rng_pct"] = prev_rng
    feat["ma12_rng_pct"] = ma12_rng
    feat["rng_ratio_1h"] = prev_rng / ma12_rng.replace(0, np.nan)
    feat["squeeze_ratio"] = ma12_rng / ma48_rng.replace(0, np.nan)
    feat["vol_ratio_1h"] = prev_vol / ma12_vol.replace(0, np.nan)
    feat["wick_ma6"] = wick_ratio.shift(1).rolling(6, min_periods=3).mean()
    feat["ret_15m_abs"] = ((c.shift(1) - o.shift(3)) / o.shift(3) * 100.0).abs()
    feat["ret_1h_abs"] = ((c.shift(1) - o.shift(12)) / o.shift(12) * 100.0).abs()
    feat["prev_ret_5m"] = ret_5m.shift(1)
    feat["streak_g"] = streak_g
    feat["streak_r"] = streak_r
    feat["max_streak"] = np.maximum(streak_g, streak_r)

    # فاصله قیمت باز شدن از اعداد رند $500 و $1000 بیت‌کوین
    feat["dist_500"] = np.minimum(o % 500.0, 500.0 - (o % 500.0))
    feat["dist_1000"] = np.minimum(o % 1000.0, 1000.0 - (o % 1000.0))

    feat = feat.reset_index().rename(columns={"index": "ts"})
    return feat


def eval_filter_row(name: str, sub: pd.DataFrame, split_ts: int, total_days: float):
    """ارزیابی یک فیلتر دوطرفه روی کل دوره + آزمون اعتبارسنجی نیمه اول در برابر نیمه دوم"""
    n = len(sub)
    if n < 40:
        return None
    wins = int(sub["win"].sum())
    wr = wins / n * 100.0
    net = float(sub["pnl"].sum())
    cost = float(sub["cost"].sum())
    roi = (net / cost * 100.0) if cost > 0 else 0.0
    pnl_v = sub["pnl"].values
    std = float(np.std(pnl_v, ddof=1)) if n > 1 else 0.0
    t_st = (float(np.mean(pnl_v)) / (std / math.sqrt(n))) if std > 0 else 0.0

    # تفکیک ۳ ماه اول و ۳ ماه دوم
    h1 = sub[sub["ts"] < split_ts]
    h2 = sub[sub["ts"] >= split_ts]
    wr1 = (h1["win"].sum() / len(h1) * 100.0) if len(h1) >= 15 else np.nan
    wr2 = (h2["win"].sum() / len(h2) * 100.0) if len(h2) >= 15 else np.nan

    est_mo = (net / max(1.0, total_days)) * 30.0
    est_mo_20m = ((net - 0.20 * wins * SHARES * 0.99) / max(1.0, total_days)) * 30.0

    # حکم پایداری
    if not np.isnan(wr1) and not np.isnan(wr2):
        if wr1 >= 2.0 and wr2 >= 2.0 and t_st >= 2.0:
            verdict = "🔥 طلایی (هر ۲ نیمه >2%)"
        elif wr1 >= 1.75 and wr2 >= 1.75 and t_st >= 2.0:
            verdict = "✅ پایدار و قوی"
        elif wr1 > 1.25 and wr2 > 1.25:
            verdict = "➖ معمولی (نزدیک پایه)"
        else:
            verdict = "⚠️ ناپایدار/تک‌نیمه‌ای"
    else:
        verdict = "➖ نمونه کم"

    return {
        "Filter_Name": name,
        "Candles": n,
        "Wins": wins,
        "WR%": round(wr, 2),
        "1st3M%": round(wr1, 2) if not np.isnan(wr1) else -1.0,
        "2nd3M%": round(wr2, 2) if not np.isnan(wr2) else -1.0,
        "ROI%": round(roi, 1),
        "Mo_10sh": f"${est_mo:+.0f}",
        "Mo_20%m": f"${est_mo_20m:+.0f}",
        "t_stat": round(t_st, 2),
        "Status": verdict,
    }


def eval_onesided(name: str, sub: pd.DataFrame, target_side_arr: np.ndarray, split_ts: int, total_days: float):
    """ارزیابی استراتژی تک‌سمتی (فقط خرید یک سمت $0.01 برای نصف کردن هزینه)"""
    if len(sub) < 40:
        return None
    f0 = sub["f0_01c"].values == 1
    f1 = sub["f1_01c"].values == 1
    w = sub["winner_idx"].values

    filled = np.where(target_side_arr == 0, f0, f1)
    won = filled & (w == target_side_arr)

    n_f = int(filled.sum())
    if n_f < 30:
        return None
    wins = int(won.sum())
    cost = n_f * (SHARES * ENTRY_PRICE)
    pnl_vec = np.where(won, SHARES, 0.0) - np.where(filled, SHARES * ENTRY_PRICE, 0.0)
    pnl_f = pnl_vec[filled]
    net = float(pnl_f.sum())
    wr = wins / n_f * 100.0
    roi = (net / cost * 100.0) if cost > 0 else 0.0
    std = float(np.std(pnl_f, ddof=1)) if n_f > 1 else 0.0
    t_st = (float(np.mean(pnl_f)) / (std / math.sqrt(n_f))) if std > 0 else 0.0

    m1 = filled & (sub["ts"].values < split_ts)
    m2 = filled & (sub["ts"].values >= split_ts)
    wr1 = (won[m1].sum() / m1.sum() * 100.0) if m1.sum() >= 15 else np.nan
    wr2 = (won[m2].sum() / m2.sum() * 100.0) if m2.sum() >= 15 else np.nan
    est_mo = (net / max(1.0, total_days)) * 30.0

    return {
        "OneSided_Strategy": name,
        "Fills": n_f,
        "Wins": wins,
        "WR%": round(wr, 2),
        "1st3M%": round(wr1, 2) if not np.isnan(wr1) else -1.0,
        "2nd3M%": round(wr2, 2) if not np.isnan(wr2) else -1.0,
        "ROI%": round(roi, 1),
        "Mo_10sh": f"${est_mo:+.0f}",
        "t_stat": round(t_st, 2),
    }


async def run_5m_deep_lab(csv_path: str, out_txt: str):
    lines = []
    if not os.path.exists(csv_path):
        msg = f"[!] فایل ۶ ماهه {csv_path} پیدا نشد؛ بخش آزمایشگاه 5m رد شد."
        print(msg, flush=True)
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(msg)
        return

    raw = pd.read_csv(csv_path).drop_duplicates(subset=["ts"], keep="last")
    ok = raw[raw["status"] == "OK"].copy().sort_values("ts").reset_index(drop=True)

    f0 = ok["f0_01c"].values == 1
    f1 = ok["f1_01c"].values == 1
    w = ok["winner_idx"].values
    ok["filled"] = (f0 | f1).astype(int)
    ok["cost"] = (f0.astype(float) + f1.astype(float)) * (SHARES * ENTRY_PRICE)
    ok["payout"] = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
    ok["pnl"] = ok["payout"] - ok["cost"]
    ok["win"] = (ok["pnl"] > 0).astype(int)

    # ساخت ویژگی‌های کندل قبلیِ خود پلی‌مارکت (دقیقاً ts - 300 بدون نگاه به آینده)
    prev_map = ok.set_index("ts")[["win"]].copy()
    has_tc = "trades_cnt" in ok.columns
    has_02c = ("f0_02c" in ok.columns) and ("f1_02c" in ok.columns)
    if has_tc:
        prev_map["trades_cnt"] = ok.set_index("ts")["trades_cnt"]
    if has_02c:
        prev_map["both_02c"] = ((ok.set_index("ts")["f0_02c"] == 1) & (ok.set_index("ts")["f1_02c"] == 1)).astype(int)

    prev_ts = ok["ts"].values - 300
    ok["prev_poly_win"] = prev_map["win"].reindex(prev_ts).values
    if has_tc:
        ok["prev_poly_tc"] = prev_map["trades_cnt"].reindex(prev_ts).values
    if has_02c:
        ok["prev_poly_both02"] = prev_map["both_02c"].reindex(prev_ts).values

    # تاریخ و زمان دقیق UTC و ایران
    dt_utc_list = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in ok["ts"].values]
    ok["utc_hour"] = [d.hour for d in dt_utc_list]
    ok["utc_min"] = [d.minute for d in dt_utc_list]
    ok["utc_dow"] = [d.weekday() for d in dt_utc_list]  # 0=Mon ... 4=Fri
    ok["utc_mod"] = ok["utc_hour"] * 60 + ok["utc_min"]

    df = ok[ok["filled"] == 1].copy().reset_index(drop=True)
    min_ts, max_ts = int(df["ts"].min()), int(df["ts"].max())
    split_ts = int(np.median(df["ts"].values))
    total_days = max(1.0, (max_ts - min_ts) / 86400.0)

    # دانلود دیتای ۶ ماهه بایننس
    bdf = await fetch_binance_5m_klines(min_ts - 7200, max_ts + 300)
    has_bn = not bdf.empty
    if has_bn:
        feat = build_lagged_binance_features(bdf)
        df = df.merge(feat, on="ts", how="left")

    lines.append("=" * 116)
    lines.append(f"🧪 بخش الف: آزمایشگاه ۶ ماهه BTC 5m ({len(df):,} کندل | ۱۰ سهم روی $0.01 | اعتبارسنجی ۳ ماه اول در برابر ۳ ماه دوم)")
    lines.append("=" * 116)

    # ---- ۱. تست رویدادمحور (Event-based) ----
    ev_defs = [
        ("پایه کل ۲۴ ساعت (Baseline)", np.ones(len(df), dtype=bool)),
        ("بسته شدن کندل روزانه (00:00-00:15 UTC | 03:30 ایران)", (df["utc_hour"] == 0) & (df["utc_min"] <= 15)),
        ("پنجره تسویه فاندینگ 8 ساعته (00/08/16 UTC ±10m)", (df["utc_hour"].isin([0, 8, 16]) & (df["utc_min"] <= 10)) | (df["utc_hour"].isin([23, 7, 15]) & (df["utc_min"] >= 50))),
        ("سررسید آپشن دریبیت (جمعه 07:30-08:30 UTC | 11:00 ایران)", (df["utc_dow"] == 4) & (df["utc_mod"] >= 450) & (df["utc_mod"] <= 510)),
        ("پنجره اخبار کلان آمریکا (سه‌تاپنج 12:25-13:45 UTC)", (df["utc_dow"].isin([1, 2, 3])) & (df["utc_mod"] >= 745) & (df["utc_mod"] <= 825)),
        ("باز شدن بازار سهام آمریکا (دوتاجمعه 13:25-14:30 UTC)", (df["utc_dow"] <= 4) & (df["utc_mod"] >= 805) & (df["utc_mod"] <= 870)),
        ("سشن پیش‌گشایش و اخبار (همه روزها 12:00-14:00 UTC)", df["utc_hour"].isin([12, 13])),
    ]
    ev_rows = [r for name, m in ev_defs if (r := eval_filter_row(name, df[m], split_ts, total_days))]
    lines.append("\n=== ۱. آزمون پنجره‌های رویدادمحور بیت‌کوین (فاندینگ، آپشن دریبیت، اخبار آمریکا) ===")
    lines.append(pd.DataFrame(ev_rows).to_string(index=False))

    # ---- ۲. تست فیلترهای دمای بازار بایننس + تب اردربوک پلی‌مارکت ----
    flt_defs = []
    flt_defs.append(("پایه کل ۲۴ ساعت (Baseline)", np.ones(len(df), dtype=bool)))
    flt_defs.append(("پلی‌مارکت: کندل قبلی برد $0.01 داشته", df["prev_poly_win"] == 1))
    if has_02c:
        flt_defs.append(("پلی‌مارکت: کندل قبلی دوطرفه به $0.02 خورده", df["prev_poly_both02"] == 1))
    if has_tc:
        q80_tc = df["prev_poly_tc"].quantile(0.80)
        q20_tc = df["prev_poly_tc"].quantile(0.20)
        flt_defs.append(("پلی‌مارکت: تب معاملات (۲۰٪ پرمعامله‌ترین قبلی)", df["prev_poly_tc"] >= q80_tc))
        flt_defs.append(("پلی‌مارکت: بازار خلوت (۲۰٪ کم‌معامله‌ترین قبلی)", df["prev_poly_tc"] <= q20_tc))

    if has_bn:
        q20_rng = df["ma12_rng_pct"].quantile(0.20)
        q80_rng = df["ma12_rng_pct"].quantile(0.80)
        q20_sqz = df["squeeze_ratio"].quantile(0.20)
        q80_wck = df["wick_ma6"].quantile(0.75)
        q20_wck = df["wick_ma6"].quantile(0.25)

        flt_defs.extend([
            ("بایننس: نوسان ۱ ساعته خیلی پایین (آرامش <20%)", df["ma12_rng_pct"] <= q20_rng),
            ("بایننس: نوسان ۱ ساعته خیلی بالا (طوفان >80%)", df["ma12_rng_pct"] >= q80_rng),
            ("بایننس: فشردگی شدید نوسان (Squeeze <20%)", df["squeeze_ratio"] <= q20_sqz),
            ("بایننس: شوک ناگهانی کندل قبلی (رنج > 2x میانگین)", df["rng_ratio_1h"] >= 2.0),
            ("بایننس: کندل قبلی خیلی آرام (رنج < 0.5x میانگین)", df["rng_ratio_1h"] <= 0.5),
            ("بایننس: انفجار حجم کندل قبلی (> 2.2x میانگین)", df["vol_ratio_1h"] >= 2.2),
            ("بایننس: بازار شلاق‌زن/سایه‌بلند (Wick >75%)", df["wick_ma6"] >= q80_wck),
            ("بایننس: بازار رونددار صاف (Wick <25%)", df["wick_ma6"] <= q20_wck),
            ("بایننس: حرکت تند ۱۵ دقیقه اخیر (> 0.5%)", df["ret_15m_abs"] >= 0.50),
            ("بایننس: بازار رنج ۱۵ دقیقه اخیر (< 0.10%)", df["ret_15m_abs"] <= 0.10),
            ("بایننس: خستگی روند (۴+ کندل هم‌رنگ متوالی)", df["max_streak"] >= 4),
            ("بایننس: خستگی شدید (۵+ کندل هم‌رنگ متوالی)", df["max_streak"] >= 5),
            ("بایننس: نزدیک عدد رند $1,000 (فاصله < $75)", df["dist_1000"] <= 75.0),
            ("بایننس: نزدیک عدد رند $500 (فاصله < $50)", df["dist_500"] <= 50.0),
            ("بایننس: وسط رنج (دور از اعداد رند > $150)", df["dist_500"] >= 150.0),
            # ترکیب‌های هوشمند
            ("ترکیب A: نوسان پایین/متوسط + حذف روندهای تند", (df["ma12_rng_pct"] <= q80_rng) & (df["ret_15m_abs"] < 0.50)),
            ("ترکیب B: بازار آرام یا شلاق‌زن (Wick>50% & رنج 15m<0.25%)", (df["wick_ma6"] >= df["wick_ma6"].median()) & (df["ret_15m_abs"] <= 0.25)),
            ("ترکیب C: نوسان بالا + شوک کندل قبلی", (df["ma12_rng_pct"] >= q80_rng) | (df["rng_ratio_1h"] >= 1.8)),
        ])

    flt_rows = [r for name, m in flt_defs if (r := eval_filter_row(name, df[pd.Series(m, index=df.index).fillna(False)], split_ts, total_days))]
    df_flt = pd.DataFrame(flt_rows).sort_values(by="WR%", ascending=False)
    lines.append("\n=== ۲. آزمون فیلترهای دمای بازار (بایننس) و تب اردربوک (پلی‌مارکت) — مرتب بر اساس وین‌ریت ===")
    lines.append(df_flt.to_string(index=False))

    # ---- ۳. تست تک‌سمتی (Contrarian vs Momentum) ----
    if has_bn:
        os_rows = []
        # بعد از کندل قبلی سبز/قرمز
        m_nz = df["prev_ret_5m"].notna() & (df["prev_ret_5m"] != 0)
        sub_nz = df[m_nz]
        # خلاف جهت کندل قبلی (اگر قبلی سبز بود بخر DOWN=1، اگر قرمز بود بخر UP=0)
        contra_1 = np.where(sub_nz["prev_ret_5m"].values > 0, 1, 0)
        momo_1 = np.where(sub_nz["prev_ret_5m"].values > 0, 0, 1)
        for nm, s_df, tgt in [
            ("تک‌سمتی: همیشه خلاف جهت کندل قبلی", sub_nz, contra_1),
            ("تک‌سمتی: همیشه هم‌جهت کندل قبلی", sub_nz, momo_1),
        ]:
            if r := eval_onesided(nm, s_df, tgt, split_ts, total_days):
                os_rows.append(r)

        for k_st in [3, 4, 5]:
            mk = df["max_streak"] >= k_st
            sk = df[mk]
            if len(sk) >= 40:
                tgt_contra = np.where(sk["streak_g"].values >= k_st, 1, 0)
                tgt_momo = np.where(sk["streak_g"].values >= k_st, 0, 1)
                if r := eval_onesided(f"تک‌سمتی: خلاف جهت بعد از {k_st}+ کندل هم‌رنگ", sk, tgt_contra, split_ts, total_days):
                    os_rows.append(r)
                if r := eval_onesided(f"تک‌سمتی: هم‌جهت بعد از {k_st}+ کندل هم‌رنگ", sk, tgt_momo, split_ts, total_days):
                    os_rows.append(r)

        # بعد از شوک تند 5 دقیقه‌ای (> 0.35%)
        m_sp = df["prev_ret_5m"].abs() >= 0.35
        sp = df[m_sp]
        if len(sp) >= 40:
            tgt_c = np.where(sp["prev_ret_5m"].values > 0, 1, 0)
            if r := eval_onesided("تک‌سمتی: خلاف جهت بعد از اسپایک >0.35%", sp, tgt_c, split_ts, total_days):
                os_rows.append(r)

        if os_rows:
            lines.append("\n=== ۳. آزمون خرید تک‌سمتی روی $0.01 (نصف هزینه | خلاف روند در برابر هم‌جهت روند) ===")
            lines.append(pd.DataFrame(os_rows).to_string(index=False))

    out_str = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(out_str)
    print(out_str, flush=True)


# ==============================================================================
# بخش ۲: اسکنر مارکت‌های BTC 15m و BTC 1h روی پلی‌مارکت (تست تایم‌فریم بزرگ‌تر)
# ==============================================================================

def make_slug(tf: str, style: str, ts: int) -> str:
    if style == "ts":
        return f"btc-updown-{tf}-{ts}"
    # فرمت متنی ساعت نیویورک برای 1h (مثال: bitcoin-up-or-down-december-5-12pm-et)
    dt_ny = datetime.fromtimestamp(ts, tz=TZ_NY)
    mon = MONTH_NAMES[dt_ny.month - 1]
    h12 = dt_ny.hour % 12 or 12
    ampm = "am" if dt_ny.hour < 12 else "pm"
    return f"bitcoin-up-or-down-{mon}-{dt_ny.day}-{h12}{ampm}-et"


async def detect_slug_style(session: aiohttp.ClientSession, tf: str, step: int, end_ts: int):
    base = (end_ts // step) * step
    styles = ["ts", "ny_text"] if tf == "1h" else ["ts"]
    for st in styles:
        for k in range(1, 12):
            t = base - k * step
            slug = make_slug(tf, st, t)
            ev = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": slug}, retries=3)
            if isinstance(ev, list) and ev and ev[0].get("markets"):
                print(f"[BTC {tf}] فرمت اسلاگ شناسایی شد: {st} (نمونه: {slug})", flush=True)
                return st
    return None


async def fetch_tf_candle(session: aiohttp.ClientSession, tf: str, style: str, window_ts: int):
    nf_row = {
        "tf": tf, "ts": window_ts, "status": "NF", "winner_idx": -1,
        "v0_01c": 0.0, "v1_01c": 0.0, "v0_02c": 0.0, "v1_02c": 0.0, "trades_cnt": 0
    }
    slug = make_slug(tf, style, window_ts)
    ev = await fetch_json(session, GAMMA_EVENTS_URL, {"slug": slug})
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
        idx_norm = 0 if name in ("UP", "YES") else (1 if name in ("DOWN", "NO") else i)
        side_map[str(t_ids[i])] = idx_norm
        side_map[name] = idx_norm
        if float(f_prices[i]) > 0.5:
            winner_idx = idx_norm
    if winner_idx not in (0, 1):
        return nf_row

    v01, v02 = [0.0, 0.0], [0.0, 0.0]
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
                "tf": tf, "ts": window_ts, "status": "TRUNC", "winner_idx": winner_idx,
                "v0_01c": 0.0, "v1_01c": 0.0, "v0_02c": 0.0, "v1_02c": 0.0, "trades_cnt": trades_cnt
            }

    if trades_cnt == 0:
        return nf_row

    return {
        "tf": tf, "ts": window_ts, "status": "OK", "winner_idx": winner_idx,
        "v0_01c": round(v01[0], 2), "v1_01c": round(v01[1], 2),
        "v0_02c": round(v02[0], 2), "v1_02c": round(v02[1], 2),
        "trades_cnt": trades_cnt
    }


async def run_tf_chunk(tf: str, chunk_id: int, total_chunks: int, days: int, end_ts: int):
    step = 900 if tf == "15m" else 3600
    out_csv = f"tf_{tf}_{chunk_id}.csv"
    append_rows_csv(out_csv, [])

    connector = aiohttp.TCPConnector(limit=CONCURRENCY_PASS1 + 6, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        style = await detect_slug_style(session, tf, step, end_ts)
        if not style:
            print(f"[BTC {tf}] مارکتی پیدا نشد.", flush=True)
            return

        end_al = (end_ts // step) * step - step
        start_al = ((end_al - days * 86400) // step) * step
        all_ts = list(range(start_al, end_al + 1, step))
        c_sz = math.ceil(len(all_ts) / total_chunks)
        my_ts = all_ts[chunk_id * c_sz : (chunk_id + 1) * c_sz]
        if not my_ts:
            return

        print(f"[BTC {tf} | C{chunk_id}/{total_chunks-1}] تعداد کندل: {len(my_ts):,}", flush=True)
        random.Random(500 + chunk_id).shuffle(my_ts)

        async def do_pass(ts_list, conc, lbl):
            q = asyncio.Queue()
            for t in ts_list:
                q.put_nowait(t)
            buf, retries = [], []
            st = {"done": 0, "ok": 0, "w": 0}
            stop_ev = asyncio.Event()
            t0 = time.time()

            async def worker():
                while not stop_ev.is_set():
                    try:
                        tv = q.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    r = await fetch_tf_candle(session, tf, style, tv)
                    st["done"] += 1
                    if r == "RETRY":
                        retries.append(tv)
                    else:
                        buf.append(r)
                        if r["status"] == "OK":
                            st["ok"] += 1
                            wi = r["winner_idx"]
                            if (wi == 0 and r["v0_01c"] >= DEFAULT_MIN_QUEUE) or (wi == 1 and r["v1_01c"] >= DEFAULT_MIN_QUEUE):
                                st["w"] += 1
                        if len(buf) >= 150:
                            append_rows_csv(out_csv, buf[:])
                            buf.clear()
                    q.task_done()

            async def log():
                while not stop_ev.is_set():
                    await asyncio.sleep(20.0)
                    rate = st["done"] / max(1.0, time.time() - t0)
                    print(f"[{lbl}] {st['done']}/{len(ts_list)} | OK:{st['ok']} | W@1c:{st['w']} ({st['w']/max(1,st['ok'])*100:.2f}%) | {rate:.1f}/s", flush=True)

            ws = [asyncio.create_task(worker()) for _ in range(conc)]
            lt = asyncio.create_task(log())
            try:
                await asyncio.gather(*ws)
            finally:
                stop_ev.set()
                lt.cancel()
                if buf:
                    append_rows_csv(out_csv, buf)
            return retries

        r1 = await do_pass(my_ts, CONCURRENCY_PASS1, f"BTC-{tf}-C{chunk_id}-P1")
        if r1:
            await do_pass(r1, CONCURRENCY_PASS2, f"BTC-{tf}-C{chunk_id}-P2")


def build_tf_report(chunks_dir: str, part5m_txt: str, out_txt: str):
    lines = []
    if os.path.exists(part5m_txt):
        with open(part5m_txt, "r", encoding="utf-8") as f:
            lines.append(f.read().strip())

    files = sorted(glob.glob(os.path.join(chunks_dir, "tf_*.csv")))
    dfs = [pd.read_csv(f) for f in files if os.path.getsize(f) > 0]
    if dfs:
        raw = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["tf", "ts"], keep="last")
        raw = raw.sort_values(["tf", "ts"]).reset_index(drop=True)
        raw.to_csv("poly_btc_15m_1h_raw.csv", index=False)

        ok = raw[raw["status"] == "OK"].copy()
        lines.append("\n\n" + "=" * 116)
        lines.append("⏱️ بخش ب: آزمون تایم‌فریم‌های بزرگ‌تر بیت‌کوین (BTC 15m و BTC 1h روی $0.01 و $0.02 + تست عمق صف)")
        lines.append("=" * 116)

        t_rows = []
        q_rows = []
        for tf, g in ok.groupby("tf"):
            cpd = 96.0 if tf == "15m" else 24.0
            nf_c = int(((raw["tf"] == tf) & (raw["status"] == "NF")).sum())
            tr_c = int(((raw["tf"] == tf) & (raw["status"] == "TRUNC")).sum())

            for ep, label_p in [(0.01, "$0.01"), (0.02, "$0.02")]:
                v0 = g["v0_01c"].values if ep < 0.015 else g["v0_02c"].values
                v1 = g["v1_01c"].values if ep < 0.015 else g["v1_02c"].values
                w = g["winner_idx"].values
                f0, f1 = v0 >= DEFAULT_MIN_QUEUE, v1 >= DEFAULT_MIN_QUEUE
                filled = f0 | f1
                n_f = int(filled.sum())
                if n_f == 0:
                    continue
                cost = (f0.astype(float) + f1.astype(float)) * (SHARES * ep)
                pay = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
                pnl = (pay - cost)[filled]
                wins = int((pnl > 0).sum())
                net = float(pnl.sum())
                tot_c = float(cost[filled].sum())
                roi = net / tot_c * 100.0 if tot_c > 0 else 0.0
                std = float(np.std(pnl, ddof=1)) if n_f > 1 else 0.0
                t_st = (float(np.mean(pnl)) / (std / math.sqrt(n_f))) if std > 0 else 0.0
                scale_mo = (cpd * 30.0) / max(1, len(g))
                win_mask = (f0 & (w == 0)) | (f1 & (w == 1))
                med_v = float(np.median(np.where(w[win_mask] == 0, v0[win_mask], v1[win_mask]))) if win_mask.any() else 0.0

                t_rows.append({
                    "Market": f"BTC {tf}",
                    "Price": label_p,
                    "OK": len(g),
                    "NF/TR": f"{nf_c}/{tr_c}",
                    "Wins": wins,
                    "WR%": round(wins / n_f * 100.0, 2),
                    "ROI%": round(roi, 1),
                    "Mo_10sh": f"${net*scale_mo:+.0f}",
                    "Mo_30sh": f"${net*scale_mo*3:+.0f}",
                    "MedWinVol": int(med_v),
                    "t_stat": round(t_st, 2),
                })

            # تست حساسیت عمق صف روی $0.01
            qr = {"Market": f"BTC {tf} ($0.01)"}
            v0, v1, w = g["v0_01c"].values, g["v1_01c"].values, g["winner_idx"].values
            for mq in [15.0, 30.0, 50.0, 100.0]:
                f0, f1 = v0 >= mq, v1 >= mq
                fl = f0 | f1
                nf = int(fl.sum())
                if nf > 0:
                    c = (f0.astype(float) + f1.astype(float)) * (SHARES * 0.01)
                    p = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
                    pnl = (p - c)[fl]
                    ws = int((pnl > 0).sum())
                    qr[f"Q>={int(mq)} (WR|ROI)"] = f"{ws/nf*100:.2f}% | {pnl.sum()/c[fl].sum()*100:+.0f}%"
                else:
                    qr[f"Q>={int(mq)} (WR|ROI)"] = "-"
            q_rows.append(qr)

        if t_rows:
            lines.append("\n=== ۴. مقایسه BTC 15m و BTC 1h روی $0.01 و $0.02 ===")
            lines.append(pd.DataFrame(t_rows).to_string(index=False))
        if q_rows:
            lines.append("\n=== ۵. تست عمق صف روی BTC 15m و BTC 1h (آیا ۳۰ تا ۵۰ سهم به راحتی پر می‌شود؟) ===")
            lines.append(pd.DataFrame(q_rows).to_string(index=False))

    final_text = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(final_text)
    print("\n" + final_text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lab5m", "fetch_tf", "merge"], required=True)
    parser.add_argument("--csv", type=str, default="data/poly_6m_full_raw.csv")
    parser.add_argument("--tf", type=str, default="15m")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--total-chunks", type=int, default=4)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--end-ts", type=int, default=0)
    parser.add_argument("--chunks-dir", type=str, default="chunks")
    parser.add_argument("--part5m", type=str, default="chunks/part_5m_lab.txt")
    parser.add_argument("--out", type=str, default="btc_master_lab_report.txt")
    args = parser.parse_args()

    if args.mode == "lab5m":
        asyncio.run(run_5m_deep_lab(args.csv, args.out))
    elif args.mode == "fetch_tf":
        end_ts = args.end_ts if args.end_ts > 0 else ((int(time.time()) // 300) * 300 - 600)
        asyncio.run(run_tf_chunk(args.tf, args.chunk, args.total_chunks, args.days, end_ts))
    else:
        build_tf_report(args.chunks_dir, args.part5m, args.out)
