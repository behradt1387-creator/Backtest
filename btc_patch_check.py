import os
import sys
import math
import random
import asyncio
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "btc_patch_autopsy_report.txt"
TZ_IR = timezone(timedelta(hours=3, minutes=30))
BEST4_SLOTS = [(30, 150), (210, 330), (450, 570), (930, 1050)]


async def fetch_json(session, url, params, retries=4):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status == 200:
                    return await resp.json()
                if resp.status == 429:
                    await asyncio.sleep(0.8 * (attempt + 1) + random.uniform(0.1, 0.4))
                    continue
        except Exception:
            await asyncio.sleep(0.4 * (attempt + 1))
    return None


async def fetch_binance_5m(start_ts: int, end_ts: int) -> pd.DataFrame:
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
            if isinstance(test, list) and test:
                chosen_url, chosen_sym = url, sym
                print(f"[Binance] متصل شد: {url}", flush=True)
                break
        if not chosen_url:
            return pd.DataFrame()

        sem = asyncio.Semaphore(6)
        rows = []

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
                        rows.append((int(k[0]) // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4])))

        await asyncio.gather(*(grab(s) for s in starts))

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
        .drop_duplicates("ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )


async def main():
    raw = pd.read_csv(CSV_PATH).drop_duplicates(subset=["ts"], keep="last")
    ok = raw[raw["status"] == "OK"].copy().sort_values("ts").reset_index(drop=True)

    f0_1 = ok["f0_01c"].values == 1
    f1_1 = ok["f1_01c"].values == 1
    w = ok["winner_idx"].values
    ok["filled_1c"] = (f0_1 | f1_1).astype(int)
    ok["win_1c"] = ((f0_1 & (w == 0)) | (f1_1 & (w == 1))).astype(int)

    has_2c = ("f0_02c" in ok.columns) and ("f1_02c" in ok.columns)
    if has_2c:
        f0_2 = ok["f0_02c"].values == 1
        f1_2 = ok["f1_02c"].values == 1
        ok["filled_2c"] = (f0_2 | f1_2).astype(int)
        ok["win_2c"] = ((f0_2 & (w == 0)) | (f1_2 & (w == 1))).astype(int)
    else:
        ok["filled_2c"] = 0
        ok["win_2c"] = 0

    if "trades_cnt" not in ok.columns:
        ok["trades_cnt"] = np.nan

    df = ok[ok["filled_1c"] == 1].copy().reset_index(drop=True)
    min_ts, max_ts = int(df["ts"].min()), int(df["ts"].max())
    bdf = await fetch_binance_5m(min_ts - 600, max_ts + 600)

    if bdf.empty:
        print("[!] دیتای بایننس دریافت نشد.")
        return

    df = df.merge(bdf, on="ts", how="inner").reset_index(drop=True)
    # نوسان کل کندل و میزان «حرکت خلاف جهتِ برنده قبل از برگشت» (عامل اصلی پر شدن $0.01)
    df["rng_pct"] = (df["high"] - df["low"]) / df["open"] * 100.0
    df["adv_exc_pct"] = np.where(
        df["winner_idx"].values == 0,
        (df["open"].values - df["low"].values) / df["open"].values * 100.0,
        (df["high"].values - df["open"].values) / df["open"].values * 100.0,
    )
    df["adv_exc_pct"] = np.clip(df["adv_exc_pct"].values, 0.0, None)

    # زمان‌بندی ایران برای تشخیص ۴ بازه برتر، هفته‌ها و ماه‌ها
    dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in df["ts"].values]
    dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
    df["month"] = [d.strftime("%Y-%m") for d in dt_utc]
    df["week"] = [(d - timedelta(days=d.weekday())).strftime("%Y-%m-%d") for d in dt_utc]
    ir_mod = np.array([d.hour * 60 + d.minute for d in dt_ir])
    in_b4 = np.zeros(len(df), dtype=bool)
    for ms, me in BEST4_SLOTS:
        in_b4 |= (ir_mod >= ms) & (ir_mod < me)
    df["in_best4"] = in_b4

    split_ts = int(np.median(df["ts"].values))
    h1 = df[df["ts"] < split_ts].copy()
    h2 = df[df["ts"] >= split_ts].copy()

    lines = []
    lines.append("=" * 116)
    lines.append(f"🔬 کالبدشکافی ۶ ماهه BTC 5m ({len(df):,} کندل): آیا بازار آرام شده یا پلی‌مارکت روش $0.01 را پچ کرده است؟")
    lines.append("=" * 116)

    # ==================== تست ۱: آزمون برگشت یکسان (Adverse Excursion) ====================
    exc_bins = [0.0, 0.05, 0.12, 0.20, 0.35, 100.0]
    exc_labels = ["0.00-0.05%", "0.05-0.12%", "0.12-0.20%", "0.20-0.35%", ">= 0.35%"]
    h1["exc_bin"] = pd.cut(h1["adv_exc_pct"], bins=exc_bins, labels=exc_labels, right=False)
    h2["exc_bin"] = pd.cut(h2["adv_exc_pct"], bins=exc_bins, labels=exc_labels, right=False)

    t1_rows = []
    expected_wr2_if_no_patch = 0.0
    for lbl in exc_labels:
        g1 = h1[h1["exc_bin"] == lbl]
        g2 = h2[h2["exc_bin"] == lbl]
        sh1 = len(g1) / len(h1) * 100.0
        sh2 = len(g2) / len(h2) * 100.0
        wr1 = g1["win_1c"].mean() * 100.0 if len(g1) > 0 else 0.0
        wr2 = g2["win_1c"].mean() * 100.0 if len(g2) > 0 else 0.0
        expected_wr2_if_no_patch += (len(g2) / len(h2)) * wr1
        t1_rows.append({
            "Reversal_Depth(BTC)": lbl,
            "1st3M_Cnt": len(g1),
            "2nd3M_Cnt": len(g2),
            "1st3M_Freq%": round(sh1, 1),
            "2nd3M_Freq%": round(sh2, 1),
            "1st3M_WR@1c%": round(wr1, 2),
            "2nd3M_WR@1c%": round(wr2, 2),
            "Diff(2nd-1st)": f"{wr2 - wr1:+.2f}%",
        })

    lines.append("\n=== ۱. تست طلایی «شدت برگشت یکسان در بایننس» (چقدر BTC خلاف برنده رفت و برگشت؟) ===")
    lines.append("   [اگر 2nd3M_Freq% در ردیف‌های پایین کمتر شده -> بازار آرام شده | اگر WR@1c% در عمق یکسان ریخته -> پچ/سفت‌گیری MM]")
    lines.append(pd.DataFrame(t1_rows).to_string(index=False))

    # تجزیه ریاضی افت وین‌ریت (Oaxaca-Blinder Decomposition)
    act_wr1 = h1["win_1c"].mean() * 100.0
    act_wr2 = h2["win_1c"].mean() * 100.0
    tot_drop = act_wr1 - act_wr2
    vol_drop = act_wr1 - expected_wr2_if_no_patch
    mm_drop = expected_wr2_if_no_patch - act_wr2

    lines.append("\n=== ۲. تجزیه ریاضی افت وین‌ریت (دقیقاً چند درصد تقصیر آرامش BTC و چند درصد تقصیر پلی‌مارکت است؟) ===")
    lines.append(f"• وین‌ریت واقعی ۳ ماه اول: {act_wr1:.2f}%")
    lines.append(f"• وین‌ریت مورد انتظار ۳ ماه دوم (اگر فقط نوسان BTC کم شده بود و پلی‌مارکت تغییر نکرده بود): {expected_wr2_if_no_patch:.2f}%")
    lines.append(f"• وین‌ریت واقعی ۳ ماه دوم: {act_wr2:.2f}%")
    if tot_drop > 0.01:
        pct_vol = vol_drop / tot_drop * 100.0
        pct_mm = mm_drop / tot_drop * 100.0
        lines.append(f"👉 کل افت ({tot_drop:.2f}%): سهم آرام شدن بیت‌کوین = {vol_drop:+.2f}% ({pct_vol:.0f}%) | سهم سفت‌گیری/پچ پلی‌مارکت = {mm_drop:+.2f}% ({pct_mm:.0f}%)")

    # ==================== تست ۳: آزمون نوسان کل یکسان (Total Range) ====================
    rng_bins = [0.0, 0.12, 0.22, 0.35, 0.55, 100.0]
    rng_labels = ["<0.12%", "0.12-0.22%", "0.22-0.35%", "0.35-0.55%", ">=0.55%"]
    h1["rng_bin"] = pd.cut(h1["rng_pct"], bins=rng_bins, labels=rng_labels, right=False)
    h2["rng_bin"] = pd.cut(h2["rng_pct"], bins=rng_bins, labels=rng_labels, right=False)

    t3_rows = []
    for lbl in rng_labels:
        g1 = h1[h1["rng_bin"] == lbl]
        g2 = h2[h2["rng_bin"] == lbl]
        wr1 = g1["win_1c"].mean() * 100.0 if len(g1) > 0 else 0.0
        wr2 = g2["win_1c"].mean() * 100.0 if len(g2) > 0 else 0.0
        t3_rows.append({
            "BTC_5m_Range": lbl,
            "1st3M_Freq%": round(len(g1) / len(h1) * 100.0, 1),
            "2nd3M_Freq%": round(len(g2) / len(h2) * 100.0, 1),
            "1st3M_WR@1c%": round(wr1, 2),
            "2nd3M_WR@1c%": round(wr2, 2),
            "Diff(2nd-1st)": f"{wr2 - wr1:+.2f}%",
        })
    lines.append("\n=== ۳. تست نوسان کل کندل ۵ دقیقه‌ای (مقایسه کندل‌های هم‌نوسان در تابستان و پاییز) ===")
    lines.append(pd.DataFrame(t3_rows).to_string(index=False))

    # ==================== تست ۴: تفکیک ماه‌به‌ماه + نسبت 1c به 2c ====================
    m_rows = []
    for mo, g in df.groupby("month"):
        gb = g[g["in_best4"]]
        wr1 = g["win_1c"].mean() * 100.0
        wr2 = (g["win_2c"].sum() / max(1, g["filled_2c"].sum()) * 100.0) if has_2c else 0.0
        ratio = (wr1 / wr2) if wr2 > 0 else 0.0
        b4_wr = gb["win_1c"].mean() * 100.0 if len(gb) > 0 else 0.0
        m_rows.append({
            "Month": mo,
            "Candles": len(g),
            "MedRng%": round(float(g["rng_pct"].median()), 3),
            "BigRev%": round(float((g["adv_exc_pct"] >= 0.20).mean() * 100.0), 1),
            "MedTrades": int(g["trades_cnt"].median()) if g["trades_cnt"].notna().any() else 0,
            "WR@1c%": round(wr1, 2),
            "WR@2c%": round(wr2, 2),
            "1c/2c": round(ratio, 2),
            "Best4_WR%": round(b4_wr, 2),
        })
    lines.append("\n=== ۴. روند ماه‌به‌ماه (بررسی کف‌سازی قیمت از $0.01 به $0.02 و سلامت ۴ بازه برتر) ===")
    lines.append(pd.DataFrame(m_rows).to_string(index=False))

    # ==================== تست ۵: روند هفته‌به‌هفته (کشف تاریخ احتمالی پچ شدن) ====================
    w_rows = []
    for wk, g in df.groupby("week"):
        if len(g) < 200:
            continue
        gb = g[g["in_best4"]]
        wr1 = g["win_1c"].mean() * 100.0
        wr2 = (g["win_2c"].sum() / max(1, g["filled_2c"].sum()) * 100.0) if has_2c else 0.0
        w_rows.append({
            "Week_Start": wk,
            "N": len(g),
            "MedRng%": round(float(g["rng_pct"].median()), 3),
            "BigRev%": round(float((g["adv_exc_pct"] >= 0.20).mean() * 100.0), 1),
            "MedTrd": int(g["trades_cnt"].median()) if g["trades_cnt"].notna().any() else 0,
            "WR@1c%": round(wr1, 2),
            "WR@2c%": round(wr2, 2),
            "1c/2c": round(wr1 / wr2, 2) if wr2 > 0 else 0.0,
            "B4_WR%": round(gb["win_1c"].mean() * 100.0, 2) if len(gb) > 0 else 0.0,
        })
    lines.append("\n=== ۵. روند هفته‌به‌هفته (تشخیص سقوط ناگهانی/پچ در برابر موج نوسان بازار) ===")
    lines.append(pd.DataFrame(w_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
