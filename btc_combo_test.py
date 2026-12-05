import os
import sys
import math
import random
import asyncio
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

# ===================== تنظیمات تست ترکیبی BTC 5m =====================
BASE_SHARES = 10.0
ENTRY_PRICE = 0.01
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "btc_combo_lab_report.txt"
TZ_IR = timezone(timedelta(hours=3, minutes=30))

# ۴ بازه ثابت دستی (ساعت ایران به دقیقه)
BEST4_SLOTS = [(30, 150), (210, 330), (450, 570), (930, 1050)]
# ۴ ساعت ضعیف‌تر برای حذف در اجرای ۲۰ ساعته (ساعت شروع ایران: 02:30، 12:30، 19:30، 22:30)
WEAK_IR_HOURS = {2, 12, 19, 22}
# =====================================================================


def to_bool_mask(m, length: int) -> np.ndarray:
    """تبدیل ایمن هر آرایه یا سری به ماسک بولی بدون خطای NaN یا ndarray"""
    arr = np.asarray(m)
    if arr.dtype == bool:
        return arr
    return pd.Series(arr).fillna(False).astype(bool).values


async def fetch_json(session: aiohttp.ClientSession, url: str, params: dict, retries: int = 4):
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
                        rows.append((int(k[0]) // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])))

        await asyncio.gather(*(grab(s) for s in starts))

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vol"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def build_features(ok: pd.DataFrame, bdf: pd.DataFrame) -> pd.DataFrame:
    """ساخت تمام سیگنال‌ها با گرید دقیق ۵ دقیقه‌ای و بدون نگاه به آینده"""
    min_ts, max_ts = int(ok["ts"].min()), int(ok["ts"].max())
    full_idx = np.arange(min_ts, max_ts + 1, 300)

    # ویژگی‌های پلی‌مارکت روی گرید کامل زمانی
    p_grid = ok.set_index("ts")[["win", "trades_cnt", "both_02c"]].reindex(full_idx)
    p_feat = pd.DataFrame(index=full_idx)
    p_feat["prev_win"] = p_grid["win"].shift(1).fillna(0).astype(int)
    p_feat["prev_both02"] = p_grid["both_02c"].shift(1).fillna(0).astype(int)
    p_feat["prev_tc"] = p_grid["trades_cnt"].shift(1)

    # آستانه‌های متحرک (Rolling) کاملاً واقعی برای تب معاملات (بدون نگاه به آینده)
    p_feat["tc_roll24h_q80"] = p_feat["prev_tc"].rolling(288, min_periods=72).quantile(0.80)
    p_feat["tc_roll7d_q80"] = p_feat["prev_tc"].rolling(2016, min_periods=288).quantile(0.80)
    p_feat["tc_roll7d_q90"] = p_feat["prev_tc"].rolling(2016, min_periods=288).quantile(0.90)
    p_feat["tc_roll24h_med"] = p_feat["prev_tc"].rolling(288, min_periods=72).median()
    p_feat["tc_ratio_24h"] = p_feat["prev_tc"] / p_feat["tc_roll24h_med"].replace(0, np.nan)
    p_feat = p_feat.reset_index().rename(columns={"index": "ts"})

    df = ok[ok["filled"] == 1].copy().merge(p_feat, on="ts", how="left")

    # ویژگی‌های بایننس روی گرید کامل زمانی
    if not bdf.empty:
        b_idx = np.arange(int(bdf["ts"].min()), int(bdf["ts"].max()) + 1, 300)
        bg = bdf.set_index("ts").reindex(b_idx)
        o, h, l, c = bg["open"], bg["high"], bg["low"], bg["close"]
        rng_pct = (h - l) / o * 100.0
        prev_rng = rng_pct.shift(1)
        ma12_rng = prev_rng.rolling(12, min_periods=6).mean()

        bf = pd.DataFrame(index=b_idx)
        bf["rng_ratio_1h"] = prev_rng / ma12_rng.replace(0, np.nan)
        bf["ret_15m_abs"] = ((c.shift(1) - o.shift(3)) / o.shift(3) * 100.0).abs()
        bf["dist_1000"] = np.minimum(o % 1000.0, 1000.0 - (o % 1000.0))
        bf = bf.reset_index().rename(columns={"index": "ts"})
        df = df.merge(bf, on="ts", how="left")
    else:
        df["rng_ratio_1h"] = np.nan
        df["ret_15m_abs"] = np.nan
        df["dist_1000"] = np.nan

    # زمان ایران و UTC
    ir_dates, ir_mods, ir_slot_h, utc_dows, utc_mods = [], [], [], [], []
    for ts in df["ts"].values:
        dt_u = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        dt_ir = dt_u.astimezone(TZ_IR)
        ir_dates.append(dt_ir.strftime("%Y-%m-%d"))
        ir_mods.append(dt_ir.hour * 60 + dt_ir.minute)
        ir_slot_h.append((dt_ir - timedelta(minutes=30)).hour)
        utc_dows.append(dt_u.weekday())
        utc_mods.append(dt_u.hour * 60 + dt_u.minute)

    df["ir_date"] = ir_dates
    df["ir_mod"] = ir_mods
    df["ir_slot_h"] = ir_slot_h
    df["utc_dow"] = utc_dows
    df["utc_mod"] = utc_mods
    return df


def eval_strategy(name: str, df: pd.DataFrame, shares_vec: np.ndarray, split_ts: int, d1: float, d2: float, dtot: float):
    """ارزیابی کامل یک استراتژی (با حجم ثابت یا پویا) شامل کل ۶ ماه، نیمه اول، نیمه دوم، روزهای سبز و افت سرمایه"""
    active = shares_vec > 0
    n = int(active.sum())
    if n < 50:
        return None

    sh = shares_vec[active]
    f0 = df["f0_01c"].values[active] == 1
    f1 = df["f1_01c"].values[active] == 1
    w = df["winner_idx"].values[active]
    ts = df["ts"].values[active]
    dates = df["ir_date"].values[active]

    cost = (f0.astype(float) + f1.astype(float)) * (sh * ENTRY_PRICE)
    payout = np.where(f0 & (w == 0), sh, 0.0) + np.where(f1 & (w == 1), sh, 0.0)
    pnl = payout - cost
    won = pnl > 0

    # حالت واقع‌بینانه: ۱۰٪ جا ماندن (ربات) و ۲۰٪ جا ماندن (دستی)
    pnl_10m = pnl - np.where(won, 0.10 * sh * (1.0 - ENTRY_PRICE), 0.0)
    pnl_20m = pnl - np.where(won, 0.20 * sh * (1.0 - ENTRY_PRICE), 0.0)

    wins = int(won.sum())
    wr = wins / n * 100.0
    net = float(pnl.sum())
    tot_c = float(cost.sum())
    roi = (net / tot_c * 100.0) if tot_c > 0 else 0.0
    std = float(np.std(pnl, ddof=1)) if n > 1 else 0.0
    t_st = (float(np.mean(pnl)) / (std / math.sqrt(n))) if std > 0 else 0.0

    # تفکیک نیمه اول (تابستان) و نیمه دوم (پاییز اخیر)
    m1 = ts < split_ts
    m2 = ts >= split_ts
    wr1 = float(won[m1].mean() * 100.0) if m1.sum() >= 20 else np.nan
    wr2 = float(won[m2].mean() * 100.0) if m2.sum() >= 20 else np.nan
    mo_6m_id = (net / dtot) * 30.0
    mo_6m_20m = (float(pnl_20m.sum()) / dtot) * 30.0
    mo_2nd_id = (float(pnl[m2].sum()) / d2) * 30.0
    mo_2nd_10m = (float(pnl_10m[m2].sum()) / d2) * 30.0
    mo_2nd_20m = (float(pnl_20m[m2].sum()) / d2) * 30.0

    # آمار روزبه‌روز (روزهای سبز، زنجیره قرمز، حداکثر افت سرمایه)
    day_df = pd.DataFrame({"d": dates, "p": pnl, "p20": pnl_20m}).groupby("d").sum().sort_index()
    green_pct = float((day_df["p"] > 0).mean() * 100.0)
    cum = np.cumsum(day_df["p"].values)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0

    cum20 = np.cumsum(day_df["p20"].values)
    peak20 = np.maximum.accumulate(np.insert(cum20, 0, 0.0))[1:]
    mdd20 = float(np.max(peak20 - cum20)) if len(cum20) > 0 else 0.0

    max_red = cur_red = 0
    for pv in day_df["p"].values:
        if pv <= 0:
            cur_red += 1
            max_red = max(max_red, cur_red)
        else:
            cur_red = 0

    return {
        "Strategy": name,
        "Tr/Day": round(n / dtot, 1),
        "WR%": round(wr, 2),
        "1st3M%": round(wr1, 2) if not np.isnan(wr1) else -1.0,
        "2nd3M%": round(wr2, 2) if not np.isnan(wr2) else -1.0,
        "ROI%": round(roi, 1),
        "Mo6M_Id": f"${mo_6m_id:+.0f}",
        "Mo6M_20m": f"${mo_6m_20m:+.0f}",
        "Mo3M_Id": f"${mo_2nd_id:+.0f}",
        "Mo3M_10m": f"${mo_2nd_10m:+.0f}",
        "Mo3M_20m": f"${mo_2nd_20m:+.0f}",
        "GreenD%": f"{green_pct:.0f}%",
        "MaxRed": max_red,
        "MDD($)": round(mdd, 0),
        "MDD20($)": round(mdd20, 0),
        "t_stat": round(t_st, 2),
    }


async def main():
    raw = pd.read_csv(CSV_PATH).drop_duplicates(subset=["ts"], keep="last")
    ok = raw[raw["status"] == "OK"].copy().sort_values("ts").reset_index(drop=True)

    f0 = ok["f0_01c"].values == 1
    f1 = ok["f1_01c"].values == 1
    w = ok["winner_idx"].values
    ok["filled"] = (f0 | f1).astype(int)
    ok["cost"] = (f0.astype(float) + f1.astype(float)) * (BASE_SHARES * ENTRY_PRICE)
    ok["payout"] = np.where(f0 & (w == 0), BASE_SHARES, 0.0) + np.where(f1 & (w == 1), BASE_SHARES, 0.0)
    ok["pnl"] = ok["payout"] - ok["cost"]
    ok["win"] = (ok["pnl"] > 0).astype(int)
    if "trades_cnt" not in ok.columns:
        ok["trades_cnt"] = np.nan
    if "f0_02c" in ok.columns and "f1_02c" in ok.columns:
        ok["both_02c"] = ((ok["f0_02c"] == 1) & (ok["f1_02c"] == 1)).astype(int)
    else:
        ok["both_02c"] = 0

    min_ts, max_ts = int(ok["ts"].min()), int(ok["ts"].max())
    bdf = await fetch_binance_5m(min_ts - 7200, max_ts + 300)
    df = build_features(ok, bdf)

    split_ts = int(np.median(df["ts"].values))
    d1 = max(1.0, (split_ts - int(df["ts"].min())) / 86400.0)
    d2 = max(1.0, (int(df["ts"].max()) - split_ts) / 86400.0)
    dtot = max(1.0, (int(df["ts"].max()) - int(df["ts"].min())) / 86400.0)
    N = len(df)

    lines = []
    lines.append("=" * 124)
    lines.append(f"🎯 گزارش تست ترکیبی سیگنال‌های طلایی + قانون استراحت + حجم پویا ({N:,} کندل BTC 5m | ۶ ماه واقعی)")
    lines.append("=" * 124)

    # چک کردن روند حجم معاملات (trades_cnt) در نیمه اول و دوم برای تشخیص واقعی بودن سیگنال تب معاملات
    m_h1 = df["ts"].values < split_ts
    m_h2 = df["ts"].values >= split_ts
    med_tc1 = float(df.loc[m_h1, "prev_tc"].median())
    med_tc2 = float(df.loc[m_h2, "prev_tc"].median())
    q80_tc1 = float(df.loc[m_h1, "prev_tc"].quantile(0.80))
    q80_tc2 = float(df.loc[m_h2, "prev_tc"].quantile(0.80))
    lines.append(f"[بررسی سلامت سیگنال تب معاملات]: میانه تعداد معاملات کندل قبلی -> ۳ ماه اول: {med_tc1:.0f} (q80={q80_tc1:.0f}) | ۳ ماه دوم: {med_tc2:.0f} (q80={q80_tc2:.0f})")

    # ساخت ماسک‌های پایه و سیگنال‌ها (کاملاً بدون نگاه به آینده)
    no_cd = to_bool_mask((df["prev_win"] == 0) & (df["prev_both02"] == 0), N)
    s_tc_roll7d = to_bool_mask(df["prev_tc"] >= df["tc_roll7d_q80"], N)
    s_tc_roll24 = to_bool_mask(df["prev_tc"] >= df["tc_roll24h_q80"], N)
    s_tc_ratio2 = to_bool_mask(df["tc_ratio_24h"] >= 1.75, N)
    s_tc_top10 = to_bool_mask(df["prev_tc"] >= df["tc_roll7d_q90"], N)

    s_round1k = to_bool_mask(df["dist_1000"] <= 75.0, N)
    s_shock = to_bool_mask((df["rng_ratio_1h"] >= 2.0) | (df["ret_15m_abs"] >= 0.50), N)
    s_wallst = to_bool_mask((df["utc_dow"] <= 4) & (df["utc_mod"] >= 805) & (df["utc_mod"] <= 870), N)

    in_best4 = np.zeros(N, dtype=bool)
    for ms, me in BEST4_SLOTS:
        in_best4 |= (df["ir_mod"].values >= ms) & (df["ir_mod"].values < me)
    in_best4_ext = in_best4 | s_wallst
    in_good20h = ~df["ir_slot_h"].isin(WEAK_IR_HOURS).values

    # شمارش تعداد سیگنال‌های هم‌زمان (0 تا 4)
    sig_count = s_tc_roll7d.astype(int) + s_round1k.astype(int) + s_shock.astype(int) + s_wallst.astype(int)
    any_golden = sig_count >= 1
    two_plus = sig_count >= 2

    # =================== جدول ۱: تست سلامت تب معاملات (متحرک در برابر آستانه ثابت) ===================
    t1_defs = [
        ("پایه کل ۲۴ ساعت (10 سهم)", np.full(N, 10.0)),
        ("فقط قانون استراحت (حذف کندل بعد از برد/2c)", np.where(no_cd, 10.0, 0.0)),
        ("تب معاملات متحرک ۷ روزه (Rolling q80) + استراحت", np.where(s_tc_roll7d & no_cd, 10.0, 0.0)),
        ("تب معاملات متحرک ۲۴ ساعته (Rolling q80) + استراحت", np.where(s_tc_roll24 & no_cd, 10.0, 0.0)),
        ("تب معاملات انفجاری (1.75x میانه ۲۴ ساعته) + استراحت", np.where(s_tc_ratio2 & no_cd, 10.0, 0.0)),
        ("تب معاملات ۱۰٪ برتر ۷ روزه (Rolling q90) + استراحت", np.where(s_tc_top10 & no_cd, 10.0, 0.0)),
    ]
    t1_rows = [r for nm, sh in t1_defs if (r := eval_strategy(nm, df, sh, split_ts, d1, d2, dtot))]
    lines.append("\n=== ۱. آزمون واقعی بودن سیگنال «تب معاملات» (با آستانه متحرک بدون نگاه به آینده | ۱۰ سهم) ===")
    lines.append(pd.DataFrame(t1_rows).to_string(index=False))

    # =================== جدول ۲: ترکیب سیگنال‌های طلایی + قانون استراحت (۱۰ سهم ثابت) ===================
    t2_defs = [
        ("A) تک‌سیگنال: عدد رند $1,000 (±$75) + استراحت", np.where(s_round1k & no_cd, 10.0, 0.0)),
        ("B) تک‌سیگنال: شوک کندل یا حرکت 15m>0.5% + استراحت", np.where(s_shock & no_cd, 10.0, 0.0)),
        ("C) تک‌سیگنال: باز شدن وال‌استریت (16:55-18:00) + استراحت", np.where(s_wallst & no_cd, 10.0, 0.0)),
        ("D) ترکیب ۲گانه: تب معاملات(7d) OR عدد رند $1k + استراحت", np.where((s_tc_roll7d | s_round1k) & no_cd, 10.0, 0.0)),
        ("E) ترکیب ۳گانه: تب OR عدد رند OR شوک + استراحت", np.where((s_tc_roll7d | s_round1k | s_shock) & no_cd, 10.0, 0.0)),
        ("F) ترکیب کامل ۴گانه (حداقل ۱ سیگنال طلایی) + استراحت", np.where(any_golden & no_cd, 10.0, 0.0)),
        ("G) اسنایپر: هم‌زمانی ۲+ سیگنال طلایی با هم + استراحت", np.where(two_plus & no_cd, 10.0, 0.0)),
        ("H) ۴ بازه ثابت دستی (۹۶ کندل) + استراحت", np.where(in_best4 & no_cd, 10.0, 0.0)),
        ("I) ۴ بازه دستی + تمدید عصر تا 18:00 (دوتاجمعه) + استراحت", np.where(in_best4_ext & no_cd, 10.0, 0.0)),
        ("J) ۲۰ ساعت سودده (حذف ۴ ساعت ضعیف) + استراحت", np.where(in_good20h & no_cd, 10.0, 0.0)),
    ]
    t2_rows = [r for nm, sh in t2_defs if (r := eval_strategy(nm, df, sh, split_ts, d1, d2, dtot))]
    lines.append("\n=== ۲. مقایسه ترکیب سیگنال‌های طلایی در برابر ۴ بازه دستی و ۲۰ ساعت سودده (۱۰ سهم ثابت) ===")
    lines.append("   [راهنما: Mo6M=سود ماهانه میانگین ۶ ماه | Mo3M=سود ماهانه در ۳ ماه اخیر سخت‌تر | 10m=ربات / 20m=دستی]")
    lines.append(pd.DataFrame(t2_rows).to_string(index=False))

    # =================== جدول ۳: استراتژی‌های حجم پویا برای رسیدن واقعی به هدف $250-$300 در ماه ===================
    sh_hyb_1 = np.where(~no_cd, 0.0, np.where(any_golden, 20.0, 0.0))
    sh_hyb_2 = np.where(~no_cd, 0.0, np.where(any_golden, 30.0, 0.0))
    sh_hyb_3 = np.where(~no_cd, 0.0, np.where(two_plus, 40.0, np.where(any_golden, 20.0, 0.0)))
    sh_hyb_4 = np.where(~no_cd, 0.0, np.where(in_best4_ext, np.where(any_golden, 20.0, 10.0), 0.0))
    sh_hyb_5 = np.where(~no_cd, 0.0, np.where(in_good20h, np.where(any_golden, 20.0, 10.0), 0.0))
    sh_hyb_6 = np.where(~no_cd, 0.0, np.where(in_good20h, np.where(two_plus, 30.0, np.where(any_golden, 20.0, 10.0)), 0.0))
    sh_hyb_7 = np.where(~no_cd, 0.0, np.where(in_good20h, 20.0, 0.0))

    t3_defs = [
        ("1) فقط سیگنال‌های طلایی (۲۰ سهم | ~100 کندل/روز)", sh_hyb_1),
        ("2) فقط سیگنال‌های طلایی (۳۰ سهم | ~100 کندل/روز)", sh_hyb_2),
        ("3) طلایی پله‌ای (۱ سیگنال: ۲۰ سهم | ۲+ سیگنال: ۴۰ سهم)", sh_hyb_3),
        ("4) دستی هوشمند: ۴ بازه+وال‌استریت (۱۰ سهم پایه / ۲۰ طلایی)", sh_hyb_4),
        ("5) ربات هیبریدی: ۲۰ ساعت (۱۰ سهم پایه / ۲۰ سهم طلایی)", sh_hyb_5),
        ("6) ربات توربو: ۲۰ ساعت (۱۰ پایه / ۲۰ طلایی / ۳۰ اسنایپر)", sh_hyb_6),
        ("7) ربات ساده: ۲۰ ساعت ثابت با ۲۰ سهم + استراحت", sh_hyb_7),
    ]
    t3_rows = [r for nm, sh in t3_defs if (r := eval_strategy(nm, df, sh, split_ts, d1, d2, dtot))]
    lines.append("\n=== ۳. شبیه‌سازی حجم پویا و استراتژی‌های هدف $250-$300 در ماه (با افت سرمایه واقعی MDD) ===")
    lines.append(pd.DataFrame(t3_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
