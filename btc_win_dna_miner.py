import sys
import math
import random
import asyncio
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "btc_win_dna_report.txt"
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


async def fetch_binance_5m_full(start_ts: int, end_ts: int) -> pd.DataFrame:
    """دریافت دیتای کامل ۵ دقیقه‌ای بایننس شامل حجم، تعداد معامله و حجم خرید تیکر"""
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
                    retries=4,
                )
                if isinstance(data, list):
                    for k in data:
                        rows.append((
                            int(k[0]) // 1000,
                            float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                            float(k[5]), float(k[7]), int(k[8]), float(k[9]),
                        ))

        await asyncio.gather(*(grab(s) for s in starts))

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows, columns=[
            "ts", "open", "high", "low", "close",
            "vol", "qvol", "b_trades", "tbuy_vol"
        ])
        .drop_duplicates("ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )


def eval_mask(df: pd.DataFrame, mask: np.ndarray, total_days: float, h1_mask: np.ndarray, h2_mask: np.ndarray, name: str):
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n < 150:
        return None
    w = df["win_1c"].values[m]
    wr = float(w.mean() * 100.0)

    # سود خالص دوطرفه روی ۱۰ سهم (برد +$9.80، باخت -$0.10)
    pnl = np.where(w == 1, 9.80, -0.10)
    cost = np.where(w == 1, 0.20, 0.10)
    roi = float(pnl.sum() / cost.sum() * 100.0)
    std = float(np.std(pnl, ddof=1)) if n > 1 else 0.0
    t_st = float(np.mean(pnl) / (std / math.sqrt(n))) if std > 0 else 0.0

    m1 = m & h1_mask
    m2 = m & h2_mask
    n1, n2 = int(m1.sum()), int(m2.sum())
    wr1 = float(df["win_1c"].values[m1].mean() * 100.0) if n1 >= 50 else np.nan
    wr2 = float(df["win_1c"].values[m2].mean() * 100.0) if n2 >= 50 else np.nan

    # سود ماهانه در ۳ ماه سخت اخیر (با ۱۰ سهم و ۰٪ خطای صف)
    mo_3m = (float(np.where(df["win_1c"].values[m2] == 1, 9.80, -0.10).sum()) / max(1.0, total_days / 2.0)) * 30.0 if n2 > 0 else 0.0

    return {
        "Pattern": name,
        "Tr/Day": round(n / max(1.0, total_days), 1),
        "N": n,
        "WR%": round(wr, 2),
        "1st3M%": round(wr1, 2) if np.isfinite(wr1) else -1.0,
        "2nd3M%": round(wr2, 2) if np.isfinite(wr2) else -1.0,
        "ROI%": round(roi, 1),
        "Mo3M_10sh": f"${mo_3m:+.0f}",
        "t_stat": round(t_st, 2),
    }


def eval_one_sided(df: pd.DataFrame, mask: np.ndarray, side: str, h1_mask: np.ndarray, h2_mask: np.ndarray, total_days: float, name: str):
    """ارزیابی دقیق خرید تک‌طرفه روی $0.01 (فقط UP یا فقط DOWN) — بدون فرض اشتباه روی سفارش‌های پرنشده"""
    m = np.asarray(mask, dtype=bool)
    f_col = "f0_01c" if side == "UP" else "f1_01c"
    w_col = "win_up_1c" if side == "UP" else "win_dn_1c"
    filled = m & (df[f_col].values == 1)
    n_fill = int(filled.sum())
    if n_fill < 120:
        return None
    w = df[w_col].values[filled]
    wr_fill = float(w.mean() * 100.0)
    # در خرید تک‌طرفه روی ۱۰ سهم: اگر پر نشود PnL=0، اگر پر شود و ببرد +$9.90، اگر پر شود و ببازد -$0.10
    pnl = np.where(w == 1, 9.90, -0.10)
    roi = float(pnl.sum() / (n_fill * 0.10) * 100.0)
    std = float(np.std(pnl, ddof=1)) if n_fill > 1 else 0.0
    t_st = float(np.mean(pnl) / (std / math.sqrt(n_fill))) if std > 0 else 0.0

    f1 = filled & h1_mask
    f2 = filled & h2_mask
    wr1 = float(df[w_col].values[f1].mean() * 100.0) if f1.sum() >= 40 else np.nan
    wr2 = float(df[w_col].values[f2].mean() * 100.0) if f2.sum() >= 40 else np.nan
    mo_3m = (float(np.where(df[w_col].values[f2] == 1, 9.90, -0.10).sum()) / max(1.0, total_days / 2.0)) * 30.0 if f2.sum() > 0 else 0.0

    return {
        "OneSided_Rule": f"{side}-only | {name}",
        "Fill/Day": round(n_fill / max(1.0, total_days), 1),
        "Filled_N": n_fill,
        "CondWR%": round(wr_fill, 2),
        "1st3M%": round(wr1, 2) if np.isfinite(wr1) else -1.0,
        "2nd3M%": round(wr2, 2) if np.isfinite(wr2) else -1.0,
        "ROI%": round(roi, 1),
        "Mo3M_10sh": f"${mo_3m:+.0f}",
        "t_stat": round(t_st, 2),
    }


async def main():
    raw = pd.read_csv(CSV_PATH).drop_duplicates(subset=["ts"], keep="last")
    ok = raw[raw["status"] == "OK"].copy().sort_values("ts").reset_index(drop=True)

    f0 = ok["f0_01c"].values == 1
    f1 = ok["f1_01c"].values == 1
    w = ok["winner_idx"].values
    ok["filled_1c"] = (f0 | f1).astype(int)
    ok["win_up_1c"] = (f0 & (w == 0)).astype(int)
    ok["win_dn_1c"] = (f1 & (w == 1)).astype(int)
    ok["win_1c"] = (ok["win_up_1c"].values | ok["win_dn_1c"].values).astype(int)

    has_2c = ("f0_02c" in ok.columns) and ("f1_02c" in ok.columns)
    if has_2c:
        ok["both_2c"] = ((ok["f0_02c"].values == 1) & (ok["f1_02c"].values == 1)).astype(int)
    else:
        ok["both_2c"] = 0

    if "trades_cnt" not in ok.columns:
        ok["trades_cnt"] = np.nan

    # محاسبه ویژگی‌های پلی‌مارکتِ کاملاً قبل از باز شدن کندل (shift 1)
    ok["prev_win_1c"] = ok["win_1c"].shift(1).fillna(0).astype(int)
    ok["prev_both_2c"] = ok["both_2c"].shift(1).fillna(0).astype(int)
    ok["prev_win_2ago"] = ok["win_1c"].shift(2).fillna(0).astype(int)
    ok["wins_last_1h"] = ok["win_1c"].shift(1).rolling(12, min_periods=1).sum().fillna(0)
    ok["wins_last_4h"] = ok["win_1c"].shift(1).rolling(48, min_periods=1).sum().fillna(0)
    ok["poly_trd_prev"] = ok["trades_cnt"].shift(1)
    ok["poly_trd_med24"] = ok["trades_cnt"].shift(1).rolling(288, min_periods=48).median()
    ok["poly_trd_ratio"] = ok["poly_trd_prev"] / ok["poly_trd_med24"].replace(0, np.nan)

    # تعداد کندل از آخرین برد (خشکسالی قبلی)
    since_win = np.zeros(len(ok), dtype=np.int32)
    cnt = 0
    for i in range(len(ok)):
        since_win[i] = cnt
        if ok["win_1c"].values[i] == 1:
            cnt = 0
        else:
            cnt += 1
    ok["candles_since_win"] = since_win

    min_ts, max_ts = int(ok["ts"].min()), int(ok["ts"].max())
    bdf = await fetch_binance_5m_full(min_ts - 86400 * 2, max_ts + 600)
    if bdf.empty:
        print("[!] دیتای بایننس دریافت نشد.")
        return

    # ================= ساخت ۴۰+ ویژگی علت‌ومعلولی روی دیتای پیوسته بایننس (همگی با shift(1)) =================
    bdf["ret1"] = bdf["close"].pct_change() * 100.0
    bdf["rng"] = (bdf["high"] - bdf["low"]) / bdf["open"].replace(0, np.nan) * 100.0
    bdf["body"] = (bdf["close"] - bdf["open"]).abs() / bdf["open"].replace(0, np.nan) * 100.0
    bdf["body_ratio"] = bdf["body"] / bdf["rng"].replace(0, np.nan)
    bdf["u_wick"] = (bdf["high"] - np.maximum(bdf["open"], bdf["close"])) / (bdf["high"] - bdf["low"]).replace(0, np.nan)
    bdf["l_wick"] = (np.minimum(bdf["open"], bdf["close"]) - bdf["low"]) / (bdf["high"] - bdf["low"]).replace(0, np.nan)
    bdf["max_wick"] = np.maximum(bdf["u_wick"], bdf["l_wick"])
    bdf["tbuy_ratio"] = bdf["tbuy_vol"] / bdf["vol"].replace(0, np.nan)
    bdf["tbuy_imbal"] = (bdf["tbuy_ratio"] - 0.5).abs()

    # تمام ویژگی‌های زیر فقط از کندل‌های قبلی (t-1 و قبل‌تر) ساخته می‌شوند -> صفر نگاه به آینده!
    feat = pd.DataFrame({"ts": bdf["ts"]})
    pc = bdf["close"].shift(1)
    feat["prev_close"] = pc
    feat["prev_ret"] = bdf["ret1"].shift(1)
    feat["prev_abs_ret"] = bdf["ret1"].abs().shift(1)
    feat["prev_rng"] = bdf["rng"].shift(1)
    feat["prev_body_ratio"] = bdf["body_ratio"].shift(1)
    feat["prev_max_wick"] = bdf["max_wick"].shift(1)
    feat["prev_tbuy_ratio"] = bdf["tbuy_ratio"].shift(1)
    feat["prev_tbuy_imbal"] = bdf["tbuy_imbal"].shift(1)

    # بازدهی و نوسان چندکندلی قبل از ورود
    feat["ret_15m"] = (pc / bdf["close"].shift(4) - 1.0) * 100.0
    feat["abs_ret_15m"] = feat["ret_15m"].abs()
    feat["ret_1h"] = (pc / bdf["close"].shift(13) - 1.0) * 100.0
    feat["abs_ret_1h"] = feat["ret_1h"].abs()
    feat["ret_4h"] = (pc / bdf["close"].shift(49) - 1.0) * 100.0

    # نسبت نوسان و حجم نسبت به ۲۴ ساعت اخیر (آستانه متحرک)
    rng_med24 = bdf["rng"].shift(1).rolling(288, min_periods=48).median()
    vol_med24 = bdf["vol"].shift(1).rolling(288, min_periods=48).median()
    trd_med24 = bdf["b_trades"].shift(1).rolling(288, min_periods=48).median()
    feat["rng_ratio_24h"] = feat["prev_rng"] / rng_med24.replace(0, np.nan)
    feat["atr6_ratio_24h"] = bdf["rng"].shift(1).rolling(6, min_periods=3).mean() / rng_med24.replace(0, np.nan)
    feat["vol_ratio_24h"] = bdf["vol"].shift(1) / vol_med24.replace(0, np.nan)
    feat["btrd_ratio_24h"] = bdf["b_trades"].shift(1) / trd_med24.replace(0, np.nan)

    # رشته‌ی کندل‌های هم‌جهت قبلی (مثلاً ۴ کندل سبز/قرمز پشت‌سرهم)
    up_c = (bdf["close"] > bdf["open"]).astype(int).values
    dn_c = (bdf["close"] < bdf["open"]).astype(int).values
    streak = np.zeros(len(bdf), dtype=np.int32)
    cur = 0
    for i in range(1, len(bdf)):
        if up_c[i - 1]:
            cur = cur + 1 if cur > 0 else 1
        elif dn_c[i - 1]:
            cur = cur - 1 if cur < 0 else -1
        else:
            cur = 0
        streak[i] = cur
    feat["streak_signed"] = streak
    feat["streak_abs"] = np.abs(streak)

    # RSI(14) روی کندل‌های قبلی
    delta = bdf["close"].diff().shift(1)
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    feat["rsi14"] = 100.0 - (100.0 / (1.0 + rs))

    # فاصله از اعداد رند (در لحظه باز شدن کندل)
    feat["dist_1000"] = np.minimum(pc % 1000.0, 1000.0 - (pc % 1000.0))
    feat["dist_500"] = np.minimum(pc % 500.0, 500.0 - (pc % 500.0))
    feat["dist_100"] = np.minimum(pc % 100.0, 100.0 - (pc % 100.0))

    # فاصله تا سقف و کف ۱ ساعته، ۴ ساعته و ۲۴ ساعته (نقاط نقدینگی و استاپ‌هانت)
    hi_1h = bdf["high"].shift(1).rolling(12, min_periods=6).max()
    lo_1h = bdf["low"].shift(1).rolling(12, min_periods=6).min()
    hi_4h = bdf["high"].shift(1).rolling(48, min_periods=12).max()
    lo_4h = bdf["low"].shift(1).rolling(48, min_periods=12).min()
    hi_24h = bdf["high"].shift(1).rolling(288, min_periods=48).max()
    lo_24h = bdf["low"].shift(1).rolling(288, min_periods=48).min()
    feat["dist_ext_1h_pct"] = np.minimum((hi_1h - pc).abs(), (pc - lo_1h).abs()) / pc * 100.0
    feat["dist_ext_4h_pct"] = np.minimum((hi_4h - pc).abs(), (pc - lo_4h).abs()) / pc * 100.0
    feat["dist_ext_24h_pct"] = np.minimum((hi_24h - pc).abs(), (pc - lo_24h).abs()) / pc * 100.0

    # فاصله تا EMA20 و جایگاه داخل کانال بولینگر
    ema20 = bdf["close"].shift(1).ewm(span=20, adjust=False).mean()
    std20 = bdf["close"].shift(1).rolling(20, min_periods=10).std()
    feat["z_ema20"] = (pc - ema20) / std20.replace(0, np.nan)
    feat["abs_z_ema20"] = feat["z_ema20"].abs()

    # ادغام با دیتای پلی‌مارکت (فقط کندل‌های پرشده برای ارزیابی دقیق دوطرفه)
    df = ok[ok["filled_1c"] == 1].merge(feat, on="ts", how="inner").reset_index(drop=True)

    # ویژگی‌های زمانی دقیق (UTC و ایران)
    dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in df["ts"].values]
    dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
    df["utc_hour"] = [d.hour for d in dt_utc]
    df["utc_min"] = [d.minute for d in dt_utc]
    df["ir_hour"] = [d.hour for d in dt_ir]
    df["ir_min"] = [d.minute for d in dt_ir]
    df["dow"] = [d.weekday() for d in dt_utc]  # 0=Mon .. 6=Sun
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["min_of_15m"] = df["utc_min"] % 15
    df["is_4h_open"] = ((df["utc_hour"] % 4 == 0) & (df["utc_min"] == 0)).astype(int)
    df["is_4h_close"] = (((df["utc_hour"] + 1) % 4 == 0) & (df["utc_min"] == 55)).astype(int)
    df["is_1h_edge"] = df["utc_min"].isin([0, 55]).astype(int)

    ir_mod = np.array([d.hour * 60 + d.minute for d in dt_ir])
    in_b4 = np.zeros(len(df), dtype=bool)
    for ms, me in BEST4_SLOTS:
        in_b4 |= (ir_mod >= ms) & (ir_mod < me)
    df["in_best4"] = in_b4.astype(int)
    df["in_wallst"] = ((df["dow"] < 5) & (ir_mod >= 16 * 60 + 55) & (ir_mod < 18 * 60)).astype(int)
    df["cooldown_ok"] = ((df["prev_win_1c"] == 0) & (df["prev_both_2c"] == 0)).astype(int)

    split_ts = int(np.median(df["ts"].values))
    h1_mask = (df["ts"].values < split_ts)
    h2_mask = (df["ts"].values >= split_ts)
    total_days = max(1.0, (df["ts"].max() - df["ts"].min()) / 86400.0)

    lines = []
    lines.append("=" * 118)
    lines.append(f"🧬 کاوشگر DNA تمام بردهای $0.01 در ۶ ماه اخیر ({len(df):,} کندل | {int(df['win_1c'].sum())} برد واقعی)")
    lines.append(f"   پایه کل: {df['win_1c'].mean()*100:.2f}% | ۳ ماه اول: {df.loc[h1_mask,'win_1c'].mean()*100:.2f}% | ۳ ماه سخت اخیر: {df.loc[h2_mask,'win_1c'].mean()*100:.2f}%")
    lines.append(f"   تفکیک جهت کل بردها -> برد سمت UP: {int(df['win_up_1c'].sum())} ({df['win_up_1c'].sum()/max(1,df['win_1c'].sum())*100:.1f}%) | برد سمت DOWN: {int(df['win_dn_1c'].sum())} ({df['win_dn_1c'].sum()/max(1,df['win_1c'].sum())*100:.1f}%)")
    lines.append("=" * 118)

    # =================== بخش ۱: آناتومی دقیقه‌های داخل ساعت (:00 تا :55) ===================
    min_rows = []
    for m_val, g in df.groupby("utc_min"):
        g1 = g[g["ts"] < split_ts]
        g2 = g[g["ts"] >= split_ts]
        min_rows.append({
            "Minute_of_Hour": f":{m_val:02d}",
            "N": len(g),
            "Wins": int(g["win_1c"].sum()),
            "WR_All%": round(g["win_1c"].mean() * 100.0, 2),
            "1st3M%": round(g1["win_1c"].mean() * 100.0, 2) if len(g1) else 0.0,
            "2nd3M%": round(g2["win_1c"].mean() * 100.0, 2) if len(g2) else 0.0,
            "UP_Wins": int(g["win_up_1c"].sum()),
            "DN_Wins": int(g["win_dn_1c"].sum()),
        })
    lines.append("\n=== ۱. الگوی مخفی دقیقه داخل ساعت (آیا :00 باز شدن ساعت یا :55 بسته شدن ساعت خاص است؟) ===")
    lines.append(pd.DataFrame(min_rows).sort_values("2nd3M%", ascending=False).to_string(index=False))

    # =================== بخش ۲: اسکنر جامع ۴۰+ ویژگی علت‌ومعلولی (قبل از باز شدن کندل) ===================
    conds = [
        # پایه و زمان
        ("پایه کل ۲۴ ساعت + قانون استراحت", df["cooldown_ok"] == 1),
        ("۴ بازه برتر فعلی + استراحت", (df["in_best4"] == 1) & (df["cooldown_ok"] == 1)),
        ("دقیقه باز/بسته شدن ساعت (:00 یا :55)", df["is_1h_edge"] == 1),
        ("فقط دقیقه :00 (شروع کندل ۱ ساعته)", df["utc_min"] == 0),
        ("فقط دقیقه :55 (پایان کندل ۱ ساعته)", df["utc_min"] == 55),
        ("فقط دقیقه :30 (نیم‌ساعت)", df["utc_min"] == 30),
        ("شروع کندل ۱۵ دقیقه‌ای (:00,:15,:30,:45)", df["min_of_15m"] == 0),
        ("پایان کندل ۱۵ دقیقه‌ای (:10,:25,:40,:55)", df["min_of_15m"] == 10),
        ("شروع کندل ۴ ساعته UTC", df["is_4h_open"] == 1),
        ("پایان کندل ۴ ساعته UTC", df["is_4h_close"] == 1),
        ("روزهای کاری (دوشنبه تا جمعه)", df["is_weekend"] == 0),
        ("آخر هفته (شنبه و یکشنبه)", df["is_weekend"] == 1),
        ("پنجره وال‌استریت (16:55-18:00 دوتاجمعه)", df["in_wallst"] == 1),
        # اعداد رند و سطوح کلیدی
        ("نزدیک عدد رند $1,000 (±$50)", df["dist_1000"] <= 50),
        ("نزدیک عدد رند $1,000 (±$75)", df["dist_1000"] <= 75),
        ("نزدیک عدد رند $1,000 (±$100)", df["dist_1000"] <= 100),
        ("نزدیک عدد رند $500 (±$40)", df["dist_500"] <= 40),
        ("نزدیک عدد رند $100 (±$10)", df["dist_100"] <= 10),
        ("لب سقف/کف ۱ ساعته (فاصله <= 0.04%)", df["dist_ext_1h_pct"] <= 0.04),
        ("لب سقف/کف ۴ ساعته (فاصله <= 0.06%)", df["dist_ext_4h_pct"] <= 0.06),
        ("لب سقف/کف ۲۴ ساعته (فاصله <= 0.10%)", df["dist_ext_24h_pct"] <= 0.10),
        ("وسط رنج (دور از سقف/کف ۱ ساعته > 0.25%)", df["dist_ext_1h_pct"] >= 0.25),
        # ساختار کندل قبلی و فیتیله
        ("کندل قبلی دوجی/بی‌تصمیم (body/rng < 0.20)", df["prev_body_ratio"] < 0.20),
        ("کندل قبلی بدنه پرقدرت (body/rng > 0.75)", df["prev_body_ratio"] > 0.75),
        ("کندل قبلی پین‌بار/فیتیله بلند (wick > 0.60)", df["prev_max_wick"] > 0.60),
        ("کندل قبلی جهش تند (|ret| > 0.20%)", df["prev_abs_ret"] > 0.20),
        ("کندل قبلی خیلی آرام (range < 0.06%)", df["prev_rng"] < 0.06),
        # نوسان و حجم متحرک (بدون نگاه به آینده)
        ("فشردگی نوسان (ATR 30m < 0.65x میانه 24h)", df["atr6_ratio_24h"] < 0.65),
        ("انفجار نوسان (ATR 30m > 1.6x میانه 24h)", df["atr6_ratio_24h"] > 1.60),
        ("انفجار نوسان لحظه‌ای (rng قبلی > 2.0x میانه)", df["rng_ratio_24h"] > 2.0),
        ("انفجار حجم بایننس (vol قبلی > 2.0x میانه)", df["vol_ratio_24h"] > 2.0),
        ("خشکی حجم بایننس (vol قبلی < 0.5x میانه)", df["vol_ratio_24h"] < 0.5),
        ("انفجار تعداد معامله بایننس (> 1.8x میانه)", df["btrd_ratio_24h"] > 1.8),
        ("انفجار معامله پلی‌مارکت (> 1.6x میانه 24h)", df["poly_trd_ratio"] > 1.6),
        # عدم تعادل جریان سفارش و اشباع
        ("عدم تعادل شدید تیکر بایننس (|buy-50%| > 15%)", df["prev_tbuy_imbal"] > 0.15),
        ("رشته ۳+ کندل هم‌جهت قبلی (streak >= 3)", df["streak_abs"] >= 3),
        ("رشته ۴+ کندل هم‌جهت قبلی (streak >= 4)", df["streak_abs"] >= 4),
        ("اشباع شدید RSI14 (<25 یا >75)", (df["rsi14"] < 25) | (df["rsi14"] > 75)),
        ("دور از EMA20 (|Z-score| > 1.8)", df["abs_z_ema20"] > 1.8),
        ("چسبیده به EMA20 (|Z-score| < 0.3)", df["abs_z_ema20"] < 0.3),
        ("شوک ۱۵ دقیقه‌ای (> 0.45%)", df["abs_ret_15m"] > 0.45),
        ("شوک ۱ ساعته (> 0.90%)", df["abs_ret_1h"] > 0.90),
        # وضعیت قبلی پلی‌مارکت
        ("بعد از برد یا ۲سنت (کندل استراحت — جهت مقایسه)", df["cooldown_ok"] == 0),
        ("در ۱ ساعت اخیر حداقل ۱ برد رخ داده (خوشه‌ای)", (df["wins_last_1h"] >= 1) & (df["cooldown_ok"] == 1)),
        ("در ۴ ساعت اخیر هیچ بردی نبوده (خشکسالی >= 48c)", df["candles_since_win"] >= 48),
        ("در ۸ ساعت اخیر هیچ بردی نبوده (خشکسالی >= 96c)", df["candles_since_win"] >= 96),
    ]

    scan_rows = []
    for nm, m_s in conds:
        r = eval_mask(df, m_s.fillna(False).values, total_days, h1_mask, h2_mask, nm)
        if r:
            scan_rows.append(r)

    scan_df = pd.DataFrame(scan_rows).sort_values("2nd3M%", ascending=False)
    lines.append("\n=== ۲. اسکنر ۴۵ ویژگی علت‌ومعلولی (مرتب‌شده بر اساس قدرت در ۳ ماه سخت اخیر | بدون نگاه به آینده) ===")
    lines.append(scan_df.to_string(index=False))

    # =================== بخش ۳: آزمون شکار یک‌طرفه (فقط UP یا فقط DOWN روی $0.01) ===================
    one_defs = [
        ("UP", "همه کندل‌ها (پایه UP-only)", np.ones(len(df), dtype=bool)),
        ("DOWN", "همه کندل‌ها (پایه DOWN-only)", np.ones(len(df), dtype=bool)),
        ("UP", "بعد از کندل قرمز تند (prev_ret < -0.15%)", (df["prev_ret"] < -0.15).values),
        ("DOWN", "بعد از کندل سبز تند (prev_ret > +0.15%)", (df["prev_ret"] > 0.15).values),
        ("UP", "بعد از ۳+ کندل قرمز (streak <= -3)", (df["streak_signed"] <= -3).values),
        ("DOWN", "بعد از ۳+ کندل سبز (streak >= +3)", (df["streak_signed"] >= 3).values),
        ("UP", "اشباع فروش RSI < 30", (df["rsi14"] < 30).values),
        ("DOWN", "اشباع خرید RSI > 70", (df["rsi14"] > 70).values),
        ("UP", "ریزش ۱۵ دقیقه‌ای < -0.35%", (df["ret_15m"] < -0.35).values),
        ("DOWN", "رشد ۱۵ دقیقه‌ای > +0.35%", (df["ret_15m"] > 0.35).values),
        ("UP", "رشد ۱۵ دقیقه‌ای > +0.35% (هم‌روند)", (df["ret_15m"] > 0.35).values),
        ("DOWN", "ریزش ۱۵ دقیقه‌ای < -0.35% (هم‌روند)", (df["ret_15m"] < -0.35).values),
        ("UP", "فشار خرید تیکر قبلی > 62%", (df["prev_tbuy_ratio"] > 0.62).values),
        ("DOWN", "فشار فروش تیکر قبلی < 38%", (df["prev_tbuy_ratio"] < 0.38).values),
    ]
    one_rows = []
    for side, nm, m_arr in one_defs:
        r = eval_one_sided(df, np.nan_to_num(m_arr, nan=False).astype(bool), side, h1_mask, h2_mask, total_days, nm)
        if r:
            one_rows.append(r)
    lines.append("\n=== ۳. تست شکار یک‌طرفه (آیا خرید فقط UP یا فقط DOWN روی $0.01 لبه بیشتری دارد؟) ===")
    lines.append(pd.DataFrame(one_rows).sort_values("2nd3M%", ascending=False).to_string(index=False))

    # =================== بخش ۴: کشف خودکار ترکیب‌های ۲شرطی (آموزش ۳ ماه اول -> آزمون ۳ ماه دوم) ===================
    # انتخاب کاندیداهای سالم از روی ۳ ماه اول (Train) و تست بی‌طرف روی ۳ ماه دوم (Test)
    train_good = []
    base_wr1 = float(df.loc[h1_mask, "win_1c"].mean() * 100.0)
    for nm, m_s in conds:
        if "استراحت" in nm or "پایه" in nm:
            continue
        arr = m_s.fillna(False).values
        m1 = arr & h1_mask & (df["cooldown_ok"].values == 1)
        if m1.sum() >= 300:
            w1 = float(df["win_1c"].values[m1].mean() * 100.0)
            if w1 > base_wr1 + 0.05:
                train_good.append((nm, arr, w1))

    combo_rows = []
    seen_pairs = set()
    for i in range(len(train_good)):
        for j in range(i + 1, len(train_good)):
            n_i, a_i, _ = train_good[i]
            n_j, a_j, _ = train_good[j]
            comb = a_i & a_j & (df["cooldown_ok"].values == 1)
            if (comb & h1_mask).sum() < 120 or (comb & h2_mask).sum() < 120:
                continue
            r = eval_mask(df, comb, total_days, h1_mask, h2_mask, f"{n_i}  AND  {n_j}")
            if r and r["1st3M%"] >= 2.20 and r["2nd3M%"] >= 1.65:
                combo_rows.append(r)

    lines.append("\n=== ۴. برترین ترکیب‌های ۲شرطی کشف‌شده (فیلترشده روی ۳ ماه اول و تاییدشده در ۳ ماه سخت اخیر >= 1.65%) ===")
    if combo_rows:
        cdf = pd.DataFrame(combo_rows).sort_values(["2nd3M%", "t_stat"], ascending=[False, False]).head(20)
        lines.append(cdf.to_string(index=False))
    else:
        lines.append("هیچ ترکیب ۲شرطی با تعداد نمونه کافی (>=120 در هر نیمه) نتوانست در ۳ ماه اخیر به >= 1.65% برسد.")

    # =================== بخش ۵: رتبه‌بندی اهمیت ویژگی‌ها با یادگیری ماشین (RandomForest + درخت تصمیم) ===================
    ml_cols = [
        "utc_hour", "utc_min", "ir_hour", "dow", "in_best4", "in_wallst",
        "dist_1000", "dist_500", "dist_100",
        "dist_ext_1h_pct", "dist_ext_4h_pct", "dist_ext_24h_pct",
        "prev_ret", "prev_abs_ret", "prev_rng", "prev_body_ratio", "prev_max_wick",
        "prev_tbuy_ratio", "prev_tbuy_imbal",
        "abs_ret_15m", "abs_ret_1h", "rng_ratio_24h", "atr6_ratio_24h",
        "vol_ratio_24h", "btrd_ratio_24h", "poly_trd_ratio",
        "streak_abs", "rsi14", "abs_z_ema20", "candles_since_win", "cooldown_ok",
    ]
    X_all = df[ml_cols].replace([np.inf, -np.inf], np.nan)
    meds = X_all[h1_mask].median()
    X_all = X_all.fillna(meds)
    y_all = df["win_1c"].values

    X_tr, y_tr = X_all[h1_mask], y_all[h1_mask]
    X_te, y_te = X_all[h2_mask], y_all[h2_mask]

    rf = RandomForestClassifier(
        n_estimators=250, max_depth=6, min_samples_leaf=200,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    te_probs = rf.predict_proba(X_te)[:, 1]

    # ارزیابی دهک‌های مدل روی ۳ ماه سخت اخیر (آیا مدل واقعاً توان پیش‌بینی بردها را دارد؟)
    dec_rows = []
    qs = np.quantile(te_probs, [0.0, 0.50, 0.70, 0.80, 0.90, 0.95, 1.0])
    bands = [
        ("کل ۳ ماه اخیر (پایه)", np.ones(len(y_te), dtype=bool)),
        ("۵۰٪ ضعیف‌تر مدل", te_probs <= qs[1]),
        ("۵۰٪ برتر مدل", te_probs > qs[1]),
        ("۳۰٪ برتر مدل", te_probs > qs[2]),
        ("۲۰٪ برتر مدل", te_probs > qs[3]),
        ("۱۰٪ برتر مدل (اسنایپر ML)", te_probs > qs[4]),
        ("۵٪ برتر مدل (فوق‌اسنایپر ML)", te_probs > qs[5]),
    ]
    for b_nm, bm in bands:
        n_b = int(bm.sum())
        wr_b = float(y_te[bm].mean() * 100.0) if n_b > 0 else 0.0
        pnl_b = np.where(y_te[bm] == 1, 9.80, -0.10)
        cost_b = np.where(y_te[bm] == 1, 0.20, 0.10)
        roi_b = float(pnl_b.sum() / cost_b.sum() * 100.0) if n_b > 0 else 0.0
        mo_b = float(pnl_b.sum()) / max(1.0, total_days / 2.0) * 30.0
        dec_rows.append({
            "ML_Tier (Out-of-Sample 2nd 3M)": b_nm,
            "Tr/Day": round(n_b / max(1.0, total_days / 2.0), 1),
            "N_Test": n_b,
            "WR_Test%": round(wr_b, 2),
            "ROI_Test%": round(roi_b, 1),
            "Mo3M_10sh": f"${mo_b:+.0f}",
        })

    imp = pd.DataFrame({"Feature": ml_cols, "Importance%": np.round(rf.feature_importances_ * 100.0, 2)})
    imp = imp.sort_values("Importance%", ascending=False).head(12)

    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=400, class_weight="balanced", random_state=42)
    dt.fit(X_tr, y_tr)
    tree_txt = export_text(dt, feature_names=ml_cols, decimals=3)

    lines.append("\n=== ۵. آزمون نهایی یادگیری ماشین (آموزش روی ۳ ماه اول -> تست کور روی ۳ ماه سخت اخیر) ===")
    lines.append("   [اگر ۵٪ و ۱۰٪ برتر مدل وین‌ریت خیلی بالاتر از 1.39% گرفتند -> الگوی قابل شکار وجود دارد؛ اگر نزدیک 1.4-1.6% ماند -> بردها ذاتاً تصادفی‌اند]")
    lines.append(pd.DataFrame(dec_rows).to_string(index=False))
    lines.append("\n--- ۱۲ ویژگی مهم‌تر از دید RandomForest ---")
    lines.append(imp.to_string(index=False))
    lines.append("\n--- ساده ترین درخت تصمیم (قوانین قابل خواندن با عمق ۳) ---")
    lines.append(tree_txt)

    out = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
