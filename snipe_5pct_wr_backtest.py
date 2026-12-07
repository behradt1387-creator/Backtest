import io
import os
import math
import time
import zipfile
import asyncio
import argparse
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot"
BINANCE_API_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
ASSET_TO_SYM = {"btc": "BTCUSDT", "eth": "ETHUSDT", "sol": "SOLUSDT", "xrp": "XRPUSDT"}
ASSETS = ["btc", "eth", "sol", "xrp"]

TZ_IR = timezone(timedelta(hours=3, minutes=30))
DEAD_IR_HOURS = {2, 12, 19, 22}


async def fetch_json(session, url, params, retries=3):
    for attempt in range(retries):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                if resp.status == 200:
                    return await resp.json()
        except Exception:
            await asyncio.sleep(0.4 * (attempt + 1))
    return None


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


def parse_zip_into_array(raw_bytes: bytes, arr: np.ndarray, base_ts: int) -> int:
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
    if t_col[0] > 10**14:
        t_col = t_col // 1_000_000
    elif t_col[0] > 10**11:
        t_col = t_col // 1_000
    idx = t_col - base_ts
    valid = (idx >= 0) & (idx < len(arr))
    arr[idx[valid]] = p_col[valid]
    return int(valid.sum())


async def load_binance_1s_stream(session: aiohttp.ClientSession, sym: str, min_ts: int, max_ts: int):
    base_ts = min_ts - 4000
    end_ts = max_ts + 600
    arr = np.full((end_ts - base_ts) + 1, np.nan, dtype=np.float64)

    dt_s = datetime.fromtimestamp(base_ts, tz=timezone.utc)
    dt_e = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    months = []
    cy, cm = dt_s.year, dt_s.month
    while (cy, cm) <= (dt_e.year, dt_e.month):
        months.append((cy, cm))
        cm += 1
        if cm > 12:
            cm = 1
            cy += 1

    missing_months = []
    for y, m in months:
        url = f"{BINANCE_VISION_BASE}/monthly/klines/{sym}/1s/{sym}-1s-{y:04d}-{m:02d}.zip"
        raw = await download_zip_bytes(session, url)
        if raw:
            n_ok = parse_zip_into_array(raw, arr, base_ts)
            print(f"  [1s ZIP] {sym} {y:04d}-{m:02d}: {n_ok:,}s", flush=True)
        else:
            missing_months.append((y, m))

    sem = asyncio.Semaphore(6)
    daily_tasks = []
    for y, m in missing_months:
        d_cur = datetime(y, m, 1, tzinfo=timezone.utc)
        while d_cur.month == m and d_cur <= dt_e + timedelta(days=1):
            if d_cur + timedelta(days=1) >= dt_s:
                url = f"{BINANCE_VISION_BASE}/daily/klines/{sym}/1s/{sym}-1s-{d_cur.year:04d}-{d_cur.month:02d}-{d_cur.day:02d}.zip"
                daily_tasks.append(url)
            d_cur += timedelta(days=1)

    async def grab_day(u):
        async with sem:
            raw = await download_zip_bytes(session, u)
            return parse_zip_into_array(raw, arr, base_ts) if raw else 0

    if daily_tasks:
        res_d = await asyncio.gather(*(grab_day(u) for u in daily_tasks))
        print(f"  [1s Daily] {sym}: {sum(res_d):,}s ({len(daily_tasks)} days)", flush=True)

    # تکمیل روزهای خالی احتمالی در انتها با 1m API
    nan_idx = np.where(np.isnan(arr))[0]
    if len(nan_idx) > 300:
        chosen_api = None
        for api_u in BINANCE_API_URLS:
            chk = await fetch_json(session, api_u, {"symbol": sym, "interval": "1m", "limit": 2}, retries=2)
            if isinstance(chk, list) and chk:
                chosen_api = api_u
                break
        if chosen_api:
            gs = base_ts + int(nan_idx[0])
            ge = base_ts + int(nan_idx[-1])
            for s_ms in range(gs * 1000, ge * 1000 + 1, 60_000_000):
                e_ms = min(s_ms + 60_000_000 - 60_000, ge * 1000)
                data = await fetch_json(
                    session, chosen_api,
                    {"symbol": sym, "interval": "1m", "startTime": s_ms, "endTime": e_ms, "limit": 1000},
                )
                if isinstance(data, list):
                    for row in data:
                        off = (int(row[0]) // 1000) - base_ts
                        if 0 <= off < len(arr):
                            arr[off : min(len(arr), off + 60)] = float(row[4])

    arr = pd.Series(arr).ffill().bfill().values
    return arr, base_ts


def build_asset_1s_matrices(ts_common: np.ndarray, arr: np.ndarray, base_ts: int):
    """
    برای تمام تایم‌استمپ‌های مشترک (N_ts):
    ساخت ماتریس‌های دقیق 1 ثانیه‌ای بدون هیچ نگاه به آینده:
      - z_live: (N_ts, 300) float32 با نوسان زنده ۳ دقیقه‌ای (180s)
      - z_slow: (N_ts, 300) float32 با نوسان ۳۰ دقیقه‌ای (1800s)
      - vol_ratio_0: نسبت نوسان ۳ دقیقه‌ای به ۶۰ دقیقه‌ای در ثانیه 0
      - vol_ratio_live: (N_ts, 300) float32 نسبت نوسان زنده ۳ دقیقه‌ای به ۶۰ دقیقه‌ای
      - anchor_gap_z: (S_open - K_TWAP) نرمال‌شده در ثانیه 0
    """
    n_c = len(ts_common)
    i0 = (ts_common - base_ts).astype(np.int64)
    span = len(arr)

    dS = np.diff(arr, prepend=arr[0])
    cs_d = np.cumsum(np.insert(dS, 0, 0.0))
    cs_d2 = np.cumsum(np.insert(dS * dS, 0, 0.0))

    def rolling_sig(win: int) -> np.ndarray:
        out = np.full(span, np.nan, dtype=np.float64)
        idx = np.arange(win, span)
        m1 = (cs_d[idx] - cs_d[idx - win]) / float(win)
        m2 = (cs_d2[idx] - cs_d2[idx - win]) / float(win)
        out[idx] = np.sqrt(np.maximum(m2 - m1 * m1, 1e-14))
        return out

    sig180 = rolling_sig(180)
    sig1800 = rolling_sig(1800)
    sig3600 = rolling_sig(3600)

    tf = np.zeros(300, dtype=np.float64)
    tf[:241] = np.sqrt(260.0 - np.arange(241))
    r_tail = 300.0 - np.arange(241, 300)
    tf[241:] = (r_tail ** 1.5) / (60.0 * math.sqrt(3.0))

    t_grid = np.arange(300, dtype=np.int64)
    u_vec = np.arange(1, 60, dtype=np.float64)[None, :]

    z_live = np.empty((n_c, 300), dtype=np.float32)
    z_slow = np.empty((n_c, 300), dtype=np.float32)
    vol_ratio_live = np.empty((n_c, 300), dtype=np.float32)
    anchor_gap_z = np.empty(n_c, dtype=np.float32)
    vol_ratio_0 = np.empty(n_c, dtype=np.float32)

    for st in range(0, n_c, 4000):
        en = min(n_c, st + 4000)
        ic = i0[st:en]
        K = arr[ic[:, None] + np.arange(-60, 0)[None, :]].mean(axis=1)
        S = arr[ic[:, None] + t_grid[None, :]]

        min_s = K * 1.5e-5
        s_3m = np.maximum(sig180[ic[:, None] + t_grid[None, :]], min_s[:, None])
        s_30m = np.maximum(sig1800[ic], min_s)
        s_60m = np.maximum(sig3600[ic], min_s)

        E_AT = S.copy()
        s_bar = np.cumsum(S[:, 240:299], axis=1) / u_vec
        E_AT[:, 241:] = (u_vec / 60.0) * s_bar + ((60.0 - u_vec) / 60.0) * S[:, 241:]

        diff = E_AT - K[:, None]
        z_live[st:en] = (diff / (s_3m * tf[None, :])).astype(np.float32)
        z_slow[st:en] = (diff / (s_30m[:, None] * tf[None, :])).astype(np.float32)
        vol_ratio_live[st:en] = (s_3m / s_60m[:, None]).astype(np.float32)

        # شکاف لنگر در ثانیه 0 (S_open - K_TWAP) بر حسب انحراف معیار واقعی این شکاف (sig_60m * sqrt(20))
        anchor_gap_z[st:en] = ((S[:, 0] - K) / (s_60m * math.sqrt(20.0))).astype(np.float32)
        vol_ratio_0[st:en] = (s_3m[:, 0] / s_60m).astype(np.float32)

    return z_live, z_slow, vol_ratio_live, anchor_gap_z, vol_ratio_0


def first_true_sec(cond_mat: np.ndarray, default_sec: int = 300) -> np.ndarray:
    """اولین ثانیه‌ای (0..299) که شرط کنسل فعال می‌شود؛ اگر هرگز نشد = default_sec"""
    has = cond_mat.any(axis=1)
    return np.where(has, np.argmax(cond_mat, axis=1), default_sec).astype(np.int16)


def eval_fills(f_up: np.ndarray, f_dn: np.ndarray, w: np.ndarray, ts: np.ndarray, shares: float = 20.0):
    """ارزیابی دقیق: هر سمت پرشده مستقل محاسبه می‌شود (چون ممکن است فقط ۱ سمت فعال باشد)"""
    n_fills = int(f_up.sum() + f_dn.sum())
    n_candles_act = int((f_up | f_dn).sum())
    wins = int((f_up & (w == 0)).sum() + (f_dn & (w == 1)).sum())
    days = max(1.0, (int(ts.max()) - int(ts.min())) / 86400.0) if len(ts) > 1 else 1.0

    cost = (f_up.astype(np.float64) + f_dn.astype(np.float64)) * 0.01 * shares
    payout = ((f_up & (w == 0)).astype(np.float64) + (f_dn & (w == 1)).astype(np.float64)) * shares
    pnl = payout - cost

    if n_fills == 0:
        return {"fills_d": 0.0, "wins_d": 0.0, "wr": 0.0, "roi": 0.0, "mo": 0.0, "mdd": 0.0, "t_st": 0.0, "pnl": pnl, "n_fills": 0}

    wr = wins / n_fills * 100.0
    tot_c = float(cost.sum())
    tot_p = float(pnl.sum())
    roi = tot_p / tot_c * 100.0 if tot_c > 0 else 0.0
    mo = tot_p / days * 30.0

    order = np.argsort(ts, kind="mergesort")
    cum = np.cumsum(pnl[order])
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    mdd = float(np.max(peak - cum))

    act_m = f_up | f_dn
    ap = pnl[act_m]
    std = float(np.std(ap, ddof=1)) if n_candles_act > 1 else 0.0
    t_st = float(np.mean(ap) / (std / math.sqrt(n_candles_act))) if std > 0 else 0.0

    return {
        "fills_d": n_fills / days,
        "wins_d": wins / days,
        "wr": wr,
        "roi": roi,
        "mo": mo,
        "mdd": mdd,
        "t_st": t_st,
        "pnl": pnl,
        "n_fills": n_fills,
    }


def monte_carlo_30d(pnl_all: np.ndarray, day_ids: np.ndarray, start_usd: float, n_sims: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    df_d = pd.DataFrame({"d": day_ids, "p": pnl_all}).groupby("d")["p"].sum().values
    if len(df_d) < 7:
        return None
    idx = rng.integers(0, len(df_d), size=(n_sims, 30))
    paths = df_d[idx]
    cum = np.cumsum(paths, axis=1)
    eq = start_usd + cum
    busted = np.minimum(start_usd, eq.min(axis=1)) <= 0.0

    eq_full = np.hstack([np.full((n_sims, 1), start_usd), eq])
    peaks = np.maximum.accumulate(eq_full, axis=1)
    mdds = (peaks - eq_full).max(axis=1)

    mo_pnl = cum[:, -1]
    wk_pnl = df_d[rng.integers(0, len(df_d), size=(n_sims, 7))].sum(axis=1)
    return {
        "Bust%": round(float(busted.mean() * 100.0), 1),
        "Prob>=$1000/Mo": round(float((mo_pnl >= 1000.0).mean() * 100.0), 1),
        "Med_Mo$": f"${float(np.median(mo_pnl)):+.0f}",
        "P10_Mo$": f"${float(np.quantile(mo_pnl, 0.10)):+.0f}",
        "Worst5%_Wk$": f"${float(np.quantile(wk_pnl, 0.05)):+.0f}",
        "P95_MDD$": round(float(np.quantile(mdds, 0.95)), 0),
    }


async def run_analysis(raw_csv: str, out_txt: str):
    if not os.path.exists(raw_csv):
        raise FileNotFoundError(f"فایل {raw_csv} یافت نشد.")

    raw = pd.read_csv(raw_csv)
    raw = raw.drop_duplicates(subset=["asset", "ts"], keep="last").sort_values(["ts", "asset"]).reset_index(drop=True)
    ts_common = np.sort(raw["ts"].unique())
    ts_to_idx = {int(t): i for i, t in enumerate(ts_common)}

    min_ts, max_ts = int(ts_common[0]), int(ts_common[-1])
    print(f"دیتای خام لود شد: {len(raw):,} کندل | {len(ts_common):,} تایم‌استمپ مشترک", flush=True)

    # لود قیمت‌های ۱ ثانیه‌ای هر ۴ ارز و ساخت ماتریس‌های پیوسته
    z_live_map = {}
    z_slow_map = {}
    vr_live_map = {}
    agap_map = {}
    vr0_map = {}

    connector = aiohttp.TCPConnector(limit=10, ssl=False)
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        for a in ASSETS:
            sym = ASSET_TO_SYM[a]
            print(f"\n[1s Stream] دانلود و محاسبه {sym}...", flush=True)
            arr, base_ts = await load_binance_1s_stream(session, sym, min_ts, max_ts)
            zl, zs, vrl, ag, vr0 = build_asset_1s_matrices(ts_common, arr, base_ts)
            del arr
            z_live_map[a] = zl
            z_slow_map[a] = zs
            vr_live_map[a] = vrl
            agap_map[a] = ag
            vr0_map[a] = vr0

    # ماتریس میانگین Z سه ارز رقیب (Cross-Asset Peer Z) برای تشخیص واگرایی واقعی در هر ثانیه
    z_sum_all = z_live_map["btc"] + z_live_map["eth"] + z_live_map["sol"] + z_live_map["xrp"]
    peer_z_map = {a: ((z_sum_all - z_live_map[a]) / 3.0).astype(np.float32) for a in ASSETS}
    del z_sum_all

    # استخراج بردارهای ردیف‌به‌ردیف منطبق بر جدول raw + محاسبه پیش‌محاسبات کنسل
    # برای کارایی بالا، هر ارز را جداگانه پردازش و سپس الحاق می‌کنیم
    per_asset = {}
    for a in ASSETS:
        sub = raw[raw["asset"] == a].sort_values("ts").reset_index(drop=True)
        if sub.empty:
            continue
        ridx = np.array([ts_to_idx[int(t)] for t in sub["ts"].values], dtype=np.int64)
        zl = z_live_map[a][ridx]
        zs = z_slow_map[a][ridx]
        vrl = vr_live_map[a][ridx]
        pz = peer_z_map[a][ridx]
        ag = agap_map[a][ridx]
        vr0 = vr0_map[a][ridx]

        # فیلتر DNA (دقیقه :25 + ۴ ساعت مرده + استراحت ۱ کندلی)
        dt_utc = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in sub["ts"].values]
        dt_ir = [d.astimezone(TZ_IR) for d in dt_utc]
        utc_min = np.array([d.minute for d in dt_utc])
        ir_hr = np.array([d.hour for d in dt_ir])
        w = sub["winner_idx"].values
        t_up = sub["t_up_1c"].values.astype(np.int16)
        t_dn = sub["t_dn_1c"].values.astype(np.int16)
        t_up_q = sub["t_up_1c_q200"].values.astype(np.int16)
        t_dn_q = sub["t_dn_1c_q200"].values.astype(np.int16)

        base_win = ((t_up <= 300) & (w == 0)) | ((t_dn <= 300) & (w == 1))
        prev_win = pd.Series(base_win.astype(int)).shift(1).fillna(0).values
        prev_2c = sub["both_2c"].shift(1).fillna(0).values
        dna_ok = (prev_win == 0) & (prev_2c == 0) & (utc_min != 25) & (~np.isin(ir_hr, list(DEAD_IR_HOURS)))

        # مقادیر لحظه دقیق پر شدن (فقط برای گزارش ایکس‌ری تشخیصی!)
        rows_i = np.arange(len(sub))
        t_up_c = np.clip(t_up, 0, 299)
        t_dn_c = np.clip(t_dn, 0, 299)
        z_at_up = zl[rows_i, t_up_c]
        z_at_dn = zl[rows_i, t_dn_c]
        zs_at_up = zs[rows_i, t_up_c]
        zs_at_dn = zs[rows_i, t_dn_c]
        vr_at_up = vrl[rows_i, t_up_c]
        vr_at_dn = vrl[rows_i, t_dn_c]
        div_at_up = pz[rows_i, t_up_c] - z_at_up     # مثبت بزرگ = فقط این ارز ریخته!
        div_at_dn = z_at_dn - pz[rows_i, t_dn_c]     # مثبت بزرگ = فقط این ارز پامپ شده!

        # پیش‌محاسبه زمان اولین فعال شدن سپر کنسل برای سطوح مختلف Z_kill (هم با نوسان زنده و هم ۳۰ دقیقه‌ای)
        tk_live_up, tk_live_dn = {}, {}
        tk_slow_up, tk_slow_dn = {}, {}
        for zt in [1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0]:
            tk_live_up[zt] = first_true_sec(zl <= -zt)
            tk_live_dn[zt] = first_true_sec(zl >= zt)
            tk_slow_up[zt] = first_true_sec(zs <= -zt)
            tk_slow_dn[zt] = first_true_sec(zs >= zt)

        # سپر کنسل واگرایی متقاطع: اگر خود ارز از -z_self رد شد و ارزهای رقیب هم تایید کردند (pz <= -z_peer) کنسل کن!
        tk_div_up, tk_div_dn = {}, {}
        for name_d, z_s, z_p in [
            ("sync_1.5_0.8", 1.5, 0.8),
            ("sync_1.8_0.8", 1.8, 0.8),
            ("sync_1.8_1.0", 1.8, 1.0),
            ("sync_2.0_1.0", 2.0, 1.0),
            ("hard_div_1.5", 1.5, 0.3),
        ]:
            # کنسل سریع وقتی هر دو ریختند (یا وقتی خود ارز خیلی عمیق رفت: |z| >= z_s + 1.0)
            tk_div_up[name_d] = first_true_sec(((zl <= -z_s) & (pz <= -z_p)) | (zl <= -(z_s + 1.0)))
            tk_div_dn[name_d] = first_true_sec(((zl >= z_s) & (pz >= z_p)) | (zl >= (z_s + 1.0)))

        # سپر کنسل ترکیبی با انفجار نوسان: اگر نوسان لحظه‌ای خواب است (vrl < v_min) آستانه خیلی سخت (1.2)، اگر منفجر است آزادتر (2.2)
        tk_vol_up, tk_vol_dn = {}, {}
        for v_min, z_hi in [(1.3, 2.0), (1.5, 2.0), (1.5, 2.3), (1.8, 2.3)]:
            key = f"v{v_min}_z{z_hi}"
            tk_vol_up[key] = first_true_sec(((vrl < v_min) & (zl <= -1.2)) | (zl <= -z_hi))
            tk_vol_dn[key] = first_true_sec(((vrl < v_min) & (zl >= 1.2)) | (zl >= z_hi))

        per_asset[a] = {
            "ts": sub["ts"].values,
            "day_id": (sub["ts"].values // 86400).astype(np.int64),
            "ym": np.array([d.strftime("%Y-%m") for d in dt_utc]),
            "w": w,
            "t_up": t_up, "t_dn": t_dn,
            "t_up_q": t_up_q, "t_dn_q": t_dn_q,
            "dna_ok": dna_ok,
            "ag": ag, "vr0": vr0,
            "z_at_up": z_at_up, "z_at_dn": z_at_dn,
            "zs_at_up": zs_at_up, "zs_at_dn": zs_at_dn,
            "vr_at_up": vr_at_up, "vr_at_dn": vr_at_dn,
            "div_at_up": div_at_up, "div_at_dn": div_at_dn,
            "tk_live_up": tk_live_up, "tk_live_dn": tk_live_dn,
            "tk_slow_up": tk_slow_up, "tk_slow_dn": tk_slow_dn,
            "tk_div_up": tk_div_up, "tk_div_dn": tk_div_dn,
            "tk_vol_up": tk_vol_up, "tk_vol_dn": tk_vol_dn,
        }

    # آزادسازی ماتریس‌های بزرگ
    del z_live_map, z_slow_map, vr_live_map, peer_z_map

    # تجمیع کل ۴ ارز
    def cat(field):
        return np.concatenate([per_asset[a][field] for a in ASSETS if a in per_asset])

    def cat_dict(dname, key):
        return np.concatenate([per_asset[a][dname][key] for a in ASSETS if a in per_asset])

    ts_all = cat("ts")
    day_all = cat("day_id")
    ym_all = cat("ym")
    coin_all = np.concatenate([np.full(len(per_asset[a]["ts"]), a.upper()) for a in ASSETS if a in per_asset])
    w_all = cat("w")
    t_up_all, t_dn_all = cat("t_up"), cat("t_dn")
    t_up_q_all, t_dn_q_all = cat("t_up_q"), cat("t_dn_q")
    dna_all = cat("dna_ok")
    ag_all = cat("ag")
    vr0_all = cat("vr0")

    split_ts = int(np.median(ts_all))
    m_h1 = ts_all < split_ts
    m_h2 = ts_all >= split_ts

    d_start = datetime.fromtimestamp(int(ts_all.min()), tz=timezone.utc).strftime("%Y-%m-%d")
    d_mid = datetime.fromtimestamp(split_ts, tz=timezone.utc).strftime("%Y-%m-%d")
    d_end = datetime.fromtimestamp(int(ts_all.max()), tz=timezone.utc).strftime("%Y-%m-%d")
    total_days = (int(ts_all.max()) - int(ts_all.min())) / 86400.0

    lines = []
    lines.append("=" * 134)
    lines.append(f"🧬 ایکس‌ری و بک‌تست استراتژی «سپر کنسل پیوسته ۴-لایه» برای رساندن وین‌ریت $0.01 به بالای ۵٪")
    lines.append(f"   • بازه کامل TWAP: {d_start} تا {d_end} ({total_days:.1f} روز | {len(ts_all):,} کندل روی BTC/ETH/SOL/XRP)")
    lines.append(f"   • نیمه اول (Train): {d_start} تا {d_mid} | نیمه دوم (تست کور OOS): {d_mid} تا {d_end}")
    lines.append("=" * 134)

    # =================== بخش ۱: ایکس‌ری تشخیصی (چه زمانی $0.01 واقعاً ۵٪+ وین‌ریت دارد؟) ===================
    # جمع کردن کل پرشدن‌های سمت UP و سمت DOWN به‌صورت یک لیست واحد از رویدادهای Fill
    m_u = t_up_all <= 300
    m_d = t_dn_all <= 300

    fill_z_live = np.concatenate([-cat("z_at_up")[m_u], cat("z_at_dn")[m_d]])  # همیشه مثبت = چقدر در ضرر بوده لحظه پر شدن
    fill_z_slow = np.concatenate([-cat("zs_at_up")[m_u], cat("zs_at_dn")[m_d]])
    fill_vr = np.concatenate([cat("vr_at_up")[m_u], cat("vr_at_dn")[m_d]])
    fill_div = np.concatenate([cat("div_at_up")[m_u], cat("div_at_dn")[m_d]])
    fill_ag = np.concatenate([ag_all[m_u], -ag_all[m_d]])  # مثبت = خطای دید شکاف لنگر به نفع این سمت!
    fill_win = np.concatenate([(w_all[m_u] == 0), (w_all[m_d] == 1)])
    fill_t = np.concatenate([t_up_all[m_u], t_dn_all[m_d]])

    def xray_table(values: np.ndarray, bins: list, title: str):
        rows = []
        for lbl, lo, hi in bins:
            m = (values >= lo) & (values < hi)
            cnt = int(m.sum())
            if cnt == 0:
                continue
            wr = float(fill_win[m].mean() * 100.0)
            rows.append({
                title: lbl,
                "Fills": cnt,
                "Share%": round(cnt / len(values) * 100.0, 1),
                "Wins": int(fill_win[m].sum()),
                "True_WR%": round(wr, 2),
                "ROI%": round((wr - 1.0) * 100.0, 0),
            })
        return pd.DataFrame(rows).to_string(index=False)

    lines.append("\n=== ۱-الف. ایکس‌ری ۱: نمره زنده Z_TWAP (نوسان ۳ دقیقه‌ای) در لحظه دقیق پر شدن $0.01 ===")
    lines.append(xray_table(fill_z_live, [
        ("Z < 1.0 (پر شدن کاملاً زودهنگام/پنیک!)", -99, 1.0),
        ("1.0 <= Z < 1.5 (نزدیک به خط شروع)", 1.0, 1.5),
        ("1.5 <= Z < 2.0 (حاشیه برگشت‌پذیر)", 1.5, 2.0),
        ("2.0 <= Z < 2.5 (میانه)", 2.0, 2.5),
        ("2.5 <= Z < 3.5 (دور از خط شروع)", 2.5, 3.5),
        ("Z >= 3.5 (قرارداد عملاً مرده!)", 3.5, 999),
    ], "Z_TWAP_Live_at_Fill"))

    lines.append("\n=== ۱-ب. ایکس‌ری ۲: شکاف لنگر TWAP (Anchor Gap Illusion به نفع سمت پرشده) ===")
    lines.append(xray_table(fill_ag, [
        ("Gap < -1.0 (برخلاف جهت ما)", -99, -1.0),
        ("-1.0 <= Gap < 0.0 (مخالف خفیف)", -1.0, 0.0),
        ("0.0 <= Gap < +0.8 (خنثی/موافق خفیف)", 0.0, 0.8),
        ("+0.8 <= Gap < +1.5 (خطای دید قوی!)", 0.8, 1.5),
        ("Gap >= +1.5 (خطای دید خیلی قوی!)", 1.5, 99),
    ], "Anchor_Gap_Favor"))

    lines.append("\n=== ۱-ج. ایکس‌ری ۳: انفجار نوسان لحظه‌ای (sigma_3m / sigma_60m) در لحظه پر شدن ===")
    lines.append(xray_table(fill_vr, [
        ("VolRatio < 0.8 (بازار خواب‌آلود)", 0.0, 0.8),
        ("0.8 <= VolRatio < 1.2 (عادی)", 0.8, 1.2),
        ("1.2 <= VolRatio < 1.6 (بیدار شدن نوسان)", 1.2, 1.6),
        ("1.6 <= VolRatio < 2.2 (شوک نوسان!)", 1.6, 2.2),
        ("VolRatio >= 2.2 (انفجار نوسان!)", 2.2, 99),
    ], "Vol_Shock_Ratio"))

    lines.append("\n=== ۱-د. ایکس‌ری ۴: واگرایی متقاطع با ۳ ارز دیگر (Peer_Z - Self_Z در لحظه پر شدن) ===")
    lines.append(xray_table(fill_div, [
        ("Div < -0.5 (ریزش شدیدترِ بقیه ارزها)", -99, -0.5),
        ("-0.5 <= Div < +0.5 (حرکت هم‌جهت کل بازار)", -0.5, 0.5),
        ("+0.5 <= Div < +1.5 (واگرایی متوسط)", 0.5, 1.5),
        ("Div >= +1.5 (شدوی ایزوله تک‌ارزی!)", 1.5, 99),
    ], "Cross_Asset_Divergence"))

    # =================== بخش ۲: ماتریس کامل استراتژی‌های «سپر کنسل پیوسته» (با +2s تاخیر واقعی!) ===================
    def run_rule(spec: dict, latency: int = 2, queue_mode: str = "touch"):
        tu = t_up_all if queue_mode == "touch" else t_up_q_all
        td = t_dn_all if queue_mode == "touch" else t_dn_q_all

        allow_up = np.ones(len(ts_all), dtype=bool)
        allow_dn = np.ones(len(ts_all), dtype=bool)

        if spec.get("dna", False):
            allow_up &= dna_all
            allow_dn &= dna_all

        if "ag_min" in spec:
            g = spec["ag_min"]
            allow_up &= (ag_all >= g)
            allow_dn &= (ag_all <= -g)

        if "vr0_min" in spec:
            v0 = spec["vr0_min"]
            allow_up &= (vr0_all >= v0)
            allow_dn &= (vr0_all >= v0)

        t_max = spec.get("t_max", 300)
        lim_up = np.full(len(ts_all), t_max, dtype=np.int16)
        lim_dn = np.full(len(ts_all), t_max, dtype=np.int16)

        kind = spec["kind"]
        if kind == "live_z":
            lim_up = np.minimum(lim_up, cat_dict("tk_live_up", spec["z"]))
            lim_dn = np.minimum(lim_dn, cat_dict("tk_live_dn", spec["z"]))
        elif kind == "slow_z":
            lim_up = np.minimum(lim_up, cat_dict("tk_slow_up", spec["z"]))
            lim_dn = np.minimum(lim_dn, cat_dict("tk_slow_dn", spec["z"]))
        elif kind == "div_z":
            lim_up = np.minimum(lim_up, cat_dict("tk_div_up", spec["dkey"]))
            lim_dn = np.minimum(lim_dn, cat_dict("tk_div_dn", spec["dkey"]))
        elif kind == "vol_z":
            lim_up = np.minimum(lim_up, cat_dict("tk_vol_up", spec["vkey"]))
            lim_dn = np.minimum(lim_dn, cat_dict("tk_vol_dn", spec["vkey"]))
        elif kind == "passive":
            pass

        # اعمال تاخیر واقعی کنسل (+latency ثانیه): اگر تا t_kill + latency پر شد، کنسل دیر رسیده!
        eff_up = np.where(lim_up < 300, np.minimum(300, lim_up + latency), 300)
        eff_dn = np.where(lim_dn < 300, np.minimum(300, lim_dn + latency), 300)

        f_up = allow_up & (tu <= eff_up)
        f_dn = allow_dn & (td <= eff_dn)
        return f_up, f_dn

    strategies = [
        {"name": "۰) پایه ۲۴ ساعته بدون کنسل (۴ ارز)", "kind": "passive"},
        {"name": "۱) فقط سپر Z_Live <= 2.5 + T<=240s", "kind": "live_z", "z": 2.5, "t_max": 240},
        {"name": "۲) فقط سپر Z_Live <= 2.0 + T<=240s", "kind": "live_z", "z": 2.0, "t_max": 240},
        {"name": "۳) فقط سپر Z_Live <= 1.8 + T<=240s", "kind": "live_z", "z": 1.8, "t_max": 240},
        {"name": "۴) فقط سپر Z_Live <= 1.5 + T<=240s", "kind": "live_z", "z": 1.5, "t_max": 240},
        {"name": "۵) فقط سپر Z_Live <= 1.2 + T<=240s", "kind": "live_z", "z": 1.2, "t_max": 240},
        {"name": "۶) سپر Z_Slow(30m) <= 1.8 + T<=240s", "kind": "slow_z", "z": 1.8, "t_max": 240},
        {"name": "۷) سپر Z_Slow(30m) <= 1.5 + T<=240s", "kind": "slow_z", "z": 1.5, "t_max": 240},
        {"name": "۸) فقط فیلتر شکاف لنگر AnchorGap >= 0.8", "kind": "passive", "ag_min": 0.8, "t_max": 240},
        {"name": "۹) فقط فیلتر انفجار نوسان VolRatio0 >= 1.5", "kind": "passive", "vr0_min": 1.5, "t_max": 240},
        {"name": "۱۰) سپر واگرایی ۴-ارزی (sync 1.8 / 0.8)", "kind": "div_z", "dkey": "sync_1.8_0.8", "t_max": 240},
        {"name": "۱۱) سپر واگرایی ۴-ارزی (sync 1.5 / 0.8)", "kind": "div_z", "dkey": "sync_1.5_0.8", "t_max": 240},
        {"name": "۱۲) سپر تطبیقی نوسان (v1.5 / z2.0) + T<=240s", "kind": "vol_z", "vkey": "v1.5_z2.0", "t_max": 240},
        {"name": "۱۳) ترکیب A: Z_Live<=1.8 + AnchorGap>=0.5 + DNA", "kind": "live_z", "z": 1.8, "ag_min": 0.5, "dna": True, "t_max": 240},
        {"name": "۱۴) ترکیب B: Z_Live<=1.5 + AnchorGap>=0.5 + DNA", "kind": "live_z", "z": 1.5, "ag_min": 0.5, "dna": True, "t_max": 240},
        {"name": "۱۵) ترکیب C: Z_Live<=1.5 + VolRatio0>=1.3 + DNA", "kind": "live_z", "z": 1.5, "vr0_min": 1.3, "dna": True, "t_max": 240},
        {"name": "۱۶) ترکیب D: Z_Live<=1.5 + T<=210s + DNA", "kind": "live_z", "z": 1.5, "dna": True, "t_max": 210},
        {"name": "۱۷) ترکیب E: واگرایی(1.5/0.8) + Anchor>=0.5 + DNA", "kind": "div_z", "dkey": "sync_1.5_0.8", "ag_min": 0.5, "dna": True, "t_max": 240},
        {"name": "۱۸) ترکیب F: نوسان تطبیقی(v1.5/z2.0) + Anchor>=0.5", "kind": "vol_z", "vkey": "v1.5_z2.0", "ag_min": 0.5, "dna": True, "t_max": 240},
        {"name": "۱۹) فوق-گزینشی: Z_Live<=1.2 + Anchor>=0.5 + Vol>=1.2", "kind": "live_z", "z": 1.2, "ag_min": 0.5, "vr0_min": 1.2, "t_max": 240},
    ]

    t2_rows = []
    scored_h1 = []
    for sp in strategies:
        fu, fd = run_rule(sp, latency=2, queue_mode="touch")
        sa = eval_fills(fu, fd, w_all, ts_all, shares=20.0)
        s1 = eval_fills(fu[m_h1], fd[m_h1], w_all[m_h1], ts_all[m_h1], shares=20.0)
        s2 = eval_fills(fu[m_h2], fd[m_h2], w_all[m_h2], ts_all[m_h2], shares=20.0)
        t2_rows.append({
            "Strategy (4 Coins | Latency +2s | 20sh | Touch)": sp["name"],
            "Fill/D": round(sa["fills_d"], 1),
            "Win/D": round(sa["wins_d"], 2),
            "WR_All%": round(sa["wr"], 2),
            "WR_H1%": round(s1["wr"], 2),
            "WR_H2%(OOS)": round(s2["wr"], 2),
            "ROI%": round(sa["roi"], 0),
            "Mo20sh_H1": f"${s1['mo']:+.0f}",
            "Mo20sh_H2": f"${s2['mo']:+.0f}",
            "MDD_20sh$": round(sa["mdd"], 0),
            "t_H2": round(s2["t_st"], 2),
        })
        # امتیازدهی برای انتخاب خودکار صرفاً روی H1 (حداقل ۱۰ پرشدن در روز برای رسیدن به سود بالا)
        if sp["kind"] != "passive" and s1["fills_d"] >= 8.0 and s1["t_st"] > 1.0:
            scored_h1.append((s1["wr"] * math.log1p(s1["fills_d"]), sp))

    lines.append("\n=== ۲. ماتریس کامل ۲۰ استراتژی سپر کنسل پیوسته (تاخیر واقعی +2s | ۴ ارز | ۲۰ سهم | Touch) ===")
    lines.append(pd.DataFrame(t2_rows).to_string(index=False))

    # =================== بخش ۳: تست استرس بی‌رحمانه روی ۵ استراتژی برتر نیمه اول ===================
    # بررسی تاثیر تاخیر +3s و صف سنگین Q200 روی برندگان نیمه اول
    scored_h1.sort(key=lambda x: x[0], reverse=True)
    top_specs = [x[1] for x in scored_h1[:5]] if scored_h1 else strategies[2:7]

    stress_rows = []
    for sp in top_specs:
        fu2, fd2 = run_rule(sp, latency=2, queue_mode="touch")
        fu3, fd3 = run_rule(sp, latency=3, queue_mode="touch")
        fuq, fdq = run_rule(sp, latency=2, queue_mode="q200")
        s_t2 = eval_fills(fu2[m_h2], fd2[m_h2], w_all[m_h2], ts_all[m_h2], shares=20.0)
        s_t3 = eval_fills(fu3[m_h2], fd3[m_h2], w_all[m_h2], ts_all[m_h2], shares=20.0)
        s_q2 = eval_fills(fuq[m_h2], fdq[m_h2], w_all[m_h2], ts_all[m_h2], shares=20.0)
        stress_rows.append({
            "Top5_From_H1 (Tested Blind on H2 OOS | 20sh)": sp["name"],
            "Touch+2s_WR%": round(s_t2["wr"], 2),
            "Touch+2s_Mo$": f"${s_t2['mo']:+.0f}",
            "Touch+3s_WR%": round(s_t3["wr"], 2),
            "Touch+3s_Mo$": f"${s_t3['mo']:+.0f}",
            "Q200+2s_Fill/D": round(s_q2["fills_d"], 1),
            "Q200+2s_WR%": round(s_q2["wr"], 2),
            "Q200+2s_Mo$": f"${s_q2['mo']:+.0f}",
            "Q200_t_H2": round(s_q2["t_st"], 2),
        })
    lines.append("\n=== ۳. تست استرس ۵ استراتژی برتر نیمه اول روی نیمه دوم کور (تاخیر +3s و صف سنگین >=200 سهم) ===")
    lines.append(pd.DataFrame(stress_rows).to_string(index=False))

    # =================== بخش ۴: تفکیک ارزی و ماه‌به‌ماه برنده اول ===================
    champ = top_specs[0]
    fu_c, fd_c = run_rule(champ, latency=2, queue_mode="touch")
    fu_cq, fd_cq = run_rule(champ, latency=2, queue_mode="q200")

    coin_rows = []
    for c_name in ["BTC", "ETH", "SOL", "XRP"]:
        mc = coin_all == c_name
        st = eval_fills(fu_c[mc], fd_c[mc], w_all[mc], ts_all[mc], shares=20.0)
        sq = eval_fills(fu_cq[mc], fd_cq[mc], w_all[mc], ts_all[mc], shares=20.0)
        coin_rows.append({
            "Coin": c_name,
            "Touch_Fill/D": round(st["fills_d"], 1),
            "Touch_WR%": round(st["wr"], 2),
            "Touch_Mo(20sh)": f"${st['mo']:+.0f}",
            "Touch_t": round(st["t_st"], 2),
            "Q200_Fill/D": round(sq["fills_d"], 1),
            "Q200_WR%": round(sq["wr"], 2),
            "Q200_Mo(20sh)": f"${sq['mo']:+.0f}",
            "Q200_t": round(sq["t_st"], 2),
        })
    lines.append(f"\n=== ۴. عملکرد تفکیکی ۴ ارز برای قهرمان نیمه اول: «{champ['name']}» (۲۰ سهم) ===")
    lines.append(pd.DataFrame(coin_rows).to_string(index=False))

    # جدول ماه‌به‌ماه قهرمان
    sa_c = eval_fills(fu_c, fd_c, w_all, ts_all, shares=20.0)
    sa_cq = eval_fills(fu_cq, fd_cq, w_all, ts_all, shares=20.0)
    mo_rows = []
    for ym in sorted(np.unique(ym_all)):
        mm = ym_all == ym
        st = eval_fills(fu_c[mm], fd_c[mm], w_all[mm], ts_all[mm], shares=20.0)
        sq = eval_fills(fu_cq[mm], fd_cq[mm], w_all[mm], ts_all[mm], shares=20.0)
        mo_rows.append({
            "Month": ym,
            "Touch_Fills": st["n_fills"],
            "Touch_WR%": round(st["wr"], 2),
            "Touch_20sh$": f"${st['pnl'].sum():+.0f}",
            "Touch_MDD$": round(st["mdd"], 0),
            "Q200_Fills": sq["n_fills"],
            "Q200_WR%": round(sq["wr"], 2),
            "Q200_20sh$": f"${sq['pnl'].sum():+.0f}",
        })
    lines.append(f"\n=== ۵. کارنامه ماه‌به‌ماه قهرمان «{champ['name']}» (۲۰ سهم) ===")
    lines.append(pd.DataFrame(mo_rows).to_string(index=False))

    # =================== بخش ۶: مونت‌کارلو ۵,۰۰۰ مسیره (تست رسیدن به $1,000/ماه روی H2 کور) ===================
    mc_rows = []
    for q_lbl, fu_m, fd_m in [("Touch (+2s)", fu_c, fd_c), ("Q200 (+2s)", fu_cq, fd_cq)]:
        for sh, cap in [(15, 100), (25, 200), (40, 350)]:
            ev = eval_fills(fu_m[m_h2], fd_m[m_h2], w_all[m_h2], ts_all[m_h2], shares=float(sh))
            mc = monte_carlo_30d(ev["pnl"], day_all[m_h2], start_usd=float(cap), n_sims=5000)
            if mc:
                mc_rows.append({"Mode / Size / Capital (OOS H2)": f"{q_lbl} | {sh}sh | Cap ${cap}", **mc})
    lines.append(f"\n=== ۶. شبیه‌سازی مونت‌کارلو ۵,۰۰۰ مسیره ۳۰ روزه روی نیمه دوم کور ({champ['name']}) ===")
    lines.append(pd.DataFrame(mc_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-csv", type=str, default="data/poly_twap_3phase_raw.csv")
    parser.add_argument("--out", type=str, default="snipe_5pct_wr_report.txt")
    args = parser.parse_args()
    asyncio.run(run_analysis(args.raw_csv, args.out))
