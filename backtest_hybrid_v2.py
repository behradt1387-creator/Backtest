import json
import math
import os
import random
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

START_USD = float(os.getenv("START_USD", "4.69"))
TARGET_USD = float(os.getenv("TARGET_USD", "35.0"))
SHARES = int(os.getenv("SHARES", "5"))
PRICE = 0.01
Z_KILL = float(os.getenv("Z_KILL", "2.0"))
T_CANCEL_SEC = int(os.getenv("T_CANCEL_SEC", "238"))
MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS_USD", "1.5"))
DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "14"))
SKIP_WEEKEND = os.getenv("SKIP_WEEKEND", "true").lower() == "true"
SKIP_MIN_25 = os.getenv("SKIP_MIN_25", "true").lower() == "true"
SKIP_DEAD_HOURS = os.getenv("SKIP_DEAD_HOURS", "true").lower() == "true"
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "6"))

raw_dead = os.getenv("DEAD_IR_HOURS", "12").strip()
DEAD_IR_HOURS = {int(x.strip()) for x in raw_dead.split(",") if x.strip().isdigit()}

GAMMA_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"


def http_get_json(url, retries=4, timeout=20):
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (2 ** attempt))
                continue
            return None
        except Exception:
            time.sleep(0.4 * (2 ** attempt))
    return None


def fetch_binance_1m(symbol="BTCUSDT", days=14):
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    # 2 ساعت اضافه در ابتدا برای گرم شدن سیگمای غلتان
    start_ms = end_ms - days * 86400 * 1000 - 7200 * 1000
    cur = start_ms
    rows = []
    while cur < end_ms:
        url = (
            f"https://data-api.binance.vision/api/v3/klines"
            f"?symbol={symbol}&interval=1m&startTime={cur}&limit=1000"
        )
        data = http_get_json(url)
        if not data:
            break
        rows.extend(data)
        cur = data[-1][0] + 60_000
        if len(data) < 1000:
            break
        time.sleep(0.03)
    return rows


def compute_binance_cancel_times(klines, min_win_ts):
    """محاسبه لحظه دقیق کنسل هر سمت بر اساس Z_KILL و T_CANCEL_SEC روی دیتای بایننس"""
    rets = deque(maxlen=60)
    prev_close = None
    windows = {}
    for k in klines:
        ts_s = k[0] // 1000
        o, h, l, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
        if prev_close is not None and prev_close > 0:
            rets.append((c - prev_close) / prev_close)
        prev_close = c
        if len(rets) < 30:
            continue
        sig1m = statistics.pstdev(rets)
        if sig1m <= 0:
            continue
        win_ts = (ts_s // 300) * 300
        if win_ts < min_win_ts:
            continue
        m_idx = (ts_s - win_ts) // 60
        windows.setdefault(win_ts, {})[m_idx] = (o, h, l, c, sig1m)

    result = {}
    for win_ts, mins in windows.items():
        if len(mins) < 5:
            continue
        open_p = mins[0][0]
        close_p = mins[4][3]
        t_hard = win_ts + T_CANCEL_SEC
        cancel_up = t_hard
        cancel_dn = t_hard

        for m in range(4):
            o, h, l, c, sig1m = mins[m]
            rem_min = max(1, 5 - m)
            denom = open_p * sig1m * math.sqrt(rem_min)
            if denom <= 0:
                continue
            z_high = (h - open_p) / denom
            z_low = (l - open_p) / denom
            m_end_ts = min(t_hard, win_ts + (m + 1) * 60)
            if cancel_dn == t_hard and z_high >= Z_KILL:
                cancel_dn = m_end_ts
            if cancel_up == t_hard and abs(z_low) >= Z_KILL:
                cancel_up = m_end_ts

        result[win_ts] = {
            "cancel_up": cancel_up,
            "cancel_dn": cancel_dn,
            "binance_win": "UP" if close_p >= open_p else "DOWN",
        }
    return result


def parse_ts(val):
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        return int(val / 1000) if val > 10_000_000_000 else int(val)
    if isinstance(val, str):
        if val.isdigit():
            v = int(val)
            return int(v / 1000) if v > 10_000_000_000 else v
        try:
            return int(datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp())
        except Exception:
            return 0
    return 0


def fetch_poly_candle(win_ts, cancel_up, cancel_dn):
    """گرفتن مارکت و معاملات واقعی هر کندل ۵ دقیقه‌ای از Gamma و Data API v2 پلی‌مارکت"""
    slug = f"btc-updown-5m-{win_ts}"
    ev = http_get_json(f"{GAMMA_URL}?slug={urllib.parse.quote(slug)}")
    if not ev or not isinstance(ev, list):
        return None
    markets = ev[0].get("markets") or []
    if not markets:
        return None
    mkt = markets[0]
    cond_id = mkt.get("conditionId") or mkt.get("condition_id")
    if not cond_id:
        return None

    outcomes = mkt.get("outcomes", [])
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    prices = mkt.get("outcomePrices", [])
    if isinstance(prices, str):
        prices = json.loads(prices)
    tokens = mkt.get("clobTokenIds", [])
    if isinstance(tokens, str):
        tokens = json.loads(tokens)

    token_to_side = {}
    winner = None
    for idx, name in enumerate(outcomes):
        side = "UP" if "up" in str(name).lower() else "DOWN"
        if idx < len(tokens):
            token_to_side[str(tokens[idx])] = side
        if idx < len(prices):
            try:
                if float(prices[idx]) >= 0.99:
                    winner = side
            except Exception:
                pass

    # صفحه‌بندی جدید Data API v2 با cursor
    trades = []
    cursor = None
    for _ in range(15):
        qs = {"condition_id": cond_id, "limit": 500}
        if cursor:
            qs["cursor"] = cursor
        resp = http_get_json(f"{TRADES_V2_URL}?{urllib.parse.urlencode(qs)}")
        if not resp:
            break
        batch = resp.get("data", resp) if isinstance(resp, dict) else resp
        if not isinstance(batch, list) or not batch:
            break
        trades.extend(batch)
        pag = resp.get("pagination") if isinstance(resp, dict) else None
        cursor = pag.get("next_cursor") if isinstance(pag, dict) else None
        if not cursor:
            break

    vol_up_01 = 0.0
    vol_dn_01 = 0.0
    seen = set()

    for t in trades:
        ts = parse_ts(t.get("timestamp") or t.get("match_time") or t.get("created_at"))
        if ts < win_ts - 15 or ts > win_ts + 300:
            continue
        try:
            p = float(t.get("price", 0))
            sz = float(t.get("size", 0))
        except Exception:
            continue
        if sz <= 0:
            continue

        dedup_key = (
            t.get("transaction_hash") or t.get("id") or ts,
            round(p, 4),
            round(sz, 4),
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        tok = str(t.get("asset") or t.get("asset_id") or t.get("token_id") or "")
        side = token_to_side.get(tok)
        if not side:
            out_str = str(t.get("outcome") or "").lower()
            if "up" in out_str:
                side = "UP"
            elif "down" in out_str:
                side = "DOWN"
        if not side:
            continue

        # پرشدن مستقیم روی $0.01 یا معامله مکمل روی $0.99 سمت مقابل
        target_side = None
        if p <= 0.0105:
            target_side = side
        elif p >= 0.9895:
            target_side = "DOWN" if side == "UP" else "UP"

        if target_side == "UP" and ts <= cancel_up:
            vol_up_01 += sz
        elif target_side == "DOWN" and ts <= cancel_dn:
            vol_dn_01 += sz

    return {
        "win_ts": win_ts,
        "winner": winner,
        "vol_up_01": vol_up_01,
        "vol_dn_01": vol_dn_01,
        "n_trades": len(trades),
    }


def poisson_knuth(lam, rng):
    if lam <= 0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


def run_mc(wr, fpd, sims=30000):
    rng = random.Random(42)
    cost = SHARES * PRICE
    win_net = SHARES * (1.0 - PRICE)
    min_bal = 2.0 * cost
    hits, busts = 0, 0
    cal_days = []
    for _ in range(sims):
        b = START_USD
        cd = 0
        hit = bust = False
        while cd < 365:
            dow = cd % 7
            cd += 1
            if SKIP_WEEKEND and dow in (5, 6):
                continue
            dpnl = 0.0
            for _ in range(poisson_knuth(fpd, rng)):
                if b < min_bal:
                    bust = True
                    break
                if dpnl <= -MAX_DAILY_LOSS:
                    break
                if rng.random() < wr:
                    b += win_net
                    dpnl += win_net
                else:
                    b -= cost
                    dpnl -= cost
                if b >= TARGET_USD:
                    hit = True
                    break
                if b < min_bal:
                    bust = True
                    break
            if hit or bust:
                break
        if hit:
            hits += 1
            cal_days.append(cd)
        elif bust:
            busts += 1
    cal_days.sort()
    med = cal_days[len(cal_days) // 2] if cal_days else None
    p25 = cal_days[int(len(cal_days) * 0.25)] if cal_days else None
    p75 = cal_days[int(len(cal_days) * 0.75)] if cal_days else None
    return {
        "hit_pct": round(hits / sims * 100, 1),
        "bust_pct": round(busts / sims * 100, 1),
        "median_days": med,
        "iqr_days": [p25, p75],
    }


def main():
    ir_tz = timezone(timedelta(hours=3, minutes=30))
    now_ts = int(datetime.now(timezone.utc).timestamp())
    end_win = ((now_ts - 900) // 300) * 300
    start_win = end_win - DAYS_HISTORY * 86400

    print(f"[1/3] Downloading {DAYS_HISTORY}d Binance 1m BTCUSDT for Z_KILL={Z_KILL}...")
    klines = fetch_binance_1m("BTCUSDT", DAYS_HISTORY)
    b_map = compute_binance_cancel_times(klines, start_win)

    active_windows = []
    for win_ts in sorted(b_map.keys()):
        if win_ts > end_win:
            continue
        dt_utc = datetime.fromtimestamp(win_ts, tz=timezone.utc)
        dt_ir = dt_utc.astimezone(ir_tz)
        if SKIP_WEEKEND and dt_utc.weekday() in (5, 6):
            continue
        if SKIP_MIN_25 and dt_utc.minute == 25:
            continue
        if SKIP_DEAD_HOURS and dt_ir.hour in DEAD_IR_HOURS:
            continue
        active_windows.append(win_ts)

    print(f"[2/3] Fetching REAL Polymarket Gamma + Data API v2 trades for {len(active_windows)} active candles...")
    poly_results = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {
            ex.submit(
                fetch_poly_candle,
                wt,
                b_map[wt]["cancel_up"],
                b_map[wt]["cancel_dn"],
            ): wt
            for wt in active_windows
        }
        done = 0
        for f in as_completed(futs):
            wt = futs[f]
            res = f.result()
            if res:
                poly_results[wt] = res
            done += 1
            if done % 250 == 0:
                print(f"      Progress: {done}/{len(active_windows)} candles fetched...")

    print(f"[3/3] Evaluating {len(poly_results)} resolved Polymarket candles...\n")
    lines = []
    lines.append(f"=== REAL Polymarket + Binance Hybrid Backtest ({DAYS_HISTORY}d) ===")
    lines.append(
        f"Config: START=${START_USD:.2f} | TARGET=${TARGET_USD:.2f} | SHARES={SHARES} | "
        f"Z_KILL={Z_KILL} | T_CANCEL={T_CANCEL_SEC}s | DAILY_STOP=-${MAX_DAILY_LOSS:.2f} | "
        f"Matched Candles={len(poly_results)}/{len(active_windows)}\n"
    )

    summary = {"matched_candles": len(poly_results), "models": {}}

    for label, min_q in [("Touch (Q>=1)", 1.0), ("Queue_50 (Q>=50)", 50.0), ("Queue_200 (Q>=200)", 200.0)]:
        daily_pnl = {}
        days_set = set()
        fills = wins = stops = 0
        equity = START_USD
        min_eq = START_USD

        for wt in sorted(poly_results.keys()):
            r = poly_results[wt]
            winner = r["winner"] or b_map[wt]["binance_win"]
            day_key = datetime.fromtimestamp(wt, tz=timezone.utc).strftime("%Y-%m-%d")
            days_set.add(day_key)
            if daily_pnl.get(day_key, 0.0) <= -MAX_DAILY_LOSS:
                continue

            for side, vol in (("UP", r["vol_up_01"]), ("DOWN", r["vol_dn_01"])):
                if vol >= min_q:
                    fills += 1
                    won = (side == winner)
                    pnl = SHARES * (1.0 - PRICE) if won else -(SHARES * PRICE)
                    if won:
                        wins += 1
                    prev = daily_pnl.get(day_key, 0.0)
                    daily_pnl[day_key] = prev + pnl
                    if prev > -MAX_DAILY_LOSS and daily_pnl[day_key] <= -MAX_DAILY_LOSS:
                        stops += 1
                    equity += pnl
                    min_eq = min(min_eq, equity)

        n_days = max(1, len(days_set))
        wr = (wins / fills) if fills else 0.0
        fpd = fills / n_days
        mc = run_mc(wr, fpd) if fills > 0 else {"hit_pct": 0, "bust_pct": 0, "median_days": None, "iqr_days": [None, None]}

        lines.append(f"--- {label} ---")
        lines.append(
            f"  Days={n_days} | Fills={fills} ({fpd:.1f}/day) | Wins={wins} | "
            f"WR={wr*100:.2f}% | DailyStops={stops}"
        )
        lines.append(
            f"  Net PnL=${equity - START_USD:+.2f} (End=${equity:.2f}, Min=${min_eq:.2f})"
        )
        lines.append(
            f"  MC (${START_USD:.2f}->${TARGET_USD:.0f}): Hit={mc['hit_pct']}% | "
            f"Bust={mc['bust_pct']}% | Med={mc['median_days']}d (IQR {mc['iqr_days'][0]}-{mc['iqr_days'][1]}d)\n"
        )
        summary["models"][label] = {
            "days": n_days,
            "fills": fills,
            "fills_per_day": round(fpd, 1),
            "wins": wins,
            "win_rate_pct": round(wr * 100, 2),
            "net_pnl": round(equity - START_USD, 2),
            "monte_carlo": mc,
        }

    report = "\n".join(lines)
    print(report)
    with open("backtest_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open("backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
