import sys
import json
import time
import random
import asyncio
import argparse
import aiohttp
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

GAMMA_URL = "https://gamma-api.polymarket.com/events"
TRADES_V2_URL = "https://data-api.polymarket.com/v2/trades"
TZ_IR = timezone(timedelta(hours=3, minutes=30))

# ۴ بازه اصلی به وقت ایران: (نام، دقیقه شروع، دقیقه پایان)
SLOTS = [
    ("00:30-02:30", 30, 150),
    ("03:30-05:30", 210, 330),
    ("07:30-09:30", 450, 570),
    ("15:30-17:30", 930, 1050),
]

CONCURRENCY = 10
MAX_PAGES = 10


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


async def fetch_candle(session: aiohttp.ClientSession, day_lbl: str, slot_lbl: str, dt_ir: datetime):
    ts = int(dt_ir.timestamp())
    slug = f"btc-updown-5m-{ts}"
    ev = await fetch_json(session, GAMMA_URL, {"slug": slug}, retries=3)
    if not isinstance(ev, list) or not ev or not ev[0].get("markets"):
        return {"day": day_lbl, "slot": slot_lbl, "time_ir": dt_ir.strftime("%H:%M"), "ts": ts, "status": "MISSING"}

    m = ev[0]["markets"][0]
    if not m.get("closed", False):
        return {"day": day_lbl, "slot": slot_lbl, "time_ir": dt_ir.strftime("%H:%M"), "ts": ts, "status": "OPEN"}

    cid = m.get("conditionId")
    t_ids = safe_json_list(m.get("clobTokenIds"))
    outs = safe_json_list(m.get("outcomes"))
    prices = safe_json_list(m.get("outcomePrices"))
    if not cid or len(t_ids) != 2 or len(prices) != 2 or len(outs) != 2:
        return {"day": day_lbl, "slot": slot_lbl, "time_ir": dt_ir.strftime("%H:%M"), "ts": ts, "status": "BAD_META"}

    up_idx = 0 if str(outs[0]).upper() in ("UP", "YES") else 1
    dn_idx = 1 - up_idx
    up_tid = str(t_ids[up_idx])
    dn_tid = str(t_ids[dn_idx])

    p_up_f, p_dn_f = float(prices[up_idx]), float(prices[dn_idx])
    if p_up_f > 0.9:
        winner = "UP"
    elif p_dn_f > 0.9:
        winner = "DOWN"
    else:
        return {"day": day_lbl, "slot": slot_lbl, "time_ir": dt_ir.strftime("%H:%M"), "ts": ts, "status": "UNRESOLVED"}

    async def pull(taker_only: str):
        pts = []
        cursor = None
        for _ in range(MAX_PAGES):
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
                if t_ts > 0 and (t_ts < ts - 2 or t_ts > ts + 306):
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
                sec = max(0, min(300, t_ts - ts)) if t_ts > 0 else 0
                pts.append((sec, min(0.999, max(0.001, up_p)), sz))

            pag = js.get("pagination", {}) if isinstance(js, dict) else {}
            cursor = pag.get("next_cursor")
            if not cursor or not pag.get("has_more"):
                break
        return pts

    pts = await pull("true")
    if not pts:
        pts = [(s, up_p, sz / 2.0) for s, up_p, sz in await pull("false")]

    if not pts:
        return {"day": day_lbl, "slot": slot_lbl, "time_ir": dt_ir.strftime("%H:%M"), "ts": ts, "status": "NO_TRADES"}

    pts.sort(key=lambda x: x[0])
    win_prices = [up_p if winner == "UP" else (1.0 - up_p) for _, up_p, _ in pts]
    lose_prices = [(1.0 - up_p) if winner == "UP" else up_p for _, up_p, _ in pts]
    secs = [s for s, _, _ in pts]
    sizes = [sz for _, _, sz in pts]

    min_win_p = min(win_prices)
    vol_win_1c = sum(sz for wp, sz in zip(win_prices, sizes) if wp <= 0.0105)
    cnt_win_1c = sum(1 for wp in win_prices if wp <= 0.0105)
    vol_win_2c = sum(sz for wp, sz in zip(win_prices, sizes) if wp <= 0.0205)
    vol_lose_1c = sum(sz for lp, sz in zip(lose_prices, sizes) if lp <= 0.0105)

    first_sec_1c = next((s for s, wp in zip(secs, win_prices) if wp <= 0.0105), -1)
    is_win_1c = 1 if (min_win_p <= 0.0105 and vol_win_1c >= 1.0) else 0
    is_near_2c = 1 if (is_win_1c == 0 and min_win_p <= 0.0205 and vol_win_2c >= 5.0) else 0

    return {
        "day": day_lbl,
        "slot": slot_lbl,
        "time_ir": dt_ir.strftime("%H:%M"),
        "time_utc": dt_ir.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "ts": ts,
        "slug": slug,
        "status": "OK",
        "winner": winner,
        "trades": len(pts),
        "min_win_p": round(min_win_p, 3),
        "is_win_1c": is_win_1c,
        "is_near_2c": is_near_2c,
        "vol_win_1c": round(vol_win_1c, 1),
        "cnt_win_1c": cnt_win_1c,
        "first_sec_1c": first_sec_1c,
        "vol_lose_1c": round(vol_lose_1c, 1),
    }


def queue_diagnosis(vol: float) -> str:
    if vol < 50:
        return "حجم خیلی کم (<50 سهم) -> احتمال زیاد خطای صف"
    if vol < 250:
        return "حجم متوسط (50-250 سهم) -> وابسته به زود کاشتن سفارش"
    return "حجم بالا (>=250 سهم) -> با کاشت زودهنگام باید پر می‌شد"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", type=str, default="2026-12-05,2026-12-06", help="تاریخ‌های میلادی به وقت ایران (جداشده با ویرگول)")
    parser.add_argument("--out", type=str, default="weekend_4slots_report.txt")
    args = parser.parse_args()

    day_names = {5: "شنبه (Sat)", 6: "یکشنبه (Sun)", 0: "دوشنبه (Mon)", 1: "سه‌شنبه (Tue)", 2: "چهارشنبه (Wed)", 3: "پنج‌شنبه (Thu)", 4: "جمعه (Fri)"}
    jobs = []
    for d_str in [x.strip() for x in args.dates.split(",") if x.strip()]:
        y, m, d = [int(p) for p in d_str.split("-")]
        base_dt = datetime(y, m, d, 0, 0, tzinfo=TZ_IR)
        day_lbl = f"{d_str} | {day_names[base_dt.weekday()]}"
        for slot_lbl, m_start, m_end in SLOTS:
            for mm in range(m_start, m_end, 5):
                jobs.append((day_lbl, slot_lbl, base_dt + timedelta(minutes=mm)))

    print(f"در حال بررسی {len(jobs)} کندل در ۴ بازه اصلی...", flush=True)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 4, ssl=False)
    sem = asyncio.Semaphore(CONCURRENCY)

    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "Mozilla/5.0"}) as session:
        async def run_one(j):
            async with sem:
                return await fetch_candle(session, *j)

        results = await asyncio.gather(*(run_one(j) for j in jobs))

    df = pd.DataFrame(results).sort_values("ts").reset_index(drop=True)
    ok = df[df["status"] == "OK"].copy()

    lines = []
    lines.append("=" * 116)
    lines.append(f"🔎 گزارش دقیق بردهای $0.01 در ۴ بازه اصلی ({args.dates} — به وقت ایران)")
    lines.append(f"   کل کندل‌های بررسی‌شده: {len(df)} | سالم: {len(ok)} | کل بردهای $0.01: {int(ok['is_win_1c'].sum())} | کل لمس‌های $0.02: {int(ok['is_near_2c'].sum())}")
    lines.append("=" * 116)

    # جدول ۱: خلاصه بازه‌به‌بازه
    sum_rows = []
    for (day_lbl, slot_lbl), g in ok.groupby(["day", "slot"], sort=False):
        n = len(g)
        w1 = int(g["is_win_1c"].sum())
        w2 = int(g["is_near_2c"].sum())
        # سود/ضرر خالص ۵ سهمی در این بازه (فرض نفر اول صف)
        pnl_5sh = w1 * 4.90 - (n - w1) * 0.05
        sum_rows.append({
            "Day (Iran)": day_lbl,
            "Slot (Iran)": slot_lbl,
            "Candles": n,
            "Wins_$0.01": w1,
            "Near_$0.02": w2,
            "WR%": round(w1 / max(1, n) * 100.0, 2),
            "PnL_5sh(Ideal)": f"${pnl_5sh:+.2f}",
        })
    lines.append("\n=== ۱. خلاصه عملکرد هر بازه (شنبه و یکشنبه) ===")
    lines.append(pd.DataFrame(sum_rows).to_string(index=False))

    # جدول ۲: لیست دقیق تمام بردهای $0.01 برای تشخیص خطای صف
    wins_df = ok[ok["is_win_1c"] == 1].copy()
    lines.append("\n=== ۲. لیست دقیق کندل‌های برنده $0.01 (تشخیص خطای صف vs نبودن برد) ===")
    if wins_df.empty:
        lines.append("❌ هیچ برد $0.01 در کل ۴ بازه شنبه و یکشنبه رخ نداده است! پس باختت خطای صف نبوده، واقعاً بردی وجود نداشته.")
    else:
        w_rows = []
        for _, r in wins_df.iterrows():
            sec = int(r["first_sec_1c"])
            w_rows.append({
                "Day": r["day"],
                "Slot": r["slot"],
                "Candle_IR": r["time_ir"],
                "Winner": r["winner"],
                "FirstFill": f"{sec//60}:{sec%60:02d}",
                "Vol@$0.01(sh)": r["vol_win_1c"],
                "Trades@$0.01": int(r["cnt_win_1c"]),
                "Queue_Diagnosis": queue_diagnosis(float(r["vol_win_1c"])),
            })
        lines.append(pd.DataFrame(w_rows).to_string(index=False))

    # جدول ۳: کندل‌های لب‌مرز ($0.02 که به $0.01 نرسیدند)
    near_df = ok[ok["is_near_2c"] == 1].copy()
    lines.append("\n=== ۳. کندل‌های لب‌مرز (سمت برنده تا $0.02 پایین آمد ولی $0.01 نخورد) ===")
    if near_df.empty:
        lines.append("موردی ثبت نشد.")
    else:
        n_rows = [
            {
                "Day": r["day"],
                "Slot": r["slot"],
                "Candle_IR": r["time_ir"],
                "Winner": r["winner"],
                "MinWinPrice": f"${r['min_win_p']:.3f}",
            }
            for _, r in near_df.iterrows()
        ]
        lines.append(pd.DataFrame(n_rows).to_string(index=False))

    out = "\n".join(lines)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
