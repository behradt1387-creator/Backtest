import os
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

SHARES = 5.0
ENTRY_PRICE = 0.01
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "detail_report_6m.txt"
DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def utc_to_iran_1h(h_utc: int) -> str:
    s = (h_utc * 60 + 210) % 1440
    e = (s + 60) % 1440
    return f"{s // 60:02d}:{s % 60:02d}-{e // 60:02d}:{e % 60:02d}"


raw = pd.read_csv(CSV_PATH).drop_duplicates(subset=["ts"], keep="last")
ok = raw[raw["status"] == "OK"].copy().reset_index(drop=True)

f0 = ok["f0_01c"].values == 1
f1 = ok["f1_01c"].values == 1
w = ok["winner_idx"].values
ok["filled"] = (f0 | f1).astype(int)
ok["cost"] = (f0.astype(float) + f1.astype(float)) * (SHARES * ENTRY_PRICE)
ok["payout"] = np.where(f0 & (w == 0), SHARES, 0.0) + np.where(f1 & (w == 1), SHARES, 0.0)
ok["pnl"] = ok["payout"] - ok["cost"]
ok["win"] = (ok["pnl"] > 0).astype(int)

df = ok[ok["filled"] == 1].copy().reset_index(drop=True)

ir_hours, months, weekdays = [], [], []
for ts in df["ts"].values:
    dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    ir_hours.append(utc_to_iran_1h(dt_utc.hour))
    months.append(dt_utc.strftime("%Y-%m"))
    weekdays.append(dt_utc.strftime("%a"))

df["Iran_1h"] = ir_hours
df["Month"] = months
df["Day"] = weekdays

all_months = sorted(df["Month"].unique())
lines = []

# =================== ۱. جدول هر ساعت × هر ماه (مرتب بر اساس تعداد برد) ===================
m_rows = []
for hr, g in df.groupby("Iran_1h"):
    tot_w = int(g["win"].sum())
    tot_n = len(g)
    tot_pnl = float(g["pnl"].sum())
    row = {"Iran_1h": hr, "Wins": tot_w, "WR%": round(tot_w / tot_n * 100, 2), "PnL($)": round(tot_pnl, 1)}
    pos_m = 0
    for mo in all_months:
        gm = g[g["Month"] == mo]
        wm = int(gm["win"].sum())
        pm = float(gm["pnl"].sum())
        if len(gm) > 0 and pm > 0:
            pos_m += 1
        row[mo] = f"{wm} ({pm:+.0f}$)" if len(gm) > 0 else "-"
    row["Green_Mo"] = f"{pos_m}/{len(all_months)}"
    m_rows.append(row)

df_m = pd.DataFrame(m_rows).sort_values(by=["Wins", "PnL($)"], ascending=False)
lines.append("=" * 120)
lines.append("=== ۱. جدول برد و سود ($) هر بازه ۱ ساعته در هر ماه (مرتب‌شده بر اساس بیشترین برد | ۵ سهم روی $0.01) ===")
lines.append("=" * 120)
lines.append(df_m.to_string(index=False))

# =================== ۲. جدول هر ساعت × هر روز هفته (مرتب بر اساس تعداد برد) ===================
d_rows = []
for hr, g in df.groupby("Iran_1h"):
    tot_w = int(g["win"].sum())
    tot_n = len(g)
    tot_pnl = float(g["pnl"].sum())
    row = {"Iran_1h": hr, "Wins": tot_w, "WR%": round(tot_w / tot_n * 100, 2), "PnL($)": round(tot_pnl, 1)}
    for day in DAY_ORDER:
        gd = g[g["Day"] == day]
        wd = int(gd["win"].sum())
        pd_pnl = float(gd["pnl"].sum())
        row[day] = f"{wd} ({pd_pnl:+.0f}$)"
    d_rows.append(row)

df_d = pd.DataFrame(d_rows).sort_values(by=["Wins", "PnL($)"], ascending=False)
lines.append("\n" + "=" * 120)
lines.append("=== ۲. جدول برد و سود ($) هر بازه ۱ ساعته در هر روز هفته (مرتب‌شده بر اساس بیشترین برد) ===")
lines.append("=" * 120)
lines.append(df_d.to_string(index=False))

# =================== ۳. برترین ۴۰ ترکیب دقیق (ساعت + روز هفته) از کل ۱۶۸ حالت ===================
hd_rows = []
for (hr, day), g in df.groupby(["Iran_1h", "Day"]):
    n = len(g)
    wins = int(g["win"].sum())
    pnl = float(g["pnl"].sum())
    cost = float(g["cost"].sum())
    mo_with_win = int((g.groupby("Month")["win"].sum() > 0).sum())
    hd_rows.append({
        "Iran_1h": hr,
        "Day": day,
        "Candles": n,
        "Wins": wins,
        "WR%": round(wins / n * 100, 2),
        "PnL_6m($)": round(pnl, 1),
        "ROI%": round(pnl / cost * 100, 1) if cost > 0 else 0.0,
        "Active_Mo": f"{mo_with_win}/{len(all_months)}",
    })

df_hd = pd.DataFrame(hd_rows).sort_values(by=["Wins", "PnL_6m($)"], ascending=False)
lines.append("\n" + "=" * 100)
lines.append("=== ۳. برترین ۴۰ ترکیب «بازه ۱ ساعته + روز هفته» (مرتب‌شده بر اساس تعداد برد) ===")
lines.append("=" * 100)
lines.append(df_hd.head(40).to_string(index=False))

lines.append("\n" + "=" * 100)
lines.append("=== ۴. ضعیف‌ترین ۱۵ ترکیب «بازه ۱ ساعته + روز هفته» (برای اجتناب) ===")
lines.append("=" * 100)
lines.append(df_hd.tail(15).to_string(index=False))

out = "\n".join(lines)
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(out)
print(out)
