import sys
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

SHARES = 10.0          # حجم معاملاتی (۱۰ سهم روی $0.01)
ENTRY_PRICE = 0.01
TOP_N_PER_DAY = 6      # نمایش تا ۶ ساعت برتر برای هر روز هفته در هر ماه
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "month_day_hours_report.txt"

TZ_IR = timezone(timedelta(hours=3, minutes=30))
DAY_ORDER = ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
DAY_FA = {
    "Sat": "شنبه (Sat)",
    "Sun": "یکشنبه (Sun)",
    "Mon": "دوشنبه (Mon)",
    "Tue": "سه‌شنبه (Tue)",
    "Wed": "چهارشنبه (Wed)",
    "Thu": "پنج‌شنبه (Thu)",
    "Fri": "جمعه (Fri)",
}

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

# تبدیل دقیق به تقویم و ساعت ثابت ایران (مبنا: ساعت شروع هر بلوک 1 ساعته :30 تا :30)
months, days, hours_lbl = [], [], []
for ts in df["ts"].values:
    dt_ir = datetime.fromtimestamp(int(ts), tz=TZ_IR)
    dt_slot = dt_ir - timedelta(minutes=30)
    h = dt_slot.hour
    months.append(dt_slot.strftime("%Y-%m"))
    days.append(dt_slot.strftime("%a"))
    hours_lbl.append(f"{h:02d}:30-{(h + 1) % 24:02d}:30")

df["Month"] = months
df["Day"] = days
df["Iran_1h"] = hours_lbl

all_months = sorted(df["Month"].unique())
lines = []
lines.append("=" * 116)
lines.append(f"📅 گزارش ماه‌به‌ماه و روزبه‌روز بهترین ساعات برد (ساعت و تقویم ایران | {int(SHARES)} سهم روی ${ENTRY_PRICE:.2f})")
lines.append("=" * 116)

# =================== بخش ۱: تفکیک هر ماه -> شنبه تا جمعه -> بهترین ساعت‌ها ===================
for mo in all_months:
    gm = df[df["Month"] == mo]
    mo_wins = int(gm["win"].sum())
    mo_pnl = float(gm["pnl"].sum())
    lines.append(f"\n{'#' * 116}")
    lines.append(f"📆 ماه {mo} | کل کندل‌ها: {len(gm):,} | کل بردها: {mo_wins} | سود کل ۲۴ ساعت ({int(SHARES)} سهم): ${mo_pnl:+.1f}")
    lines.append(f"{'#' * 116}")

    for day in DAY_ORDER:
        gd = gm[gm["Day"] == day]
        if gd.empty:
            continue

        day_wins = int(gd["win"].sum())
        grp = (
            gd.groupby("Iran_1h")
            .agg(Candles=("filled", "sum"), Wins=("win", "sum"), PnL=("pnl", "sum"))
            .reset_index()
            .sort_values(by=["Wins", "PnL", "Iran_1h"], ascending=[False, False, True])
        )
        winners_only = grp[grp["Wins"] > 0]

        if winners_only.empty:
            top_str = "هیچ بردی ثبت نشده"
        else:
            top_rows = winners_only.head(TOP_N_PER_DAY)
            items = [
                f"{r.Iran_1h} [{int(r.Wins)} برد/{int(r.Candles)} | {r.PnL:+.0f}$]"
                for r in top_rows.itertuples(index=False)
            ]
            top_str = " ، ".join(items)
            extra = len(winners_only) - len(top_rows)
            if extra > 0:
                top_str += f" (+{extra} ساعت ۱برده دیگر)"

        lines.append(f"• {DAY_FA[day]:<15} (کل برد روز: {day_wins:2d}) --> {top_str}")

# =================== بخش ۲: ماتریس مقایسه ماه‌به‌ماه برای برترین ترکیب‌های (روز هفته + ساعت) ===================
lines.append("\n" + "=" * 116)
lines.append(f"🏆 جدول پایداری: برترین ۳۰ ترکیب (روز هفته + ساعت ایران) در طول همه ماه‌ها ({int(SHARES)} سهم روی $0.01)")
lines.append("=" * 116)

summary_rows = []
for (day, hr), g in df.groupby(["Day", "Iran_1h"]):
    tot_w = int(g["win"].sum())
    tot_n = len(g)
    tot_pnl = float(g["pnl"].sum())
    row = {
        "Day": day,
        "Iran_1h": hr,
        "Wins": tot_w,
        "WR%": round(tot_w / tot_n * 100.0, 2),
        "PnL($)": round(tot_pnl, 1),
    }
    active_mo = 0
    for mo in all_months:
        g_sub = g[g["Month"] == mo]
        wm = int(g_sub["win"].sum()) if not g_sub.empty else 0
        if wm > 0:
            active_mo += 1
        row[mo] = f"{wm}w" if not g_sub.empty else "-"
    row["Active_Mo"] = f"{active_mo}/{len(all_months)}"
    summary_rows.append(row)

df_sum = pd.DataFrame(summary_rows).sort_values(by=["Wins", "PnL($)"], ascending=False)
lines.append(df_sum.head(30).to_string(index=False))

# =================== بخش ۳: برترین ۳ ساعت هر روز هفته در کل ۶ ماه (جمع کل) ===================
lines.append("\n" + "=" * 116)
lines.append(f"📌 خلاصه کل ۶ ماه: ۳ ساعت برتر هر روز هفته بر اساس بیشترین برد ({int(SHARES)} سهم)")
lines.append("=" * 116)

for day in DAY_ORDER:
    gd = df[df["Day"] == day]
    grp = (
        gd.groupby("Iran_1h")
        .agg(Candles=("filled", "sum"), Wins=("win", "sum"), PnL=("pnl", "sum"))
        .reset_index()
        .sort_values(by=["Wins", "PnL"], ascending=[False, False])
        .head(5)
    )
    items = [
        f"{r.Iran_1h} ({int(r.Wins)} برد | {r.Wins/r.Candles*100:.2f}% | {r.PnL:+.0f}$)"
        for r in grp.itertuples(index=False)
    ]
    lines.append(f"• {DAY_FA[day]:<15}: " + " | ".join(items))

report_text = "\n".join(lines)
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(report_text)

print(report_text)
