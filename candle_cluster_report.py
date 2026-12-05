import sys
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

SHARES = 10.0
ENTRY_PRICE = 0.01
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/poly_6m_full_raw.csv"
OUT_TXT = "candle_cluster_report.txt"

TZ_IR = timezone(timedelta(hours=3, minutes=30))

# ۴ بازه برتر ۹۶ کندلی (ساعت ثابت ایران)
BEST_SLOTS = [
    ("1) بامداد  00:30-02:30", 30, 150),
    ("2) نیمه‌شب 03:30-05:30", 210, 330),
    ("3) صبح    07:30-09:30", 450, 570),
    ("4) عصر    15:30-17:30", 930, 1050),
]


def mc_chisq_pvalue(obs: np.ndarray, counts: np.ndarray, n_sim: int = 10000, seed: int = 42):
    """آزمون دقیق مونت‌کارلو برای تشخیص یکنواختی (پراکندگی) در برابر تراکم روی کندل‌های خاص"""
    tot_w = int(obs.sum())
    tot_n = float(counts.sum())
    if tot_w == 0 or tot_n == 0:
        return 0.0, 1.0
    probs = counts / tot_n
    exp = tot_w * probs
    valid = exp > 0
    chi2_obs = float(np.sum((obs[valid] - exp[valid]) ** 2 / exp[valid]))

    rng = np.random.default_rng(seed)
    sims = rng.multinomial(tot_w, probs, size=n_sim)
    chi2_sims = np.sum((sims[:, valid] - exp[valid]) ** 2 / exp[valid], axis=1)
    p_val = float(np.mean(chi2_sims >= chi2_obs))
    return chi2_obs, p_val


def verdict_uniformity(p_val: float) -> str:
    if p_val < 0.01:
        return "🔥 تراکم معنادار قوی (غیرتصادفی)"
    if p_val < 0.05:
        return "⚠️ احتمال تراکم نسبی (نیازمند احتیاط)"
    return "✅ کاملاً پراکنده و یکنواخت (بدون کندل جادویی)"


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

df = ok[ok["filled"] == 1].copy().sort_values("ts").reset_index(drop=True)

ir_date, ir_mod, utc_min, ir_min = [], [], [], []
for ts in df["ts"].values:
    dt_utc = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    dt_ir = dt_utc.astimezone(TZ_IR)
    ir_date.append(dt_ir.strftime("%Y-%m-%d"))
    ir_mod.append(dt_ir.hour * 60 + dt_ir.minute)
    utc_min.append(dt_utc.minute)
    ir_min.append(dt_ir.minute)

df["ir_date"] = ir_date
df["ir_mod"] = ir_mod
df["utc_min"] = utc_min
df["ir_min"] = ir_min

# برچسب‌گذاری ۴ بازه برتر
slot_name = [""] * len(df)
in_best4 = np.zeros(len(df), dtype=bool)
for name, m_start, m_end in BEST_SLOTS:
    mask = (df["ir_mod"] >= m_start) & (df["ir_mod"] < m_end)
    in_best4 |= mask.values
    for idx in np.where(mask.values)[0]:
        slot_name[idx] = name

df["slot_name"] = slot_name
df["in_best4"] = in_best4
df_b4 = df[df["in_best4"]].copy().reset_index(drop=True)

lines = []
lines.append("=" * 116)
lines.append("🔬 گزارش تحلیل تراکم و پراکندگی بردها روی کندل‌های ۵ دقیقه‌ای (دیتای خام ۶ ماه | ۱۰ سهم روی $0.01)")
lines.append("=" * 116)

# =================== بخش ۱: توزیع برد روی ۱۲ کندل داخل هر ساعت (کل ۲۴ ساعت در برابر ۴ بازه برتر) ===================
lines.append("\n=== ۱. آیا بردها روی دقیقه خاصی از ساعت (مثل :00 یا :30 یا :55) متراکم هستند؟ ===")
rows_12 = []
obs_all, cnt_all = [], []
obs_b4, cnt_b4 = [], []
for m_utc in range(0, 60, 5):
    m_ir = (m_utc + 30) % 60
    g_all = df[df["utc_min"] == m_utc]
    g_b4 = df_b4[df_b4["utc_min"] == m_utc]
    wa, na = int(g_all["win"].sum()), len(g_all)
    wb, nb = int(g_b4["win"].sum()), len(g_b4)
    obs_all.append(wa); cnt_all.append(na)
    obs_b4.append(wb); cnt_b4.append(nb)
    rows_12.append({
        "Iran_Min": f":{m_ir:02d}",
        "UTC_Min": f":{m_utc:02d}",
        "All24h_W/N": f"{wa:2d}/{na}",
        "All24h_WR%": round(wa / max(1, na) * 100.0, 2),
        "Best4_W/N": f"{wb:2d}/{nb}",
        "Best4_WR%": round(wb / max(1, nb) * 100.0, 2),
        "Best4_PnL($)": round(float(g_b4["pnl"].sum()), 1),
    })

chi_all, p_all = mc_chisq_pvalue(np.array(obs_all), np.array(cnt_all))
chi_b4, p_b4 = mc_chisq_pvalue(np.array(obs_b4), np.array(cnt_b4))
lines.append(pd.DataFrame(rows_12).to_string(index=False))
lines.append(f"• آزمون یکنواختی کل ۲۴ ساعت  : Chi2 = {chi_all:5.2f} | p-value = {p_all:.4f} --> {verdict_uniformity(p_all)}")
lines.append(f"• آزمون یکنواختی ۴ بازه برتر: Chi2 = {chi_b4:5.2f} | p-value = {p_b4:.4f} --> {verdict_uniformity(p_b4)}")

# =================== بخش ۲: تفکیک تک‌تک ۲۴ کندل داخل هرکدام از ۴ بازه برتر ===================
lines.append("\n=== ۲. بررسی ۲۴ کندل داخلی هر بازه ۲ ساعته (کدام کندل‌ها بیشترین و کمترین برد را داشته‌اند؟) ===")
for name, m_start, m_end in BEST_SLOTS:
    sub = df[df["slot_name"] == name]
    obs_24, cnt_24, lbls_24 = [], [], []
    detail = []
    for k in range(24):
        m_val = m_start + k * 5
        g = sub[sub["ir_mod"] == m_val]
        wk, nk = int(g["win"].sum()), len(g)
        lbl = f"{m_val // 60:02d}:{m_val % 60:02d}"
        obs_24.append(wk); cnt_24.append(nk); lbls_24.append(lbl)
        detail.append((lbl, wk, nk, wk / max(1, nk) * 100.0))

    obs_arr = np.array(obs_24)
    cnt_arr = np.array(cnt_24)
    chi2_s, p_s = mc_chisq_pvalue(obs_arr, cnt_arr)
    top5 = sorted(detail, key=lambda x: (x[1], x[3]), reverse=True)[:5]
    bot3 = sorted(detail, key=lambda x: (x[1], x[3]))[:3]
    top6_share = sum(x[1] for x in sorted(detail, key=lambda x: x[1], reverse=True)[:6]) / max(1, obs_arr.sum()) * 100.0

    lines.append(f"\n• {name} | کل برد: {int(obs_arr.sum())} | میانگین هر کندل: {obs_arr.mean():.2f} (حداقل {obs_arr.min()} / حداکثر {obs_arr.max()})")
    lines.append(f"  آزمون یکنواختی ۲۴ کندل: Chi2 = {chi2_s:5.2f} | p-value = {p_s:.4f} --> {verdict_uniformity(p_s)}")
    lines.append(f"  سهم ۶ کندل برتر (۲۵٪ بالای بازه) از کل بردها: {top6_share:.1f}% (اگر کاملاً یکنواخت بود ~35-42% می‌شد)")
    lines.append("  پربردترین ۵ کندل: " + " ، ".join(f"{x[0]} ({x[1]} برد/{x[2]} | {x[3]:.2f}%)" for x in top5))
    lines.append("  کم‌بردترین ۳ کندل: " + " ، ".join(f"{x[0]} ({x[1]} برد/{x[2]} | {x[3]:.2f}%)" for x in bot3))
    # نمایش خطی برد هر ۲۴ کندل به ترتیب زمان
    seq_str = " ".join(f"{lbls_24[i]}:{obs_24[i]}" for i in range(24))
    lines.append(f"  توزیع زمانی ۲۴ کندل: {seq_str}")

# =================== بخش ۳: تراکم زمانی (آیا بردها خوشه‌ای/پشت‌سرهم می‌افتند یا مستقل و پراکنده؟) ===================
lines.append("\n" + "=" * 116)
lines.append("=== ۳. تست خوشه‌ای بودن زمانی (Burstiness): آیا بردها روی روزهای خاص جمع می‌شوند یا مستقل هستند؟ ===")
lines.append("   [شاخص پراکندگی Var/Mean ≈ 1.0 یعنی مستقل و تصادفی | بالای 1.2 یعنی خوشه‌ای و متمرکز در روزهای پرنوسان]")
lines.append("=" * 116)

burst_rows = []
for name, _, _ in BEST_SLOTS:
    sub = df[df["slot_name"] == name]
    daily = sub.groupby("ir_date").agg(n=("filled", "sum"), w=("win", "sum"))
    daily = daily[daily["n"] >= 20]  # فقط روزهایی که حداقل ۲۰ کندل از ۲۴ کندل سالم بوده
    w_arr = daily["w"].values
    mu = float(np.mean(w_arr))
    var = float(np.var(w_arr, ddof=1))
    disp = var / mu if mu > 0 else 0.0
    p0_act = float(np.mean(w_arr == 0) * 100.0)
    p1_act = float(np.mean(w_arr == 1) * 100.0)
    p2_act = float(np.mean(w_arr >= 2) * 100.0)
    p2_pois = float((1.0 - (1.0 + mu) * np.exp(-mu)) * 100.0)

    # چند درصد بردها حداکثر تا ۱۵ دقیقه (۳ کندل) بعد از برد قبلی در همان بازه رخ داده‌اند؟
    win_ts = np.sort(sub[sub["win"] == 1]["ts"].values)
    gaps_min = np.diff(win_ts) / 60.0 if len(win_ts) > 1 else np.array([])
    within_15m = int(np.sum(gaps_min <= 15.0))
    within_60m = int(np.sum(gaps_min <= 60.0))

    burst_rows.append({
        "Slot": name,
        "Full_Days": len(daily),
        "Mean_W/Day": round(mu, 3),
        "Var/Mean": round(disp, 2),
        "0w_Day%": round(p0_act, 1),
        "1w_Day%": round(p1_act, 1),
        "2+w_Act%": round(p2_act, 1),
        "2+w_Random%": round(p2_pois, 1),
        "Gap<=15m": f"{within_15m} بار",
        "Gap<=60m": f"{within_60m} بار",
    })
lines.append(pd.DataFrame(burst_rows).to_string(index=False))

# =================== بخش ۴: آمار واقعی روزبه‌روز برنامه ۹۶ کندلی (۱۰ سهم) در کل ۶ ماه ===================
lines.append("\n" + "=" * 116)
lines.append("=== ۴. کارنامه واقعی روزبه‌روز برنامه ۹۶ کندلی (۴ بازه برتر | ۱۰ سهم) در تقویم ۶ ماه گذشته ===")
lines.append("=" * 116)

d96 = df_b4.groupby("ir_date").agg(
    candles=("filled", "sum"),
    wins=("win", "sum"),
    cost=("cost", "sum"),
    pnl=("pnl", "sum"),
).reset_index()
d96 = d96[d96["candles"] >= 80].sort_values("ir_date").reset_index(drop=True)

w_d = d96["wins"].values
pnl_d = d96["pnl"].values
n_days = len(d96)
green_days = int(np.sum(pnl_d > 0))
red_days = int(np.sum(pnl_d <= 0))
mu_d = float(np.mean(w_d))
var_d = float(np.var(w_d, ddof=1))
disp_d = var_d / mu_d if mu_d > 0 else 0.0
pois_green = (1.0 - np.exp(-mu_d)) * 100.0

# محاسبه طولانی‌ترین زنجیره روزهای قرمز و سبز + حداکثر افت سرمایه (Max Drawdown)
max_red_streak = cur_red = 0
max_green_streak = cur_green = 0
for p in pnl_d:
    if p <= 0:
        cur_red += 1
        cur_green = 0
        max_red_streak = max(max_red_streak, cur_red)
    else:
        cur_green += 1
        cur_red = 0
        max_green_streak = max(max_green_streak, cur_green)

cum_pnl = np.cumsum(pnl_d)
peak = np.maximum.accumulate(np.insert(cum_pnl, 0, 0.0))[1:]
mdd = float(np.max(peak - cum_pnl))

lines.append(f"• تعداد روزهای کامل (حداقل ۸۰ از ۹۶ کندل سالم): {n_days} روز")
lines.append(f"• روزهای سبز واقعی: {green_days} روز ({green_days/n_days*100:.1f}%) | پیش‌بینی تئوری مستقل: {pois_green:.1f}%")
lines.append(f"• روزهای قرمز واقعی (۰ برد): {red_days} روز ({red_days/n_days*100:.1f}%)")
lines.append(f"• توزیع برد روزانه: 0 برد: {int(np.sum(w_d==0))} روز | 1 برد: {int(np.sum(w_d==1))} روز | 2 برد: {int(np.sum(w_d==2))} روز | 3 برد: {int(np.sum(w_d==3))} روز | 4+ برد: {int(np.sum(w_d>=4))} روز")
lines.append(f"• شاخص خوشه‌ای روزانه (Var/Mean): {disp_d:.2f} (1.00 = مستقل | >1.20 = خوشه‌ای)")
lines.append(f"• بیشترین روزهای قرمزِ پشت‌سرهم: {max_red_streak} روز | بیشترین روزهای سبزِ پشت‌سرهم: {max_green_streak} روز")
lines.append(f"• حداکثر افت سرمایه (Max Drawdown با ۱۰ سهم): -${mdd:.1f} | سود کل همین روزهای کامل: ${float(pnl_d.sum()):+.1f}")

out = "\n".join(lines)
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write(out)
print(out)
