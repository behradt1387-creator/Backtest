#!/usr/bin/env python3
"""
Fast Offline Re-Analyzer for Existing 18-Shard Artifacts (Zero API Calls)
Auto-detects Phase 1.5 (18 shards, B0..B5, multi-asset, autopsy) OR Phase 1 (S0..S7).
Rescales to 5-share native sizing ($0.05/side), evaluates 5 causal meta-strategies
(M1..M5), prints Post-TWAP Autopsy & per-asset tables, and runs 5,000-path Monte Carlo.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import statistics
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

AUTOPSY_TIME_BINS = [
    "000-060s", "060-120s", "120-180s", "180-240s",
    "240-260s", "260-280s", "280-290s", "290-305s",
]
AUTOPSY_BPS_BINS = [
    "<=05bps", "05-12bps", "12-20bps", "20-35bps", "35-60bps", ">60bps",
]


def compute_metrics(
    events: List[Tuple[int, int, int, float, float]],
    months_span: float,
    base_stake: float,
) -> Dict[str, Any]:
    fills = sum(e[1] for e in events)
    wins = sum(e[2] for e in events)
    pnl = sum(e[3] for e in events)
    staked = sum(e[4] for e in events)

    wr = (wins / fills * 100.0) if fills else 0.0
    roi = (pnl / staked * 100.0) if staked else 0.0
    mo_pnl = (pnl / months_span) if months_span > 1e-6 else 0.0

    per_fill: List[float] = []
    for _ts, f, w, _p, stk in events:
        if f <= 0:
            continue
        u = stk / f
        for _ in range(f - w):
            per_fill.append(-u)
        for _ in range(w):
            per_fill.append(u * 99.0)

    eq = peak = mdd = 0.0
    cur_s = max_s = 0
    for x in per_fill:
        eq += x
        if eq > peak:
            peak = eq
        if (peak - eq) > mdd:
            mdd = peak - eq
        if x < 0:
            cur_s += 1
            if cur_s > max_s:
                max_s = cur_s
        else:
            cur_s = 0

    n = len(per_fill)
    if n >= 2:
        sd = statistics.stdev(per_fill)
        t_stat = (statistics.fmean(per_fill) / (sd / math.sqrt(n))) if sd > 0 else 0.0
    else:
        t_stat = 0.0

    p_est = (wins / fills) if fills else 0.0
    kelly = max(0.0, p_est - (1.0 - p_est) / 99.0)
    sh_1k = round((base_stake / 0.01) * (1000.0 / mo_pnl), 1) if mo_pnl > 0 else None

    return {
        "fills": fills,
        "wins": wins,
        "wr_pct": round(wr, 3),
        "roi_pct": round(roi, 2),
        "total_pnl": round(pnl, 2),
        "mo_pnl": round(mo_pnl, 2),
        "mdd": round(mdd, 2),
        "max_ls": max_s,
        "t_stat": round(t_stat, 2),
        "kelly_pct": round(kelly * 100.0, 3),
        "sh_for_1k": sh_1k,
        "_per_fill": per_fill,
    }


def run_mc(
    per_fill: List[float],
    fills_per_mo: float,
    bankrolls: List[float],
    targets: List[float],
    paths: int = 5000,
    horizon_mo: int = 6,
    seed: int = 77,
) -> Dict[str, Any]:
    if len(per_fill) < 5 or fills_per_mo <= 0:
        return {"skipped": True}
    rng = random.Random(seed)
    n_pool = len(per_fill)
    steps = max(1, int(round(fills_per_mo * horizon_mo)))
    res: Dict[str, Any] = {"fills_per_mo": round(fills_per_mo, 1), "bankrolls": {}}

    for b0 in bankrolls:
        ruin = prof = 0
        finals: List[float] = []
        hits = {t: 0 for t in targets}
        hit_m: Dict[float, List[float]] = {t: [] for t in targets}
        for _ in range(paths):
            eq = b0
            ruined = False
            hf = {t: (eq >= t) for t in targets}
            for t in targets:
                if hf[t]:
                    hits[t] += 1
                    hit_m[t].append(0.0)
            for si in range(1, steps + 1):
                eq += per_fill[rng.randrange(n_pool)]
                if eq <= 0.0:
                    eq = 0.0
                    ruined = True
                    break
                for t in targets:
                    if not hf[t] and eq >= t:
                        hf[t] = True
                        hits[t] += 1
                        hit_m[t].append(si / fills_per_mo)
            ruin += int(ruined)
            prof += int(eq > b0)
            finals.append(eq)

        finals.sort()
        res["bankrolls"][str(int(b0))] = {
            "ruin_pct": round(ruin / paths * 100.0, 2),
            "prof_pct": round(prof / paths * 100.0, 2),
            "p5": round(finals[int(0.05 * paths)], 2),
            "med": round(finals[int(0.50 * paths)], 2),
            "p95": round(finals[int(0.95 * paths)], 2),
            "targets": {
                str(int(t)): {
                    "prob": round(hits[t] / paths * 100.0, 1),
                    "med_m": round(statistics.median(hit_m[t]), 1) if hit_m[t] else None,
                }
                for t in targets
            },
        }
    return res


def extract_ev(
    strat_map: Dict[str, Any],
    strat: str,
    orig_base: float,
    new_base: float,
    lat_idx: int = 1,
    hq: bool = False,
) -> Tuple[int, int, float, float]:
    payload = strat_map.get(strat)
    if not payload:
        return 0, 0, 0.0, 0.0
    orig_stake = float(payload[0])
    arr = payload[lat_idx]  # 1 -> +2s, 2 -> +3s
    f = int(arr[3] if hq else arr[0])
    w = int(arr[4] if hq else arr[1])
    if f <= 0:
        return 0, 0, 0.0, 0.0
    mult = (orig_stake / orig_base) if orig_base > 0 else 1.0
    st = new_base * mult
    pnl = st * (w * 99.0 - (f - w))
    return f, w, pnl, st * f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--shares", type=float, default=5.0)
    ap.add_argument("--twap-date", type=str, default="2026-08-14")
    ap.add_argument("--out-txt", type=str, default="fast_5share_report.txt")
    ap.add_argument("--out-json", type=str, default="fast_5share_report.json")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    files = sorted(list(in_dir.rglob("*.json.gz")) + list(in_dir.rglob("*.json")))
    if not files:
        raise FileNotFoundError(f"No shard files found in {in_dir}")

    records: List[Any] = []
    autopsy_time: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_bps: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    autopsy_grid: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    shards_ok = 0
    expected_shards = 0
    shard_indices: List[int] = []
    resolved_total = 0
    resolved_post = 0
    assets_seen: List[str] = []
    meta_sample: Dict[str, Any] = {}
    detected_strats_set = set()

    for sf in files:
        opener = gzip.open if str(sf).endswith(".gz") else open
        with opener(sf, "rt", encoding="utf-8") as f:
            d = json.load(f)
        if "filled_records" not in d or "meta" not in d:
            continue
        m = d["meta"]
        meta_sample = m
        shards_ok += 1
        expected_shards = max(expected_shards, int(m.get("total_shards", 0)))
        shard_indices.append(int(m.get("shard_index", -1)))
        resolved_total += int(m.get("markets_resolved", 0))
        resolved_post += int(m.get("markets_resolved_post_twap", 0))
        for a in m.get("assets") or []:
            if a not in assets_seen:
                assets_seen.append(a)

        for k, pair in (d.get("autopsy_time_post") or {}).items():
            autopsy_time[k][0] += pair[0]
            autopsy_time[k][1] += pair[1]
        for k, pair in (d.get("autopsy_bps_post") or {}).items():
            autopsy_bps[k][0] += pair[0]
            autopsy_bps[k][1] += pair[1]
        for k, pair in (d.get("autopsy_grid_post") or {}).items():
            autopsy_grid[k][0] += pair[0]
            autopsy_grid[k][1] += pair[1]

        recs = d.get("filled_records") or []
        for r in recs[:200]:
            detected_strats_set.update((r[2] or {}).keys())
        records.extend(recs)

    if not records:
        raise RuntimeError(f"Loaded {shards_ok} shard files from {in_dir}, but filled_records is empty.")

    # Auto-detect strategy schema (v2 B0..B5 vs v1 S0..S7)
    is_v2 = "B0_Raw_Baseline" in detected_strats_set
    if is_v2:
        base_strats = [
            "B0_Raw_Baseline",
            "B1_Surgical_DeadLock_Cancel",
            "B2_TWAP_LockIn_Aggressive",
            "B3_TapeDivergence_Sniper",
            "B4_Asymmetric_Blowout_Guard",
            "B5_Dynamic_Cancel_ReEntry",
        ]
        baseline_name = "B0_Raw_Baseline"
        shield1_name = "B1_Surgical_DeadLock_Cancel"
        shield2_name = "B2_TWAP_LockIn_Aggressive"
    else:
        base_strats = sorted(detected_strats_set)
        baseline_name = "S0_Raw_Baseline"
        shield1_name = "S2_LiveBS_FairValue_Shield"
        shield2_name = "S7_TWAP_Mispricing_Shield"

    records.sort(key=lambda r: (r[0], r[1]))
    orig_base = float(meta_sample["base_stake"])
    new_base = round(args.shares * 0.01, 6)

    start_dt = datetime.strptime(meta_sample["start_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(meta_sample["end_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    twap_dt = datetime.strptime(meta_sample.get("twap_date", args.twap_date), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    twap_ts = int(twap_dt.timestamp())

    days_total = int(meta_sample["days_total"])
    split_ts = int((start_dt + timedelta(days=days_total // 2)).timestamp())
    post_days = max(1, (end_dt - max(start_dt, twap_dt)).days)
    post_split_ts = int((max(start_dt, twap_dt) + timedelta(days=post_days // 2)).timestamp())

    mo_full = days_total / 30.0
    mo_post = post_days / 30.0
    mo_post_half = (post_days / 2.0) / 30.0

    # 1. Rescale all base strategies (+2s Touch, +2s HQ, +3s Touch)
    streams: Dict[str, List[Tuple[int, int, int, float, float]]] = defaultdict(list)
    streams_hq: Dict[str, List[Tuple[int, int, int, float, float]]] = defaultdict(list)
    streams_3s: Dict[str, List[Tuple[int, int, int, float, float]]] = defaultdict(list)
    per_asset_post: Dict[str, Dict[str, List[Tuple[int, int, int, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for ts, asset, smap in records:
        for s in base_strats:
            f, w, pnl, stk = extract_ev(smap, s, orig_base, new_base, 1, False)
            if f > 0:
                ev = (ts, f, w, pnl, stk)
                streams[s].append(ev)
                if ts >= twap_ts:
                    per_asset_post[asset][s].append(ev)
            fh, wh, pnlh, stkh = extract_ev(smap, s, orig_base, new_base, 1, True)
            if fh > 0:
                streams_hq[s].append((ts, fh, wh, pnlh, stkh))
            f3, w3, pnl3, stk3 = extract_ev(smap, s, orig_base, new_base, 2, False)
            if f3 > 0:
                streams_3s[s].append((ts, f3, w3, pnl3, stk3))

    # 2. Strictly causal Train fitting (ts < split_ts) for M1, M2, M5
    tr_base_hr = defaultdict(lambda: [0, 0, 0.0])
    tr_sh1_hr = defaultdict(lambda: [0, 0, 0.0])
    tr_asset_strat_pnl: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for ts, asset, smap in records:
        if ts >= split_ts:
            continue
        h = datetime.fromtimestamp(ts, tz=timezone.utc).hour
        for strat, bag in ((baseline_name, tr_base_hr), (shield1_name, tr_sh1_hr)):
            f, w, pnl, _ = extract_ev(smap, strat, orig_base, new_base, 1)
            if f > 0:
                bag[h][0] += f
                bag[h][1] += w
                bag[h][2] += pnl
        for s in base_strats:
            f, _w, pnl, _ = extract_ev(smap, s, orig_base, new_base, 1)
            if f > 0:
                tr_asset_strat_pnl[asset][s] += pnl

    m1_hour_mode: Dict[int, str] = {}
    m2_allowed_hours = set()
    for h in range(24):
        b_pnl, s_pnl = tr_base_hr[h][2], tr_sh1_hr[h][2]
        if s_pnl >= b_pnl and s_pnl > 0:
            m1_hour_mode[h] = shield1_name
        elif b_pnl > 0:
            m1_hour_mode[h] = baseline_name
        else:
            m1_hour_mode[h] = "SKIP"
        wr0 = (tr_base_hr[h][1] / tr_base_hr[h][0] * 100.0) if tr_base_hr[h][0] else 0.0
        if wr0 >= 1.35:
            m2_allowed_hours.add(h)

    m5_best_per_asset: Dict[str, str] = {}
    for asset in assets_seen:
        best_s = max(base_strats, key=lambda s: tr_asset_strat_pnl[asset][s])
        m5_best_per_asset[asset] = best_s

    # 3. Evaluate Causal Meta-Strategies M1..M5 chronologically
    m3_eq = m3_peak = 0.0
    m3_shield = False
    m3_dd_trig = new_base * 150.0  # $7.50 on 5 shares

    m4_streak = 0
    m4_shield = False

    for ts, asset, smap in records:
        h = datetime.fromtimestamp(ts, tz=timezone.utc).hour

        # M1: WF Hour Switch (Baseline vs Shield1 vs Skip)
        mode1 = m1_hour_mode[h]
        if mode1 != "SKIP":
            f, w, pnl, stk = extract_ev(smap, mode1, orig_base, new_base, 1)
            if f > 0:
                streams["M1_WF_HourSwitch"].append((ts, f, w, pnl, stk))

        # M2: WF Pruned Baseline
        if h in m2_allowed_hours:
            f, w, pnl, stk = extract_ev(smap, baseline_name, orig_base, new_base, 1)
            if f > 0:
                streams["M2_WF_Pruned_Baseline"].append((ts, f, w, pnl, stk))

        # M3: Causal Drawdown Shield (Baseline -> Shield1 on 150x DD)
        use3 = shield1_name if m3_shield else baseline_name
        f, w, pnl, stk = extract_ev(smap, use3, orig_base, new_base, 1)
        if f > 0:
            streams["M3_DD_Shield"].append((ts, f, w, pnl, stk))
            m3_eq += pnl
            if m3_eq > m3_peak:
                m3_peak = m3_eq
            dd = m3_peak - m3_eq
            if not m3_shield and dd >= m3_dd_trig:
                m3_shield = True
            elif m3_shield and dd <= m3_dd_trig * 0.5:
                m3_shield = False

        # M4: Causal Loss-Streak Shield (Baseline -> Shield2 after 80 consecutive losses)
        use4 = shield2_name if m4_shield else baseline_name
        f, w, pnl, stk = extract_ev(smap, use4, orig_base, new_base, 1)
        if f > 0:
            streams["M4_Streak_Shield"].append((ts, f, w, pnl, stk))
            if w > 0:
                m4_streak = 0
                m4_shield = False
            else:
                m4_streak += f
                if m4_streak >= 80:
                    m4_shield = True

        # M5: WF Best Strategy Per Asset
        use5 = m5_best_per_asset.get(asset, baseline_name)
        f, w, pnl, stk = extract_ev(smap, use5, orig_base, new_base, 1)
        if f > 0:
            streams["M5_WF_BestAsset_Combo"].append((ts, f, w, pnl, stk))

    meta_strats = [
        "M1_WF_HourSwitch",
        "M2_WF_Pruned_Baseline",
        "M3_DD_Shield",
        "M4_Streak_Shield",
        "M5_WF_BestAsset_Combo",
    ]
    all_strats = base_strats + meta_strats

    summary: Dict[str, Any] = {}
    mc_post: Dict[str, Any] = {}
    bankrolls = [15.0, 25.0, 50.0, 100.0, 250.0, 500.0]
    targets = [100.0, 500.0, 1000.0]

    for idx, s in enumerate(all_strats):
        evs = streams[s]
        ev_post = [e for e in evs if e[0] >= twap_ts]
        ev_ptr = [e for e in ev_post if e[0] < post_split_ts]
        ev_poos = [e for e in ev_post if e[0] >= post_split_ts]
        ev_post_hq = [e for e in streams_hq.get(s, []) if e[0] >= twap_ts]
        ev_post_3s = [e for e in streams_3s.get(s, []) if e[0] >= twap_ts]

        mf = compute_metrics(evs, mo_full, new_base)
        mp = compute_metrics(ev_post, mo_post, new_base)
        mptr = compute_metrics(ev_ptr, mo_post_half, new_base)
        mpoos = compute_metrics(ev_poos, mo_post_half, new_base)
        mhq = compute_metrics(ev_post_hq, mo_post, new_base)
        m3s = compute_metrics(ev_post_3s, mo_post, new_base)

        mc_post[s] = run_mc(
            mp["_per_fill"], mp["fills"] / mo_post, bankrolls, targets, seed=400 + idx
        )
        for d in (mf, mp, mptr, mpoos, mhq, m3s):
            d.pop("_per_fill", None)

        summary[s] = {
            "full": mf,
            "post_twap": mp,
            "post_train": mptr,
            "post_oos": mpoos,
            "post_hq": mhq,
            "post_3s": m3s,
        }

    per_asset_summary: Dict[str, Any] = {}
    for asset in assets_seen:
        per_asset_summary[asset] = {}
        for s in base_strats:
            mm = compute_metrics(per_asset_post[asset][s], mo_post, new_base)
            mm.pop("_per_fill", None)
            per_asset_summary[asset][s] = mm

    missing_shards = sorted(set(range(expected_shards)) - set(shard_indices))
    out_json = {
        "schema": "v2_B_family" if is_v2 else "v1_S_family",
        "shards_reused": shards_ok,
        "expected_shards": expected_shards,
        "missing_shards": missing_shards,
        "assets": assets_seen,
        "resolved_total": resolved_total,
        "resolved_post_twap": resolved_post,
        "shares_per_side": args.shares,
        "stake_usd": new_base,
        "m1_hour_map": {f"{h:02d}": m for h, m in m1_hour_mode.items()},
        "m2_allowed_utc_hours": sorted(m2_allowed_hours),
        "m5_best_per_asset": m5_best_per_asset,
        "strategies": summary,
        "per_asset_post_twap": per_asset_summary,
        "autopsy_post_twap": {
            "by_time": dict(autopsy_time),
            "by_adverse_bps": dict(autopsy_bps),
            "grid": dict(autopsy_grid),
        },
        "monte_carlo_post_twap": mc_post,
    }
    Path(args.out_json).write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Render Unified Text Report
    lines = [
        "=" * 124,
        f"FAST OFFLINE REPORT — REUSED {shards_ok}/{expected_shards} SHARDS (ZERO API CALLS) | {args.shares:.0f} SHARES = ${new_base:.2f}/SIDE",
        "=" * 124,
        f"Schema: {'Phase 1.5 (B0..B5)' if is_v2 else 'Phase 1 (S0..S7)'} | Assets: {', '.join(a.upper() for a in assets_seen)} | Missing Shards: {missing_shards or 'None'}",
        f"Window: {meta_sample['start_date']} to {meta_sample['end_date']} | Resolved: {resolved_total:,} (Post-TWAP: {resolved_post:,})",
        f"M5 Train-Picked Strategy Per Asset: {m5_best_per_asset}",
        "",
        "-" * 124,
        f"1. POST-TWAP LIVE REGIME — PORTFOLIO TOTAL ({', '.join(a.upper() for a in assets_seen)}) @ {args.shares:.0f} SHARES (${new_base:.2f}/side)",
        "-" * 124,
        f"{'Strategy':<28} {'PstFil':>7} {'Wins':>5} {'WR%':>6} {'ROI%':>6} {'MoPnL$':>8} {'MDD$':>6} {'MaxLS':>5} {'t':>5} | {'OOS_WR%':>7} {'OOS_Mo$':>8} | {'HQ_WR%':>6} {'+3sMo$':>8} | {'Sh@1k':>5}",
        "-" * 124,
    ]
    base_mo = summary[baseline_name]["post_twap"]["mo_pnl"]
    for s in all_strats:
        p = summary[s]["post_twap"]
        o = summary[s]["post_oos"]
        hq = summary[s]["post_hq"]
        l3 = summary[s]["post_3s"]
        sh1k = f"{p['sh_for_1k']:.0f}" if p["sh_for_1k"] is not None else "N/A"
        beat = "*" if (s != baseline_name and p["mo_pnl"] > base_mo) else " "
        hq_s = f"{hq['wr_pct']:>6.2f}" if hq["fills"] > 0 else "     -"
        l3_s = f"{l3['mo_pnl']:>8.2f}" if l3["fills"] > 0 else "       -"
        lines.append(
            f"{beat}{s:<27} {p['fills']:>7} {p['wins']:>5} {p['wr_pct']:>6.2f} {p['roi_pct']:>6.1f} "
            f"{p['mo_pnl']:>8.2f} {p['mdd']:>6.2f} {p['max_ls']:>5} {p['t_stat']:>5.2f} | "
            f"{o['wr_pct']:>7.2f} {o['mo_pnl']:>8.2f} | {hq_s} {l3_s} | {sh1k:>5}"
        )
    lines.append("  (* indicates strategy beats Raw Baseline on Net Monthly PnL in Post-TWAP regime)")
    lines.append("")

    # 2. Per-Asset Post-TWAP Breakdown
    lines.append("-" * 124)
    lines.append(f"2. PER-ASSET POST-TWAP BREAKDOWN ({args.shares:.0f} SHARES = ${new_base:.2f}/side)")
    lines.append("-" * 124)
    for asset in assets_seen:
        lines.append(f"  [{asset.upper()}]")
        for s in base_strats:
            sm = per_asset_summary[asset][s]
            lines.append(
                f"    {s:<28} Fills={sm['fills']:>6} | Wins={sm['wins']:>4} | "
                f"WR={sm['wr_pct']:>6.2f}% | MoPnL=${sm['mo_pnl']:>7.2f} | MDD=${sm['mdd']:>6.2f} | t={sm['t_stat']:>5.2f}"
            )
    lines.append("")

    # 3. Autopsy Section (if present in 18-shard v2 artifacts)
    if autopsy_time:
        lines.append("-" * 124)
        lines.append("3. RAW BASELINE POST-TWAP WIN/LOSS AUTOPSY (TIME INSIDE CANDLE & ADVERSE SPOT/TWAP DISTANCE)")
        lines.append("-" * 124)
        lines.append("  [3A. By Fill Second]")
        lines.append(f"    {'TimeBin':<12} {'Fills':>8} {'Wins':>6} {'WR%':>7} {'NetPnL($)':>10}")
        for bn in AUTOPSY_TIME_BINS:
            fc, wc = autopsy_time.get(bn, [0, 0])
            wr = (wc / fc * 100.0) if fc else 0.0
            pnl = (wc * 99.0 - (fc - wc)) * new_base
            lines.append(f"    {bn:<12} {fc:>8} {wc:>6} {wr:>7.2f} {pnl:>10.2f}")

        lines.append("")
        lines.append("  [3B. By Adverse Distance at Fill Second]")
        lines.append(f"    {'AdvDistBin':<12} {'Fills':>8} {'Wins':>6} {'WR%':>7} {'NetPnL($)':>10}")
        for bn in AUTOPSY_BPS_BINS:
            fc, wc = autopsy_bps.get(bn, [0, 0])
            wr = (wc / fc * 100.0) if fc else 0.0
            pnl = (wc * 99.0 - (fc - wc)) * new_base
            lines.append(f"    {bn:<12} {fc:>8} {wc:>6} {wr:>7.2f} {pnl:>10.2f}")

        lines.append("")
        lines.append("  [3C. Time x Adverse Distance Grid (WR%/NetPnL$)]")
        lines.append(f"    {'TimeBin':<10} " + " ".join(f"{bn:>14}" for bn in AUTOPSY_BPS_BINS))
        for tn in AUTOPSY_TIME_BINS:
            cells = []
            for bn in AUTOPSY_BPS_BINS:
                fc, wc = autopsy_grid.get(f"{tn}|{bn}", [0, 0])
                wr = (wc / fc * 100.0) if fc else 0.0
                pnl = (wc * 99.0 - (fc - wc)) * new_base
                cells.append(f"{wr:>4.1f}%/{pnl:>7.1f}")
            lines.append(f"    {tn:<10} " + " ".join(f"{c:>14}" for c in cells))
        lines.append("")

    # 4. Small-Bankroll Monte Carlo
    lines.append("-" * 124)
    lines.append(f"4. SMALL-BANKROLL MONTE CARLO — POST-TWAP ({args.shares:.0f} SHARES = ${new_base:.2f}/side, 5,000 PATHS, 6 MONTHS)")
    lines.append("-" * 124)
    mc_pick = [baseline_name, shield1_name, shield2_name] + meta_strats
    for s in mc_pick:
        mc = mc_post.get(s)
        if not mc or mc.get("skipped"):
            continue
        lines.append(f"  [{s}] Fills/Mo={mc['fills_per_mo']} | FullKelly={summary[s]['post_twap']['kelly_pct']}%")
        lines.append(f"    {'Start$':>7} {'Ruin%':>7} {'Prof%':>7} {'P5($)':>8} {'Med($)':>8} {'P95($)':>8} | {'Hit$100':>11} {'Hit$500':>11} {'Hit$1k':>11}")
        for b_str, st in mc["bankrolls"].items():
            def ft(k: str) -> str:
                td = st["targets"][k]
                ms = f"{td['med_m']}m" if td["med_m"] is not None else "-"
                return f"{td['prob']:>5.1f}%({ms})"
            lines.append(
                f"    ${int(b_str):>6} {st['ruin_pct']:>6.2f}% {st['prof_pct']:>6.2f}% "
                f"{st['p5']:>8.1f} {st['med']:>8.1f} {st['p95']:>8.1f} | "
                f"{ft('100'):>11} {ft('500'):>11} {ft('1000'):>11}"
            )
    lines.append("=" * 124)
    Path(args.out_txt).write_text("\n".join(lines) + "\n", encoding="utf-8")

    gsum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gsum:
        md = [
            f"## Fast Offline 5-Share Report (Reused {shards_ok}/{expected_shards} Shards — 0 API Calls)",
            f"- **Assets:** `{','.join(assets_seen)}` | **Post-TWAP Resolved:** `{resolved_post:,}` | **Sizing:** `{args.shares:.0f} sh (${new_base:.2f}/side)`",
            "",
            "| Strategy | Post Fills | Post WR% | **Post Mo PnL ($)** | MDD ($) | MaxLS | t-stat | Post-OOS Mo ($) | Shares for $1k/mo |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in all_strats:
            p, o = summary[s]["post_twap"], summary[s]["post_oos"]
            sh1k = f"{p['sh_for_1k']:.0f}" if p["sh_for_1k"] is not None else "N/A"
            md.append(
                f"| `{s}` | {p['fills']:,} | {p['wr_pct']:.2f}% | **${p['mo_pnl']:.2f}** | "
                f"${p['mdd']:.2f} | {p['max_ls']} | {p['t_stat']:.2f} | ${o['mo_pnl']:.2f} | {sh1k} |"
            )
        with open(gsum, "a", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")

    print(f"Done ({shards_ok} shards merged): {args.out_txt}")


if __name__ == "__main__":
    main()
