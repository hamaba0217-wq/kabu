"""別枠テーマA：大きく下げた日に「当日14時ごろ」買うと、翌朝始値で買うより良いか（CLAUDE.md「利用者の追加テーマ A」）。
本来の勝ちの定義・採用基準（rule_lab.py）は変えない。結果は rules/intraday_report.md に出す（情報用）。

データの制約：J-Quants の前場四本値（/v2/equities/bars/daily/am）は現在の契約プランでは使えない（2026-12-01 確認：403）。
そのため 14時の値段の代わりに**当日終値**を買値の目安にする。

比べる3つの買い方（同じ銘柄・同じ日の信号）：
  A 翌朝始値買い（本来の定義）：t 終値で判定し、t+1 始値で買う。
  B 当日買い・上限の目安：t の終値まで使って判定し、t 終値で買う（14時には t の終値・安値は分からないので先読みを含む＝上限の目安）。
  C 当日買い・14時に分かる情報だけ：判定は t-1 終値までの値と t の始値だけ（前日までの急落＋当日の寄り付きの下げ）、t 終値で買う。
勝ち：買値から +10% に、買った翌営業日以降20営業日以内の高値が届けば勝ち。届かなければ 20営業日目の終値で売る（A は t+1〜t+20、B・C は t+1〜t+20）。
使い方：py -X utf8 intraday_lab.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rule_lab as L  # noqa: E402

OUT = os.path.join("rules", "intraday_report.md")
TP, HOLD = L.TP, L.HOLD


def outcome(q, buy):
    """買値 buy（t の値）に対し、t+1..t+HOLD の高値・安値と t+HOLD の終値で勝ち・損益・-10%到達を出す"""
    g = q.groupby("code", sort=False)
    fmax = g["high"].transform(lambda s: s[::-1].rolling(HOLD, min_periods=HOLD).max()[::-1].shift(-1))
    fmin = g["low"].transform(lambda s: s[::-1].rolling(HOLD, min_periods=HOLD).min()[::-1].shift(-1))
    fcl = g["close"].shift(-HOLD)
    win = (fmax >= buy * (1 + TP)).astype(float)
    pnl = pd.Series(np.where(win == 1, TP, fcl / buy - 1), index=q.index)
    dd = (fmin <= buy * 0.90).astype(float)
    bad = fcl.isna() | buy.isna() | fmax.isna()
    return win.mask(bad), pnl.mask(bad), dd.mask(bad)


def stats(q, mask, win, pnl, dd, edges):
    t = q.loc[mask & win.notna(), ["code", "date"]].copy()
    if t.empty:
        return None
    # 同じ銘柄は保有期間中に重ねて買わない（rule_lab と同じ考え方）
    keep, last_code, last_i = [], None, -10**9
    for i, (c, ix) in enumerate(zip(t["code"].values, t.index.values)):
        if c != last_code:
            last_code, last_i = c, -10**9
        if ix - last_i > HOLD:
            keep.append(i)
            last_i = ix
    t = t.iloc[keep]
    w, p, d = win.loc[t.index], pnl.loc[t.index], dd.loc[t.index]
    sp = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t["date"] >= a) & (t["date"] < b)
        sp.append(f"{int(m.sum())}件 {w[m].mean()*100:.1f}%" if m.sum() else "0件")
    return {"n": len(t), "win": w.mean(), "pnl": p.mean(), "dd": d.mean(), "sp": " / ".join(sp)}


def main():
    q = L.add_features(L.load_data(False))
    q = L._sort_cd(q)   # 表を複製しない（Actions のメモリ16GB対策。すでに銘柄・日付順なら何もしない）
    g = q.groupby("code", sort=False)
    noetf = ~q["etf"] if "etf" in q.columns else pd.Series(True, index=q.index)
    liq = (q["tv20"] >= 5e8) & (q["close"] >= 200) & noetf    # rule_lab の BASE と同じ流動性（ETF除く）
    pc = g["close"].shift(1)
    # t-1 終値までの20日騰落（14時に分かる）と、当日の寄り付きの下げ（14時に分かる）
    ret20_prev = g["ret20"].shift(1)
    gap_open = q["open"] / pc - 1
    liq_prev = g["tv20"].shift(1).ge(5e8) & pc.ge(200) & noetf
    # 買い方ごとの結果
    wA, pA, dA = q["win"], q["pnl"], q["dd10"]                  # 翌朝始値（本来）
    wB, pB, dB = outcome(q, q["close"])                          # 当日終値（B・C 共通の買値）
    valid = q["win"].notna()
    d0, d1 = q.loc[valid, "date"].min(), q.loc[valid, "date"].max()
    edges = list(pd.date_range(d0, d1 + pd.Timedelta(days=1), periods=4))

    sigB = {   # t 終値まで使う（上限の目安）
        "20日騰落≤-15%": liq & (q["ret20"] <= -0.15),
        "20日騰落≤-15% かつ 当日-5%以下": liq & (q["ret20"] <= -0.15) & (q["ret1"] <= -0.05),
        "20日騰落≤-15% かつ 当日-8%以下": liq & (q["ret20"] <= -0.15) & (q["ret1"] <= -0.08),
        "当日-8%以下（20日騰落の条件なし）": liq & (q["ret1"] <= -0.08),
        "20日騰落≤-15% かつ 同業種急落≥15%": liq & (q["ret20"] <= -0.15) & (q["sec_crash"] >= 0.15),
        "20日騰落≤-15% かつ 同業種急落≥15% かつ 当日-5%以下": liq & (q["ret20"] <= -0.15) & (q["sec_crash"] >= 0.15) & (q["ret1"] <= -0.05),
    }
    sigC = {   # 14時に分かる情報だけ（前日までの20日騰落＋当日の寄り付きの下げ）
        "前日までの20日騰落≤-15%": liq_prev & (ret20_prev <= -0.15),
        "前日までの20日騰落≤-15% かつ 寄り付き-3%以下": liq_prev & (ret20_prev <= -0.15) & (gap_open <= -0.03),
        "前日までの20日騰落≤-15% かつ 寄り付き-5%以下": liq_prev & (ret20_prev <= -0.15) & (gap_open <= -0.05),
        "寄り付き-5%以下（20日騰落の条件なし）": liq_prev & (gap_open <= -0.05),
        "前日までの20日騰落≤-10% かつ 寄り付き-5%以下": liq_prev & (ret20_prev <= -0.10) & (gap_open <= -0.05),
    }
    lines = ["# 別枠テーマA：大きく下げた日に当日買う（14時の代わりに当日終値）", "",
             f"更新 {pd.Timestamp.now():%Y-%m-%d %H:%M} ／ 手元データ {q['date'].min().date()}〜{q['date'].max().date()} ／ 検証期間 {d0.date()}〜{d1.date()}（3期間に等分）",
             "",
             "**注意**：J-Quants の前場四本値は現在の契約プランで使えないため（2026-12-01 確認）、14時の値段の代わりに**当日終値**で買ったとして計算しています。",
             "本来の勝ちの定義（翌朝始値で買う）と採用基準は変えていません。これは比べるための別枠の集計です。速報（手元8か月）なので偶然が混ざります。",
             "",
             "勝ち＝買値から +10% に、買った翌営業日以降20営業日以内の高値が届く。届かなければ20営業日目の終値で売却。-10%到達＝期間中の安値が買値の-10%以下。",
             "",
             "## B：当日の終値までの値で判定（14時には分からない情報を含む＝上限の目安）",
             "", "| 信号 | 買い方 | 取引数 | 勝率 | 平均損益 | -10%到達 | 期間別 |", "|---|---|---|---|---|---|---|"]
    for name, m in sigB.items():
        for lab, (w, p, d) in (("翌朝始値で買う", (wA, pA, dA)), ("当日終値で買う", (wB, pB, dB))):
            r = stats(q, m, w, p, d, edges)
            if r:
                lines.append(f"| {name} | {lab} | {r['n']} | {r['win']*100:.1f}% | {r['pnl']*100:+.2f}% | {r['dd']*100:.1f}% | {r['sp']} |")
    lines += ["", "## C：14時に分かる情報だけで判定（前日までの20日騰落＋当日の寄り付きの下げ）", "",
              "当日終値で買う版と、同じ信号で翌朝始値で買う版を比べる（翌朝の版は当日の値動きを見てから買うのと同じ）。", "",
              "| 信号 | 買い方 | 取引数 | 勝率 | 平均損益 | -10%到達 | 期間別 |", "|---|---|---|---|---|---|---|"]
    for name, m in sigC.items():
        for lab, (w, p, d) in (("当日終値で買う（14時の代わり）", (wB, pB, dB)), ("翌朝始値で買う", (wA, pA, dA))):
            r = stats(q, m, w, p, d, edges)
            if r:
                lines.append(f"| {name} | {lab} | {r['n']} | {r['win']*100:.1f}% | {r['pnl']*100:+.2f}% | {r['dd']*100:.1f}% | {r['sp']} |")
    os.makedirs("rules", exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("→", OUT)


if __name__ == "__main__":
    main()
