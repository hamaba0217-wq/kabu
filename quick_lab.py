"""
PCの手元データ（data/）で、仮説をすぐに確かめるための速報ツール（研究担当のAI用）。

- 判定・勝ちの定義・取引の重複除外・3分割は rule_lab.py と完全に同じ関数を使う。
- 手元のデータは期間が短い（例：約8か月）ため、ここでの結果は「速報」。
  ルールの採用は GitHub Actions（長い期間のデータ）の rule_lab.py だけが行う。
- 使い方：
    py quick_lab.py                 要因1つずつの成績 → rules/quick_report.md
    py quick_lab.py --only up_streak,vdry   指定した要因だけ表示（書き出しなし）
    py quick_lab.py --combo "ret20<=-0.2;vdry<=0.7"   条件の組み合わせを評価（書き出しなし）
    py quick_lab.py --oos --combo "..."   上に加え、検証期間より後（未確定）の信号の+10%到達済み割合（期間外の途中経過）
- 特徴量は output/quick_features.pkl にキャッシュする（rule_lab.py・データが変わると作り直す）。
"""
import argparse
import datetime as dt
import hashlib
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import rule_lab as L  # noqa: E402

CACHE = os.path.join("output", "quick_features" + (("_" + os.environ["RULE_LAB_PROFILE"]) if os.environ.get("RULE_LAB_PROFILE") else "") + ".pkl")   # 研究ごとに別ファイル（交互に使っても作り直さずに済む）
REPORT = os.path.join(L.RDIR, "quick_report.md")   # 研究②（RULE_LAB_PROFILE=short）は rules/short/ に書く


def _sig():
    h = hashlib.md5(open("rule_lab.py", "rb").read())
    # 担当2：研究の種類と利確・損切り・日数が違えば勝ち負けの列も違うので、キャッシュを分ける（同じキャッシュを使い回すと設定を変えても結果が変わらない）
    h.update("|".join(os.environ.get(k, "") for k in ("RULE_LAB_PROFILE", "RULE_LAB_HOLD", "RULE_LAB_TP", "RULE_LAB_SL")).encode())
    for f in ("raw_quotes.pkl", "fin.pkl", "macro.pkl", "listed.pkl"):
        p = os.path.join("data", f)
        if os.path.exists(p):
            if f == "macro.pkl":   # 担当2：計算のたびに外部指標を取り直して書き直されるため、時刻でなく中身で判定（毎回キャッシュが外れるのを防ぐ）
                h.update(f.encode() + hashlib.md5(open(p, "rb").read()).digest())
            else:
                h.update(f"{f}{os.path.getmtime(p)}{os.path.getsize(p)}".encode())
    return h.hexdigest()


def features():
    sig = _sig()
    if os.path.exists(CACHE):
        try:
            obj = pd.read_pickle(CACHE)
            if obj.get("sig") == sig:
                return obj["q"]
        except Exception:
            pass
    q = L.add_features(L.load_data(False))
    os.makedirs("output", exist_ok=True)
    pd.to_pickle({"sig": _sig(), "q": q}, CACHE)   # 計算中に macro.pkl が取り直されるので、計算後の中身で記録
    return q


def parse_combo(s):
    out = []
    for part in s.split(";"):
        part = part.strip()
        for op in (">=", "<=", "=="):
            if op in part:
                f, th = part.split(op)
                out.append([f.strip(), op, float(th)])
                break
    return out


def compare_5y(rows, path=os.path.join("rules", "feature_report.md")):
    """担当2 119周目：速報（手元8か月）と5年分（Actions の feature_report.md）で要因の効き目が食い違うものを並べる。
    速報だけで効く要因を追いかけないための目安（情報用）。食い違ったら5年分を優先する"""
    if not os.path.exists(path):
        return []
    fy = {}
    for ln in open(path, encoding="utf-8"):
        c = [x.strip() for x in ln.split("|")]
        if len(c) >= 8 and c[2].isdigit():
            try:
                fy[c[1]] = (int(c[2]), float(c[4].rstrip("pt")), c[5])
            except ValueError:
                pass
    both = [(r, fy[r["label"]]) for r in rows if r["label"] in fy and r["n"] >= 150 and fy[r["label"]][0] >= 300]
    if len(both) < 10:
        return []
    agree = sum(1 for r, f in both if (r["lift"] * 100 > 3) == (f[1] > 3))
    srt = sorted(both, key=lambda x: x[0]["lift"] * 100 - x[1][1])
    hd = ["| 条件 | 速報の基準との差 | 速報の取引数 | 5年分の基準との差 | 5年分の取引数 | 5年分の最悪期間 |", "|---|---|---|---|---|---|"]
    row = lambda r, f: f"| {r['label']} | {r['lift']*100:+.1f}pt | {r['n']} | {f[1]:+.1f}pt | {f[0]} | {f[2]} |"
    out = ["", "## 5年分（feature_report.md）との食い違い（速報150件以上・5年分300件以上の共通の条件。情報用：食い違ったら5年分を優先）", "",
           f"- 共通の条件 {len(both)} 個のうち「基準より+3pt超で効く」の判定が一致 {agree} 個（{agree / len(both) * 100:.0f}%）", "",
           "### 速報では効くが5年分では効かない（差が5pt超、上位15）", ""] + hd
    out += [row(r, f) for r, f in srt[::-1][:15] if r["lift"] * 100 - f[1] > 5]
    out += ["", "### 5年分では効くが速報では効かない（差が5pt超、上位15）", ""] + hd
    out += [row(r, f) for r, f in srt[:15] if f[1] - r["lift"] * 100 > 5]
    return out


def oos_report(q, cs, d1):
    """担当2 190周目：検証期間（勝ち負けが確定した期間）より後の信号の途中経過（情報用）。
    1銘柄は最初の信号だけ。翌営業日の始値で買い、最新日までの高値が+10%に届いたかを数える（届いたものは勝ちで確定、
    届いていないものはまだ途中）。速報で見つけた条件の、見つけた期間の外での当たり方の目安"""
    cols = ["code", "date", "open", "high", "close"]
    s = q.loc[(q["date"] > d1) & L.apply(q, cs), ["code", "date"]].sort_values("date").drop_duplicates("code")
    if s.empty:
        return "期間外の信号なし"
    px = q.loc[q["code"].isin(s["code"]) & (q["date"] > d1), cols].sort_values(["code", "date"])
    res = []
    for code, dd in zip(s["code"], s["date"]):
        p = px[(px["code"] == code) & (px["date"] > dd)].head(20)
        if p.empty:
            continue
        b = p["open"].iloc[0]
        res.append((dd, bool((p["high"] >= b * 1.1).any()), p["close"].iloc[-1] / b - 1, len(p)))
    if not res:
        return "期間外の信号は翌日のデータ待ち"
    r = pd.DataFrame(res, columns=["date", "hit", "now", "days"])
    g = r.groupby("date")["hit"].agg(["size", "mean"])
    nh = r.loc[~r["hit"], "now"]
    return (f"期間外（{d1.date()}より後）{len(r)}件・信号日{len(g)}日：+10%到達済み {r['hit'].mean() * 100:.1f}%"
            f"（信号日均等 {g['mean'].mean() * 100:.1f}%、経過{r['days'].min()}〜{r['days'].max()}営業日"
            + (f"、未到達の現在損益の中央値 {nh.median() * 100:+.1f}%" if len(nh) else "") + "）")


def risk_report(q, cs):
    """担当1 2026-12-15（戦略レビューの研究の重点1・2・6）：勝率だけでなく、下位10%の損・局面の数・ボラ層別の成績を出す。
    局面＝取引のある日を並べ、10営業日を超えて空いたら別の局面と数える。最大局面の割合が大きいほど少数の急落頼み"""
    t = L.dedup_trades(q, L.apply(q, cs))
    if t.empty:
        return "取引なし"
    days = pd.Index(sorted(q["date"].unique()))
    ud = sorted(t["date"].unique())
    pos = pd.Series(days.get_indexer(ud))
    ep = (pos.diff().fillna(99) > 10).cumsum()
    epn = t["date"].map(dict(zip(ud, ep))).value_counts()
    v = q.loc[t.index, "vol20"].values
    lay = []
    for nm, m in (("ボラ≤2%", v <= 0.02), ("2〜4%", (v > 0.02) & (v <= 0.04)), ("4%超", v > 0.04)):
        s = t[m]
        lay.append(f"{nm} n={len(s)} 勝率{L.pct(s['win'].mean()) if len(s) else '-'} 損益{L.pct(s['pnl'].mean(), 2) if len(s) else '-'}")
    return (f"下位10%の損 {L.pct(t['pnl'].quantile(0.1), 1)}・信号日 {len(ud)}日・局面 {len(epn)}個"
            f"（最大の局面に取引の{epn.max() / len(t) * 100:.0f}%）・取引の多い上位5日に{t['date'].value_counts().head(5).sum() / len(t) * 100:.0f}%"
            f"・取引のある月 {t['date'].dt.to_period('M').nunique()}か月 ／ " + "・".join(lay))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--combo", default="")
    ap.add_argument("--oos", action="store_true",
                    help="--combo と一緒に：検証期間より後（勝ち負けが未確定）の信号の、最新日までの+10%到達済み割合も出す")
    a = ap.parse_args()

    q = features()
    valid = q[q["win"].notna()]
    d0, d1 = valid["date"].min(), valid["date"].max()
    edges = list(pd.date_range(d0, d1 + pd.Timedelta(days=1), periods=4))
    base = L.evaluate(q, [], edges)
    head = (f"手元データ {q['code'].nunique()}銘柄 {q['date'].min().date()}〜{q['date'].max().date()} ／ "
            f"検証期間 {d0.date()}〜{d1.date()} ／ 基準（流動性のみ）勝率 {L.pct(base['win'])} "
            f"n={base['n']} 平均損益 {L.pct(base['pnl'], 2)}")
    print(head)

    if a.combo:   # 「|」で区切ると複数の組み合わせを1回の読み込みで評価
        for one in a.combo.split("|"):
            cs = parse_combo(one)
            r = L.evaluate(q, cs, edges)
            print(" かつ ".join(L.fmt_cond(*c) for c in cs))
            print(f"  n={r['n']} 勝率 {L.pct(r.get('win'))} 平均損益 {L.pct(r.get('pnl'), 2)} "
                  f"各期間 {[(s['n'], L.pct(s['win']), L.pct(s['pnl'], 2)) for s in r.get('splits', [])]}")
            print("  " + risk_report(q, cs))
            if a.oos:
                print("  " + oos_report(q, cs, d1))
        return

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    if only:
        keep = {k: v for k, v in L.GRID.items() if k in only}
        L.GRID, saved = keep, L.GRID
    rows = L.single_report(q, edges, base)
    for r in rows:
        print(f"{r['lift']*100:+6.1f}pt 勝率 {L.pct(r['win'])} 最悪期間 {L.pct(r['min_split_win'])} "
              f"損益 {L.pct(r['pnl'], 2)} n={r['n']}  {r['label']}")
    if only:
        return

    md = ["# 速報：要因別の成績（PCの手元データ）", "",
          "**注意：期間が短いデータでの速報です。ルールの採用には使いません**"
          "（採用は GitHub Actions の長期間データで rule_lab.py が判定）。", "",
          f"更新 {dt.datetime.now():%Y-%m-%d %H:%M} ／ {head}", "",
          "| 条件 | 取引数 | 勝率 | 基準との差 | 最悪期間の勝率 | 平均損益 |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['n']} | {L.pct(r['win'])} | {r['lift']*100:+.1f}pt | "
                  f"{L.pct(r['min_split_win'])} | {L.pct(r['pnl'], 2)} |")
    md += compare_5y(rows)
    os.makedirs("rules", exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"→ {REPORT}（{len(rows)}条件）")


if __name__ == "__main__":
    main()
