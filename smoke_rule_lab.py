# -*- coding: utf-8 -*-
"""rule_lab.py の動作確認（架空データ・APIキー不要・数十秒）。研究で rule_lab を変更したら必ず実行。
   python smoke_rule_lab.py  → 最後に SMOKE OK が出れば合格"""
import os
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("RULE_LAB_FETCH_MACRO", "0")
import rule_lab as R

tmp = tempfile.mkdtemp()
R.RULES_MD = os.path.join(tmp, "t.md")
R.RULES_HTML = os.path.join(tmp, "t.html")
R.SIG_HTML = os.path.join(tmp, "sig.html")      # 本物の docs/ を書き換えないよう一時フォルダへ
R.INDEX_HTML = os.path.join(tmp, "index.html")
open(R.INDEX_HTML, "w", encoding="utf-8").write(
    '<div class="nav"><a href="index.html">今日の候補</a></div><h1>t</h1><div class="date-badge">基準日</div><p>x</p>')
rng = np.random.default_rng(0)
dates = pd.bdate_range("2023-01-02", periods=420)
codes = [f"{1000 + c}0" for c in range(150)] + ["15400", "25100", "15700", "13570", "13210", "13430"]
rows = []
for c in codes:
    p = 1000 * np.exp(np.cumsum(rng.normal(0, 0.025, len(dates))))
    rows.append(pd.DataFrame(dict(code=c, date=dates, open=p, high=p * 1.03, low=p * 0.97, close=p,
                                  volume=1e6, turnover_value=p * 1e6, adj_factor=1.0, sector="テスト")))
q = R.add_features(R._adjust(pd.concat(rows, ignore_index=True)))
if "safe2" not in q.columns or not (q["safe2"] >= 1).any():   # 架空データには決算が無いので、研究②のリスク除外（決算から作る）は全部「問題なし」とする
    q["safe2"] = 1.0
if R.SL:   # 研究②：損切り（買値−SL）より大きく負けるのは、始値がすでに損切りラインより下だった日だけ
    _v = q[q["win"].notna()]
    assert (_v["pnl"] >= -R.SL - 1e-9).mean() > 0.9, "損切りが効いていない"
    assert ((_v["win"] == 1) == (_v["pnl"] == R.TP)).all(), "勝ちと利確の対応がおかしい"
v = q[q["win"].notna()]
edges = list(pd.date_range(v["date"].min(), v["date"].max() + pd.Timedelta(days=1), periods=4))
base = R.evaluate(q, [], edges)
assert base["n"] > 0, "取引が0件"
n_ok = 0
for f, lst in R.GRID.items():
    assert f in R.LABEL, f"LABEL に {f} がありません"
    for op, th in lst:
        R.fmt_cond(f, op, th)
        n_ok += 1
cands = R.candidates([], {})
for cs in cands[:30]:
    R.evaluate(q, cs, edges)
st = {"champion": {"conds": [], **base}, "history": [], "tested": {}, "baseline": base,
      "updated": "test", "singles": R.single_report(q, edges, base)}
st["history"] = [{"conds": [["ret20", "<=", -0.1]]}]
R.update_pool(st, q, edges, q["date"].max())
assert st["pool"]["rules"], "上位10銘柄用のルール評価が空"
print("上位10:", [(r["win"], row["code"]) for r, row in R.top_ranked(st, q, q["date"].max())][:3])
st["history"] = []
R.write_outputs(st, q, q["date"].max())
R.write_outputs(st, q, q["date"].max())   # 2回目は欄の差し替え（重複しないこと）
_ix = open(R.INDEX_HTML, encoding="utf-8").read()
assert _ix.count(R.SIG_START) == 1 and 'href="rules.html"' in _ix, "トップページの欄・メニューの差し込みに失敗"
R.robustness_report(q, [["ret20", "<=", -0.1], ["hammer5", ">=", 1]], edges, base, path=os.path.join(tmp, "rb.md"))
print(open(os.path.join(tmp, "rb.md"), encoding="utf-8").read()[:600])
# 担当2(113周目)：keep_rows で行を除外した後も、点検欄の「買う日をずらしたとき」が除外前と同じになること
_rbc = [["ret5", ">=", 0.05]] if R.PROFILE == "momo" else [["ret20", "<=", -0.1]]   # 研究③は上昇中の銘柄だけなので押し目の条件では0件になる
R.robustness_report(q, _rbc, edges, base, path=os.path.join(tmp, "rb_full.md"))
_q2 = q.copy()
_q2.loc[_q2.index % 3 == 0, "tv20"] = 0.0       # 3行に1行を流動性不足にして除外させる
_kr = R.KEEP_RECENT_DAYS
R.KEEP_RECENT_DAYS = 0
_q2 = R.keep_rows(_q2, _q2["date"].max())
R.KEEP_RECENT_DAYS = _kr
assert len(_q2) < len(q) and R._FULL_PX is not None, "keep_rows の除外・値段の保存が動いていない"
_rbm = os.path.join(tmp, "rb_kept.md")
R.robustness_report(_q2, _rbc, edges, base, path=_rbm)
_kept = [l for l in open(_rbm, encoding="utf-8").read().split("\n") if l.startswith("| 2営業日後")]
assert _kept and not _kept[0].startswith("| 2営業日後 | 0 |"), f"行の除外後に買う日をずらした集計が0件: {_kept}"
print("行の除外後の点検欄:", _kept[0])
if R.PROFILE == "momo":   # 担当2 12/19：研究③の利確×損切り×日数の比較欄（行の除外後も low を使えること）
    _rbt = open(_rbm, encoding="utf-8").read()
    assert "利確×損切り×日数の比較" in _rbt and "比較に失敗" not in _rbt, "研究③の利確×損切り×日数の比較欄が出ていない"
    print("研究③の出口比較:", [l for l in _rbt.split("\n") if l.startswith("- 1日あたりの上位")][:1])
R._FULL_PX = None
missing = [f for f in R.GRID if f not in q.columns]
print("列が無い要因（本番データでのみ計算されるものは可）:", missing)
print(f"SMOKE OK 条件{n_ok}個 候補{len(cands)}件 基準勝率{base['win']:.3f}")
