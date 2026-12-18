# -*- coding: utf-8 -*-
"""
rule_lab.py — 「1か月以内に +10% 到達」の勝率を上げる売買ルールの自動探索

勝ちの定義（利用者指定）
  ・シグナル日 t の終値で判定 → 翌営業日 t+1 の始値で買う
  ・t+1〜t+20 営業日（約1か月）のどこかで高値が 買値×1.10 以上 → 勝ち（+10%で利確）
  ・届かなければ t+20 の終値で売る（時間切れ）
  ・同じ銘柄は保有期間中に重ねて買わない（重複シグナルは除外）

採用基準（過剰最適化を避ける）
  ・取引数 150 以上、期間を3分割して各期間 30 以上
  ・全体の勝率が現チャンピオンより +1pt 以上高い
  ・3期間のうち最も悪い期間の勝率も、現チャンピオンの最悪期間より高い
  ・3期間すべてで平均損益（+10%利確／時間切れ売り）がプラス
  手数料・スリッページ・税は未考慮。投資助言ではありません。

使い方
  python rule_lab.py            # データ差分更新 → 未検証ルールを一定数テスト → 採用なら HTML/MD 更新
  python rule_lab.py --no-fetch # データ更新なし
  python rule_lab.py --push     # 採用があれば git commit & push
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

STATE = os.path.join("rules", "state.json")
RULES_MD = os.path.join("rules", "RULES.md")
RULES_HTML = os.path.join("docs", "rules.html")

HOLD = 20          # 約1か月（営業日）
TP = 0.10          # 勝ち = +10%
MIN_N = 150
MIN_N_SPLIT = 30
BATCH = int(os.environ.get("RULE_LAB_BATCH", "400"))

# 2026-12-03 利用者の依頼：研究②（短期売買）。RULE_LAB_PROFILE=short で、同じ仕組みを
# 別の勝ちの定義（翌営業日始値で買い、5営業日以内に+5%で勝ち・届かなければ5営業日目の終値で売る）と別のファイルで動かす。
# 研究①（main）の定義・ファイルは変えない
PROFILE = os.environ.get("RULE_LAB_PROFILE", "main")
if PROFILE == "short":
    HOLD = 5           # 約1週間（営業日）
    TP = 0.05          # 勝ち = +5%
    SL = 0.05          # 損切り = -5%（利用者：リスクは損切りラインで抑える。水準は研究②で見直す）
    RDIR = os.path.join("rules", "short")
    RULES_HTML = os.path.join("docs", "short.html")
elif PROFILE == "momo":
    # 2026-12-15 利用者の依頼：研究③（上昇の勢い）。「ナンピン（押し目買い）系だけでなく、上がっているところで一気に跳ねる株も研究して。
    # 売買ルールは+10%で売る・-5%で売るに縛られなくてよい。20%なども含め、なるべく早く勝てる株探し」。
    # 上昇トレンドの銘柄だけを対象に、勝率ではなく1回あたりの平均損益で比べる（passes 参照）。利確・損切り・日数は初期値で、担当が見直す
    HOLD = int(os.environ.get("RULE_LAB_HOLD", "10"))      # 約2週間（営業日）
    TP = float(os.environ.get("RULE_LAB_TP", "0.15"))       # 勝ち = +15%（一気に跳ねる分を取る）
    SL = float(os.environ.get("RULE_LAB_SL", "0.07"))       # 損切り = -7%
    RDIR = os.path.join("rules", "momo")
    RULES_HTML = os.path.join("docs", "momo.html")
else:
    RDIR = "rules"
    SL = None          # 研究①は損切りなし（利用者指定の定義のまま）
STATE = os.path.join(RDIR, "state.json")
RULES_MD = os.path.join(RDIR, "RULES.md")
LAB = {"short": "研究②（短期）", "momo": "研究③（上昇の勢い）"}.get(PROFILE, "研究①（1か月）")
TPT = f"+{TP * 100:g}%"                                  # 画面の表記 "+10%" / "+5%"
PERIOD = {"short": "1週間", "momo": f"{HOLD // 5}週間"}.get(PROFILE, "1か月")

# 2026-12-15 戦略レビュー（利用者「最近負けばっか」）。推奨の選び方だけを直す（勝ちの定義・採用基準 passes() は変えない）。
# 手元8か月の実データ：20日ボラが高いほど「勝率」は上がるが平均損益は下がり、負けたときの損が大きい
#  （研究①の押し目：ボラ2%以下 勝率29%・平均+1.7%・下位10% -7.7% ／ 5%超 勝率54%・平均-1.4%・下位10% -22.6%。
#    研究②：ボラ4%超 勝率42%・平均-1.2%）。勝率だけで並べると値動きの荒い銘柄に偏るため、平均損益の高い順に並べ、荒すぎる銘柄を外す。
PICK_PNL_MIN = 0.02 if PROFILE == "main" else 0.01   # 推奨に使うルールの過去の平均損益の下限
PICK_VOL_MAX = 0.04                                    # 20日ボラ（日々の値動きの大きさ）がこれを超える銘柄は推奨しない
PICK_VOL_MIN = 0.008                                   # 値動きがほぼない銘柄（買収提案などで株価が固定）は推奨しない
LIVE_CSV = os.path.join(RDIR, "live_picks.csv")        # 実際に推奨した銘柄の記録（実戦成績の計算・保有期間中の重複推奨よけ）

# --------------------------------------------------------------------------
# データ
# --------------------------------------------------------------------------

def _adjust(q: pd.DataFrame) -> pd.DataFrame:
    """全期間を通して分割・併合を調整（後の調整係数の累積積を過去の価格に掛ける）"""
    if "adj_factor" not in q.columns or q["adj_factor"].isna().all():
        return q
    f = q["adj_factor"].fillna(1.0).replace(0, 1.0)
    # 各行より「後」の係数の積
    logf = np.log(f)
    rev = logf[::-1].groupby(q["code"][::-1]).cumsum()[::-1]
    cum = np.exp(rev - logf)
    for col in ("open", "high", "low", "close"):
        q[col] = q[col] * cum
    q["volume"] = q["volume"] / cum
    return q


def load_data(fetch: bool) -> pd.DataFrame:
    import cache
    if fetch:
        subprocess.run([sys.executable, "-u", "fetch_data.py"])
    status = open(os.path.join("data", "fetch_status.txt")).read().strip()         if os.path.exists(os.path.join("data", "fetch_status.txt")) else "none"
    q = cache.load("raw_quotes")
    if q is None or status != "ready":
        print(f"RESULT skipped=データ取得途中（{status}）。次回の実行で続きを取得します")
        raise SystemExit(0)
    cols = [c for c in ["code", "date", "open", "high", "low", "close", "volume", "turnover_value", "adj_factor"]
            if c in q.columns]
    q = q[cols].copy()
    q["date"] = pd.to_datetime(q["date"])
    q = q.dropna(subset=["open", "high", "low", "close"])
    q = q[(q["close"] > 0) & (q["open"] > 0)]
    q = q.sort_values(["code", "date"]).reset_index(drop=True)
    q = _adjust(q)
    # 業種
    lst = cache.load("listed")
    if lst is not None:
        sc = next((c for c in ["sector33", "sector17", "Sector17CodeName", "S17Nm", "sector"] if c in lst.columns), None)
        cc = next((c for c in ["code", "Code"] if c in lst.columns), None)
        if sc and cc:
            m = lst[[cc, sc]].drop_duplicates(cc)
            m.columns = ["code", "sector"]
            m["code"] = m["code"].astype(str)
            q = _ljoin(q, m, on="code", how="left")
    if "sector" not in q.columns:
        q["sector"] = "不明"
    q["sector"] = q["sector"].fillna("不明")
    # 仮説(2026-11-21 18回目)：市場区分（1=プライム・2=スタンダード・3=グロース。現在の区分を使う）
    q["mkt_seg"] = np.nan
    if lst is not None and "market" in lst.columns and "code" in lst.columns:
        ms = lst[["code", "market"]].drop_duplicates("code").copy()
        ms["code"] = ms["code"].astype(str)
        ms["mkt_seg"] = ms["market"].map({"プライム": 1.0, "スタンダード": 2.0, "グロース": 3.0})
        q = q.drop(columns=["mkt_seg"]).merge(ms[["code", "mkt_seg"]], on="code", how="left")
    # 仮説(2026-12-04 担当1 209周目)：持株会社（社名に「ホールディングス」等）。事業が分散し、急落が一事業の悪材料に偏りにくいか。
    # 社名は現在の一覧の値（途中で持株会社化した銘柄は過去も1になる。株価の先読みではない）
    q["is_hd"] = np.nan
    if lst is not None and "company_name" in lst.columns and "code" in lst.columns:
        nm = lst[["code", "company_name"]].drop_duplicates("code").copy()
        nm["code"] = nm["code"].astype(str)
        nm["is_hd"] = nm["company_name"].astype(str).str.contains("ホールディングス|ＨＯＬＤＩＮＧＳ|ＨＬＤＧＳ|ＨＤ|HOLDINGS|ＧＲＯＵＰ|グループ本社").astype(float)
        q = q.drop(columns=["is_hd"]).merge(nm[["code", "is_hd"]], on="code", how="left")
    return q


def _etf(q, codes):
    """J-Quants 株価に含まれるETFの終値・売買代金（日付→値）"""
    s = q[q["code"].isin(codes)]
    if s.empty:
        return None
    code = s["code"].value_counts().index[0]
    s = s[s["code"] == code].set_index("date")
    tv = s["turnover_value"] if "turnover_value" in s.columns else s["close"] * s["volume"]
    return pd.DataFrame({"close": s["close"], "tv": tv})


def _map_ds(q: pd.DataFrame, s: pd.Series) -> np.ndarray:
    """(日付, 業種) で引ける値を各行に割り当てる（q.merge と同じ結果。5年分の大きな表を複製しないのでメモリを使わない）"""
    s = s[~s.index.duplicated()]
    return s.reindex(pd.MultiIndex.from_arrays([q["date"], q["sector"]])).to_numpy().astype("float32")


def _ljoin(q: pd.DataFrame, right, on, how: str = "left") -> pd.DataFrame:
    """q.merge(right, on=on, how="left") と同じ結果を、表全体を複製せずに作る（Actions のメモリ16GB対策・2026-11-23 担当1）。
    右側のキーが重複する・列名がぶつかる・left 以外のときは通常の merge に戻す。"""
    keys = [on] if isinstance(on, str) else list(on)
    r = right.to_frame() if isinstance(right, pd.Series) else right
    if how != "left" or not all(k in r.columns for k in keys):
        if how == "left" and isinstance(r, pd.DataFrame) and all(k in r.index.names for k in keys):
            r = r.reset_index()
        else:
            return q.merge(right, on=on, how=how)
    vals = [c for c in r.columns if c not in keys]
    if any(c in q.columns for c in vals) or r.duplicated(keys).any() or not isinstance(q.index, pd.RangeIndex) or q.index.start != 0 or q.index.step != 1:
        return q.merge(right, on=on, how=how)
    r = r.set_index(keys)
    idx = pd.Index(q[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_arrays([q[k] for k in keys])
    try:
        pos = r.index.get_indexer(idx)
    except Exception:
        return q.merge(right, on=on, how=how)
    hit = pos >= 0
    new = {}
    for c in vals:
        col = r[c]
        if hit.all():
            new[c] = col.to_numpy()[pos]
        else:
            new[c] = col.reindex(idx).to_numpy()
    for c, v in new.items():
        q[c] = v
    return q


def _sdcol(q: pd.DataFrame, s: pd.Series):
    """q.join(s, on=["sector", "date"]) と同じ値の列を、表全体を複製せずに返す（2026-12-05 担当3：12/3 23時以降の
    q = q.join(...) 4か所が5年分で表全体を複製し、Rule Lab がメモリ16GB超えで止まっていた対策）"""
    return s.reindex(pd.MultiIndex.from_arrays([q["sector"], q["date"]])).to_numpy()


def _shrink(q: pd.DataFrame) -> pd.DataFrame:
    """メモリ節約：小数の列を float32 に（5年分×多数の要因で GitHub のサーバーのメモリ16GBを超えないように）"""
    for c in q.columns[q.dtypes == "float64"]:
        q[c] = q[c].astype("float32")
    return q


def _masof(q, right, left_on, right_on, by, direction="backward", **kw):
    """pd.merge_asof(q.sort_values(left_on), right, ...) と同じ値の列を、表全体を複製せずに q に書き足す（行の順番は q のまま）。
    2026-11-30 担当1：merge_asof・sort_values・drop のたびに約380列の表が複製され、5年分で Actions のメモリ16GBを超えていたための対策"""
    k = pd.DataFrame({by: q[by].to_numpy(), left_on: q[left_on].to_numpy(), "_pos": np.arange(len(q))})
    k = k.sort_values(left_on, kind="stable")
    r = pd.merge_asof(k, right, left_on=left_on, right_on=right_on, by=by, direction=direction, **kw).sort_values("_pos")
    for c in r.columns:
        if c not in (by, left_on, "_pos"):
            q[c] = r[c].to_numpy()
    return q


KEEP_RECENT_DAYS = int(os.environ.get("KEEP_RECENT_DAYS", "400"))   # 流動性条件を満たさない行も残す直近の暦日数（チャート・今日の候補・ページ用）
_FULL_PX = None   # keep_rows で行を除外する前の open/high/close/銘柄番号（行番号どおり。点検欄用）


def keep_rows(q, last_date):
    """検証に使われない行を捨てて表を小さくする（2026-12-01 担当1：5年分で約8GBになり Actions のメモリ16GBを超えたため）。
    残す行：流動性条件 BASE を満たす行（ETF を除く。evaluate はこの行しか使わない）＋直近 KEEP_RECENT_DAYS 日のすべての行。
    行番号（index）は元のまま残す（dedup_trades が銘柄内の行の間隔に使う）。特徴量はすべて捨てる前に計算済み。
    1列ずつ作り直して元の列を消すので、メモリの山は表1つ分を大きく超えない"""
    keep = apply(q, []) | (q["date"] >= last_date - pd.Timedelta(days=KEEP_RECENT_DAYS))
    keep = keep.to_numpy()
    if keep.all():
        return q
    idx = q.index[keep]
    # 担当2(113周目)：点検欄（買う日をずらす・勝ちの定義を変える・翌朝の窓）は行番号で先の値段を追うので、
    # 除外前の値段と銘柄を行番号どおりに残す（情報用。採用判定には使わない）。行を除外した 12/01 以降、この欄が取引0件になっていた
    global _FULL_PX
    try:
        if isinstance(q.index, pd.RangeIndex) and q.index.start == 0 and q.index.step == 1:
            _FULL_PX = {k: q[k].to_numpy(float).copy() for k in ("open", "high", "close") + (("low",) if "low" in q.columns else ())}
            _FULL_PX["code"] = pd.factorize(q["code"])[0].astype(np.int32)
    except Exception as e:
        print("点検用の値段の保存に失敗（点検欄の一部が空になる）:", e)
        _FULL_PX = None
    data = {}
    for c in list(q.columns):
        data[c] = q[c].to_numpy()[keep]
        del q[c]
    print(f"検証に使わない行を除外: {len(keep):,} → {int(keep.sum()):,} 行")
    return pd.DataFrame(data, index=idx)


def _dropc(q, cols):
    """q.drop(columns=cols) と同じ（複製せずに列を消す）"""
    for c in cols:
        if c in q.columns:
            del q[c]
    return q


def _sort_cd(q):
    """q.sort_values(["code", "date"]).reset_index(drop=True) と同じ。すでにその順なら複製しない"""
    if isinstance(q.index, pd.RangeIndex) and q.index.start == 0 and q.index.step == 1 and len(q) > 1:
        c = q["code"].to_numpy(); d = q["date"].to_numpy()
        if bool(((c[1:] > c[:-1]) | ((c[1:] == c[:-1]) & (d[1:] > d[:-1]))).all()):
            return q
    return q.sort_values(["code", "date"]).reset_index(drop=True)


def add_context(q: pd.DataFrame) -> pd.DataFrame:
    """相場全体・投資家心理・外部要因（金/国債/金利/為替/米株/原油/VIX）・季節性・決算タイミング"""
    dates = pd.DatetimeIndex(sorted(q["date"].unique()))
    ctx = pd.DataFrame(index=dates)
    # --- 相場の内部（その日の引けで確定する値） ---
    up = (q["ret1"] > 0).groupby(q["date"]).sum()
    dn = (q["ret1"] < 0).groupby(q["date"]).sum()
    ctx["breadth"] = up / (up + dn)                                   # 値上がり銘柄の割合
    ctx["adr25"] = up.rolling(25).sum() / dn.rolling(25).sum() * 100  # 騰落レシオ(25日)
    # --- ETFから見る他の資産・個人投資家の心理 ---
    for name, codes in {"gold": ["1540", "15400", "1328", "13280"],
                        "bond": ["2510", "25100"],
                        "nk": ["1321", "13210"],
                        "reit": ["1343", "13430"]}.items():
        e = _etf(q, codes)
        if e is not None:
            ctx[f"{name}_ret20"] = e["close"].reindex(dates).pct_change(20)
            if name == "gold":   # 仮説(53回目14周目 担当1)：金との相関の計算用（当日のETF終値＝t 終値で確定。GRIDには入れない）
                ctx["gold_ret1"] = e["close"].reindex(dates).pct_change(1)
            if name == "nk":     # 仮説(53回目19周目 担当1)：日経225(ETF)の20日実現ボラ(年率%)。t 終値で確定（VIXとの差の計算用）
                ctx["nk_rv20"] = e["close"].reindex(dates).pct_change(1).rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    lev, inv = _etf(q, ["1570", "15700"]), _etf(q, ["1357", "13570"])
    if lev is not None and inv is not None:
        r = (lev["tv"] / inv["tv"]).reindex(dates)
        lr = np.log(r.replace(0, np.nan))
        ctx["lev_z"] = (lr - lr.rolling(60).mean()) / lr.rolling(60).std()  # 強気(レバ)/弱気(インバ)売買代金比の偏り
    # --- 外部指標（1営業日ずらし＝判定時点で確実に分かっている値だけ使う） ---
    try:
        import macro
        m = macro.load()
        if m is None or os.environ.get("RULE_LAB_FETCH_MACRO", "1") == "1":
            m = macro.fetch()
    except Exception as e:
        print(f"[警告] 外部指標なし: {e}")
        m = None
    if m is not None and len(m):
        _sp_raw = m["sp500"].sort_index().dropna() if "sp500" in m.columns else pd.Series(dtype=float)
        # 担当1 2026-12-19：ビットコインは土日・祝日も値があるため、ほかの指標の「n日前」がずれないよう外して別に計算する
        _btc = m["btc"].dropna().sort_index() if "btc" in m.columns else pd.Series(dtype=float)
        if "btc" in m.columns:
            m = m.drop(columns=["btc"])
            m = m[m.notna().any(axis=1)]
        m = m.sort_index().ffill()
        for col in ("vix", "us10y", "usdjpy", "wti", "sp500", "nasdaq", "jgb10y", "jgb2y", "baa10y", "t10y2y", "vix3m", "ovx", "gvz"):
            if col not in m.columns:            # 取得できなかった指標は空欄（その要因の条件は該当なしになる）
                m[col] = np.nan
        x = pd.DataFrame(index=m.index)
        x["vix"] = m["vix"]
        x["vix_chg5"] = m["vix"] - m["vix"].shift(5)
        x["us10y_chg20"] = m["us10y"] - m["us10y"].shift(20)
        x["jgb10y_chg20"] = m["jgb10y"] - m["jgb10y"].shift(20)
        # 仮説(2026-12-03 担当1 165周目)：日本10年金利の5日・60日変化（164周目の「金利の20日変化≥0」の時間軸を短・長にずらし、
        # 直近の金利の向きか、数か月の金利の流れ（景気・インフレ期待）かを切り分ける）。1日ずらしは下で共通に行う
        x["jgb10y_chg5"] = m["jgb10y"] - m["jgb10y"].shift(5)
        x["jgb10y_chg60"] = m["jgb10y"] - m["jgb10y"].shift(60)
        # 仮説(2026-12-03 担当1 166周目)：日本2年金利の5日変化・長短金利差(10年-2年)の5日変化。165周目の「10年金利の5日変化≥+0.03」が
        # 長期金利主導（景気・インフレ期待）か、短期金利主導（日銀の利上げ観測）かを切り分ける
        x["jgb2y_chg5"] = m["jgb2y"] - m["jgb2y"].shift(5)
        x["jgb_slope_chg5"] = (m["jgb10y"] - m["jgb2y"]) - (m["jgb10y"] - m["jgb2y"]).shift(5)
        x["jgb_slope"] = m["jgb10y"] - m["jgb2y"]
        # 仮説(2026-11-23 担当1 44周目)：日本10年金利の1年高値からの距離（0に近い＝金利が高値更新中の金利ショック局面）と、
        # 長短金利差(10年-2年)の20日変化（プラス＝長期金利主導の上昇・景気期待、マイナス＝利上げ観測で短期金利主導）
        x["jgb_hi250"] = m["jgb10y"] - m["jgb10y"].rolling(250, min_periods=120).max()
        x["jgb_slope_chg20"] = x["jgb_slope"] - x["jgb_slope"].shift(20)
        x["usdjpy_ret20"] = m["usdjpy"].pct_change(20)
        x["wti_ret20"] = m["wti"].pct_change(20)
        x["sp500_ret1"] = m["sp500"].pct_change(1)
        x["sp500_ret20"] = m["sp500"].pct_change(20)
        x["nasdaq_ret5"] = m["nasdaq"].pct_change(5)
        x["us_dd60"] = m["sp500"] / m["sp500"].rolling(60, min_periods=40).max() - 1   # 仮説(14回目)：米国株の60日高値からの下落
        x["usdjpy_ret5"] = m["usdjpy"].pct_change(5)                    # 仮説(17回目)：為替の短期の急変（円高・円安ショック）
        x["jgb10y_chg1"] = m["jgb10y"].diff()                              # 仮説(53回目2周目 担当1)：金利感応度の計算用（GRIDには入れない）
        x["usdjpy_ret1"] = m["usdjpy"].pct_change(1)                    # 為替感応度の計算用（GRIDには入れない）
        x["vix_rel60"] = m["vix"] / m["vix"].rolling(60, min_periods=40).mean()   # 仮説(18回目)：VIXの60日平均に対する水準
        x["wti_ret5"] = m["wti"].pct_change(5)                             # 仮説(20回目2周目)：原油の短期の急変
        x["sp500_ret5"] = m["sp500"].pct_change(5)                         # 日本株の相対の弱さの計算用（GRIDには入れない）
        x["wti_ret1"] = m["wti"].pct_change(1)                             # 原油感応度の計算用（GRIDには入れない）
        x["vix_chg1"] = m["vix"].diff()                                    # 仮説(20回目)：VIXの1日変化（急騰後の反落＝不安のピークアウト）
        # 仮説(22回目2周目)：米10年金利の短期の急変・VIXの20日最大に対する比（市場全体の不安のピークアウト）
        x["us10y_chg5"] = m["us10y"] - m["us10y"].shift(5)
        x["vix_pk20"] = m["vix"] / m["vix"].rolling(20, min_periods=15).max()
        x["spread_chg20"] = (m["us10y"] - m["jgb10y"]) - (m["us10y"] - m["jgb10y"]).shift(20)   # 仮説(19回目)：日米10年金利差の20日変化
        # 仮説(2026-12-19 担当1 1周目)：日米10年金利差の5日変化（17周目の「日本10年金利の5日上昇」が日本固有の金利上昇か、米国につられた上昇かを切り分ける）
        x["spread_chg5"] = (m["us10y"] - m["jgb10y"]) - (m["us10y"] - m["jgb10y"]).shift(5)
        # 仮説(2026-11-22 29回目)：ドル円の20日ボラ（為替の不安定さ）・日本2年金利の20日変化（日銀の利上げ観測）
        x["fx_vol20"] = m["usdjpy"].pct_change().rolling(20, min_periods=15).std()
        x["jgb2y_chg20"] = m["jgb2y"] - m["jgb2y"].shift(20)
        # 仮説(2026-11-24 担当1 89周目)：原油の20日ボラ（商品市場の荒れ）・米10年金利の日次変化の20日ボラ（債券市場の荒れ＝MOVE指数の代わり）。1日ずらしは下で共通に行う
        x["wti_vol20"] = np.log(m["wti"].where(m["wti"] > 0)).diff().rolling(20, min_periods=15).std()
        x["rate_vol20"] = m["us10y"].diff().rolling(20, min_periods=15).std()
        # 仮説(2026-11-22 43回目)：米国のグロース偏重（ナスダック-S&P500の5日騰落の差）・ドル円の60日平均からの乖離（円高・円安の水準）
        x["ndx_spx5"] = m["nasdaq"].pct_change(5) - m["sp500"].pct_change(5)
        x["usdjpy_dev60"] = m["usdjpy"] / m["usdjpy"].rolling(60, min_periods=40).mean() - 1
        # 仮説(2026-11-22 45回目)：日米10年金利差の水準（前日）＝円キャリーの巻き戻しが起きやすい局面か
        x["rate_sp"] = m["us10y"] - m["jgb10y"]
        # 仮説(53回目7周目 担当1)：リスクオフの総合点（5日で 円高・VIX上昇・米10年金利低下・S&P500下落 の同時発生数 0〜4）と
        # その和らぎ（当日の点−直近5日の最大。マイナス=リスクオフが和らぎつつある）。前日までの確定値
        _mf = m[["usdjpy", "vix", "us10y", "sp500"]].ffill()
        _ro = ((_mf["usdjpy"].pct_change(5) < 0).astype(float) + (_mf["vix"].diff(5) > 0).astype(float)
               + (_mf["us10y"].diff(5) < 0).astype(float) + (_mf["sp500"].pct_change(5) < 0).astype(float))
        _ro = _ro.where(_mf.notna().all(axis=1) & _mf.shift(5).notna().all(axis=1))
        x["riskoff5"] = _ro
        # 仮説(2026-11-24 担当2 88周目)：米国株(S&P500)の5日実現ボラ/60日実現ボラ（米国の休場日を除いた日次騰落で計算）。
        # 1未満で小さい＝米国が異常に静か。前日までの確定値（下の1日ずらし）。速報では ≤0.7 が急落買いで3期間とも弱かった
        _spr = _sp_raw.pct_change()
        _rvr = _spr.rolling(5, min_periods=4).std() / _spr.rolling(60, min_periods=40).std()
        x["us_rv_ratio"] = _rvr.reindex(x.index).ffill() if len(_rvr) else np.nan
        x["riskoff_off"] = _ro - _ro.rolling(5, min_periods=3).max()
        # 仮説(2026-12-04 担当1 191周目)：円建て原油（WTI×ドル円）の20日騰落＝日本の輸入コストのショック（原油高と円安が重なると
        # 内需・素材の収益を圧迫）。wti_ret20・usdjpy_ret20 を別々に見るより、日本企業が実際に払う価格に近い。前日までの確定値
        x["wti_jpy_ret20"] = (m["wti"] * m["usdjpy"]).pct_change(20)
        # 仮説(2026-12-18 担当1)：期間1（2021〜22年）の弱さ＝米国の利上げ局面・米国株の下げ相場で急落後の戻りが続かなかった、への対策。
        # 米10年金利の60日変化（数か月の利上げの流れ）・1年高値からの距離（0に近い＝金利が高値更新中）・S&P500の200日線乖離（米国の長期の地合い）。前日までの確定値
        x["us10y_chg60"] = m["us10y"] - m["us10y"].shift(60)
        x["us10y_hi250"] = m["us10y"] - m["us10y"].rolling(250, min_periods=120).max()
        x["sp_dev200"] = m["sp500"] / m["sp500"].rolling(200, min_periods=150).mean() - 1
        # 仮説(2026-12-19 担当1)：米国の信用不安（社債の上乗せ金利 BAA10Y）と景気の見通し（長短金利差 T10Y2Y）。
        # 信用スプレッドが急に広がった直後（不安の最中）か、山を越えて縮み始めた（不安の和らぎ）かで、急落株の戻りが違うか。
        # 逆イールド（≤0）＝景気後退の織り込み局面（2022〜24年）、60日で急に立った（スティープ化）＝利下げ・景気後退の入口。前日までの確定値
        x["baa_lv"] = m["baa10y"]
        x["baa_chg20"] = m["baa10y"] - m["baa10y"].shift(20)
        x["baa_pk60"] = m["baa10y"] - m["baa10y"].rolling(60, min_periods=40).max()
        x["t10y2y"] = m["t10y2y"]
        x["t10y2y_chg60"] = m["t10y2y"] - m["t10y2y"].shift(60)
        # 仮説(2026-12-19 担当1 18周目・投資家心理)：VIXの期間構造（VIX/3か月VIX）。1以上＝目先の不安が先々より大きい
        # （バックワーデーション＝パニックの最中）。10日最大からの低下＝パニックの山を越えた。原油・金の変動率指数の60日平均比
        # ＝商品市場の動揺（原油ショック・換金売り）。前日までの確定値
        _ts = m["vix"] / m["vix3m"].where(m["vix3m"] > 0)
        x["vix_ts"] = _ts
        x["vix_ts_pk10"] = _ts - _ts.rolling(10, min_periods=7).max()
        x["ovx_rel60"] = m["ovx"] / m["ovx"].rolling(60, min_periods=40).mean()
        x["gvz_rel60"] = m["gvz"] / m["gvz"].rolling(60, min_periods=40).mean()
        # 仮説(2026-12-19 担当1 19周目・投資家心理)：個人の投機的なリスク選好＝ビットコインの4週騰落と12週高値からの下げ。
        # 暗号資産の急落は個人の損失・追証と重なりやすく、グロース・小型株の投げと同時に起きる。暦日で計算し日本の日付に合わせる（前日まで）
        if len(_btc) > 100:
            _bd = _btc.asfreq("D").ffill()
            _bf = pd.DataFrame({"btc_ret20": _bd.pct_change(28), "btc_dd60": _bd / _bd.rolling(84, min_periods=60).max() - 1})
            _bf = _bf.reindex(_bf.index.union(x.index)).ffill().reindex(x.index)
            x["btc_ret20"], x["btc_dd60"] = _bf["btc_ret20"], _bf["btc_dd60"]
        else:
            x["btc_ret20"] = x["btc_dd60"] = np.nan
        x["jgb10y_lv"] = m["jgb10y"]   # 担当1 2026-12-18：株式の益回り−国債金利の計算用（GRIDには入れない）
        # 日付 t には「t より前の日付」の値を使う
        x.index = x.index + pd.Timedelta(days=1)
        x = x[~x.index.duplicated(keep="last")]
        al = x.reindex(x.index.union(dates)).ffill().reindex(dates)
        ctx = ctx.join(al)
        # 仮説(2026-11-24 担当1 85周目・利用者テーマB)：前夜の米国市場＝米国の t 日（日本の判定日と同じ暦日）の値動き。
        # 米国 t 日の終値は日本時間 t+1 の朝6時ごろ確定し、t+1 の始値で買う前に分かる（t の引けの時点では未確定）。
        # 判定日 t の終値で確定する値ではないため GRID には入れず、quick_lab --combo で別枠として調べる（列名 on_ で始まる）。
        on = pd.DataFrame(index=m.index)
        on["on_spx1"] = m["sp500"].pct_change(1)
        on["on_ndx1"] = m["nasdaq"].pct_change(1)
        on["on_vix1"] = m["vix"].diff()
        on["on_fx1"] = m["usdjpy"].pct_change(1)
        on = on[~on.index.duplicated(keep="last")]
        ctx = ctx.join(on.reindex(on.index.union(dates)).ffill().reindex(dates))
    # 仮説(53回目19周目 担当1)：恐怖の割高度＝VIX(前日) − 日経225の20日実現ボラ。プラス=米国の不安が日本の実際の値動きより大きい、
    # マイナス=日本だけ実際の値動きが荒れている（日本固有の投げ）
    ctx["vix_rv_gap"] = (ctx["vix"] - ctx["nk_rv20"]) if {"vix", "nk_rv20"} <= set(ctx.columns) else np.nan
    # 仮説(53回目27周目 担当1)：NT倍率（日経225 ETF/TOPIX ETF(1306)）の20日・5日変化。プラス=値がさ株・先物主導（日経だけ強い）、
    # マイナス=日経の値がさ株が売られた（先物主導の下げ）。ETFの t 終値で確定
    _nk, _tp = _etf(q, ["1321", "13210"]), _etf(q, ["1306", "13060"])
    if _nk is not None and _tp is not None:
        _nt = (_nk["close"] / _tp["close"]).reindex(dates)
        ctx["nt_chg20"] = _nt.pct_change(20)
        ctx["nt_chg5"] = _nt.pct_change(5)
    else:
        ctx["nt_chg20"] = ctx["nt_chg5"] = np.nan
    # 仮説(2026-11-23 担当1 50周目)：銅(ETF 1693)の騰落と銅/金(1540)の比の変化（世界景気の先行指標。銅安＝景気不安の売り）。
    # 円建てETFの t 終値で確定。欠けた日は直前の値
    _cu, _au = _etf(q, ["1693", "16930"]), _etf(q, ["1540", "15400"])
    if _cu is not None:
        _cuc = _cu["close"].reindex(dates).ffill(limit=3)
        ctx["cu_ret20"] = _cuc.pct_change(20)
        ctx["cu_ret5"] = _cuc.pct_change(5)
        ctx["cu_ret1"] = _cuc.pct_change()   # 担当1 2026-12-18 7周目：銅との60日相関の計算用
        ctx["cu_au20"] = np.log(_cuc / _au["close"].reindex(dates).ffill(limit=3)).diff(20) if _au is not None else np.nan
    else:
        ctx["cu_ret20"] = ctx["cu_ret5"] = ctx["cu_au20"] = ctx["cu_ret1"] = np.nan
    # 仮説(2026-11-23 担当1 55周目)：中国株(東証上場の上証50連動ETF 1309)の20日・5日騰落（中国景気の不安＝製造業の需要の合図）。t 終値で確定。
    # 売買が少ないETFなので、欠けた日は直前の値（3日まで）
    _cn = _etf(q, ["1309", "13090"])
    if _cn is not None:
        _cnc = _cn["close"].reindex(dates).ffill(limit=3)
        ctx["cn_ret20"] = _cnc.pct_change(20)
        ctx["cn_ret5"] = _cnc.pct_change(5)
        ctx["cn_ret1"] = _cnc.pct_change(1)   # 担当1 2026-12-19：中国株との相関の計算用（GRIDには入れない）
    else:
        ctx["cn_ret20"] = ctx["cn_ret5"] = ctx["cn_ret1"] = np.nan
    ctx["month"] = ctx.index.month
    ctx["dow"] = ctx.index.dayofweek
    ctx["dom"] = ctx.index.day                                         # 仮説(2026-11-21 2回目)：月末・月初効果
    # 仮説(2026-12-02 担当1 141周目)：四半期末(3・6・9・12月末)までの暦日数（機関投資家の期末の持ち高調整・益出し売りの前後。暦で決まるので先読みではない）
    _qe = pd.DatetimeIndex(dates).to_period("Q").end_time.normalize()
    ctx["qe_days"] = (_qe - pd.DatetimeIndex(dates)).days.astype(float)
    # 仮説(2026-12-03 担当1 163周目)：公的年金の支給日(偶数月15日。土日なら直前の金曜)までの暦日数。
    # 高齢の個人投資家の手元資金が入る日の前後で、押し目買いの資金が出るか。暦で決まるので先読みではない
    _pd = []
    for _t in pd.DatetimeIndex(dates):
        _c = []
        for _k in range(0, 3):
            _y, _m = _t.year, _t.month + _k * 2 - (_t.month % 2)
            _y += (_m - 1) // 12
            _m = (_m - 1) % 12 + 1
            _d = pd.Timestamp(year=_y, month=_m, day=15)
            if _d.dayofweek >= 5:
                _d -= pd.Timedelta(days=_d.dayofweek - 4)
            _c.append(_d)
        _pd.append(min((_d - _t.normalize()).days for _d in _c if _d >= _t.normalize()))
    ctx["pen_days"] = np.array(_pd, dtype=float)
    # 仮説(2026-12-03 担当1 170周目)：米国の雇用統計（原則 毎月第1金曜。日本時間では金曜夜〜土曜未明）までの暦日数。
    # 世界の株式・為替が最も大きく動く定例の材料の前は急落株の買いが控えられ、通過後に戻りやすいか。暦で決まるので先読みではない
    def _first_fri(y, mo):
        _d = pd.Timestamp(year=y, month=mo, day=1)
        return _d + pd.Timedelta(days=(4 - _d.dayofweek) % 7)
    _nf = []
    for _t in pd.DatetimeIndex(dates).normalize():
        _f = _first_fri(_t.year, _t.month)
        if _f < _t:
            _f = _first_fri(_t.year + (_t.month == 12), _t.month % 12 + 1)
        _nf.append((_f - _t).days)
    ctx["nfp_days"] = np.array(_nf, dtype=float)
    # 仮説(2026-11-21 9回目)：連休前＝次の営業日までの暦日数（取引所の休日は事前に公表されているので先読みではない）
    ds = pd.Series(dates, index=dates)
    gapd = (ds.shift(-1) - ds).dt.days
    ctx["hol_next"] = ((gapd >= 4) | ((ctx.index.dayofweek < 4) & (gapd >= 2))).astype(float).where(gapd.notna())
    # 仮説(2026-12-03 担当1 159周目)：連休明けからの営業日数（0＝連休明け初日。休み中にたまった海外の材料を一度に織り込む売りの後か）。過去の日付だけで決まる
    _gp = (ds - ds.shift(1)).dt.days
    _ha = ((_gp >= 4) | ((ctx.index.dayofweek > 0) & (_gp >= 2))).values
    _cnt, _last = [], None
    for _i, _f in enumerate(_ha):
        if _f:
            _last = _i
        _cnt.append(np.nan if _last is None else float(_i - _last))
    ctx["hol_after"] = _cnt
    # 仮説(2026-11-23 担当1 51周目)：FOMC（米連邦公開市場委員会）の結果が判明するまで・判明してからの営業日数。
    # 日程は FRB が事前に公表する定例会合のみ（2020年3月などの臨時会合は事前に分からないので除外）。結果は米国時間の最終日の午後＝日本の翌朝に判明
    _fomc = pd.to_datetime([
        "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
        "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
        "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
        "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
        "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
        "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
        "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
        "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09"]) + pd.Timedelta(days=1)
    _fp = np.unique(np.searchsorted(dates.values, _fomc.values))     # 結果が判明した後の最初の営業日の位置
    _ix = np.arange(len(dates))
    _k = np.searchsorted(_fp, _ix, side="right")                     # _fp[_k] は t より後の最初の判明日
    _nx = np.where(_k < len(_fp), _fp[np.minimum(_k, len(_fp) - 1)] - _ix, np.nan)
    _nx = np.where(_nx > 70, np.nan, _nx)                            # 日程表の範囲外
    _pv = np.where(_k > 0, _ix - _fp[np.maximum(_k - 1, 0)], np.nan)
    ctx["fomc_next"] = _nx
    ctx["fomc_prev"] = np.where(_pv > 70, np.nan, _pv)
    # 仮説(2026-11-23 担当1 52周目)：日銀の金融政策決定会合の結果が出るまで・出てからの営業日数（FOMC と同じ「予定された政策イベント」。
    # 日銀が事前に公表する定例会合の最終日のみ。2020-03-16・2020-05-22 の臨時会合は除外。結果は最終日の日中に公表＝その日の終値で判明）
    _boj = pd.to_datetime([
        "2019-01-23", "2019-03-15", "2019-04-25", "2019-06-20", "2019-07-30", "2019-09-19", "2019-10-31", "2019-12-19",
        "2020-01-21", "2020-04-27", "2020-06-16", "2020-07-15", "2020-09-17", "2020-10-29", "2020-12-18",
        "2021-01-21", "2021-03-19", "2021-04-27", "2021-06-18", "2021-07-16", "2021-09-22", "2021-10-28", "2021-12-17",
        "2022-01-18", "2022-03-18", "2022-04-28", "2022-06-17", "2022-07-21", "2022-09-22", "2022-10-28", "2022-12-20",
        "2023-01-18", "2023-03-10", "2023-04-28", "2023-06-16", "2023-07-28", "2023-09-22", "2023-10-31", "2023-12-19",
        "2024-01-23", "2024-03-19", "2024-04-26", "2024-06-14", "2024-07-31", "2024-09-20", "2024-10-31", "2024-12-19",
        "2025-01-24", "2025-03-19", "2025-05-01", "2025-06-17", "2025-07-31", "2025-09-19", "2025-10-30", "2025-12-19",
        "2026-01-23", "2026-03-19", "2026-04-28", "2026-06-16", "2026-07-31", "2026-09-18", "2026-10-30", "2026-12-18"])
    _bp = np.unique(np.searchsorted(dates.values, _boj.values))      # 結果が出た日（その日の終値で判明）の位置
    _k = np.searchsorted(_bp, _ix, side="left")                      # _bp[_k] は t 以後の最初の結果の日
    _k2 = np.searchsorted(_bp, _ix, side="right")
    _nx = np.where(_k2 < len(_bp), _bp[np.minimum(_k2, len(_bp) - 1)] - _ix, np.nan)   # t より後の次の結果まで
    ctx["boj_next"] = np.where(_nx > 70, np.nan, _nx)
    _pv = np.where(_k2 > 0, _ix - _bp[np.maximum(_k2 - 1, 0)], np.nan)                  # 0＝当日に結果が出た
    ctx["boj_prev"] = np.where(_pv > 70, np.nan, _pv)
    # 仮説(2026-12-02 担当1 156周目)：次の大きな金融行事（日銀会合・FOMC のどちらか早い方）の結果までの営業日数（日程は事前公表）
    ctx["cb_next"] = pd.concat([pd.Series(ctx["boj_next"], index=ctx.index), pd.Series(ctx["fomc_next"], index=ctx.index)], axis=1).min(axis=1, skipna=True)
    # 仮説(2026-11-22 41回目)：SQ（毎月第2金曜）までの暦日数＝需給の節目、3月・9月末（配当の権利付き最終日）までの暦日数＝
    # 保有期間中に権利落ちを含むか。どちらも暦で事前に決まっているので先読みではない
    def _sq(y, mth):
        d = pd.Timestamp(year=y, month=mth, day=1)
        return d + pd.Timedelta(days=(4 - d.dayofweek) % 7 + 7)
    sqd, dvd, dva = [], [], []
    for t in ctx.index:
        nx = _sq(t.year, t.month)
        if nx < t.normalize():
            y2, m2 = (t.year + 1, 1) if t.month == 12 else (t.year, t.month + 1)
            nx = _sq(y2, m2)
        sqd.append((nx - t.normalize()).days)
        cands = [pd.Timestamp(year=t.year + k, month=mm, day=1) + pd.offsets.MonthEnd(0) for k in (0, 1) for mm in (3, 9)]
        dvd.append(min((c_ - t.normalize()).days for c_ in cands if c_ >= t.normalize()))
        # 仮説(2026-11-24 担当2 90周目)：直近の3月・9月の権利落ち日(月末の最終平日の1営業日前。祝日は無視)からの暦日数。
        # 0〜小さい＝権利落ち直後で、20日騰落に配当落ちの分の見かけの下げが含まれる（86周目の宿題）。暦で決まるので先読みなし
        pc_ = [pd.Timestamp(year=t.year - k, month=mm, day=1) + pd.offsets.MonthEnd(0) for k in (0, 1) for mm in (3, 9)]
        pc_ = [(c_ - pd.offsets.BDay(0) if c_.dayofweek < 5 else c_ - pd.offsets.BDay(1)) - pd.offsets.BDay(1) for c_ in pc_]
        dva.append(min((t.normalize() - c_).days for c_ in pc_ if c_ <= t.normalize()))
    ctx["sq_days"] = sqd
    # 仮説(2026-12-04 担当1 191周目)：MSCI の定期見直し（2・5・8・11月の最終営業日の引けで反映）までの暦日数。見直し前は
    # 指数連動の売買の思惑で需給がゆがみ、反映後に戻りやすいか。暦で決まるので先読みなし（祝日は無視）
    _ms = []
    for t in ctx.index:
        _c = [pd.Timestamp(year=t.year + k, month=mm, day=1) + pd.offsets.MonthEnd(0) for k in (0, 1) for mm in (2, 5, 8, 11)]
        _c = [c_ if c_.dayofweek < 5 else c_ - pd.offsets.BDay(1) for c_ in _c]
        _ms.append(min((c_ - t.normalize()).days for c_ in _c if c_ >= t.normalize()))
    ctx["msci_days"] = _ms
    ctx["div_days"] = dvd
    ctx["div_after"] = dva
    ctx.index.name = "date"
    # 2026-12-05 担当3：12/3 23時（bbb4744）以降に要因が約50列増え、Rule Lab の「ルール探索」が2〜9分で cancelled（メモリ16GB超えの形）
    # が続いていたための対策。相場全体の列（約30列）を表に合流する前に float32 にし、q もここで縮める
    # （どの列もあとの _shrink で float32 になるので、縮める時点が早まるだけ）
    q = _shrink(q)
    _f64 = [c for c in ctx.columns if ctx[c].dtype == "float64"]
    if _f64:
        ctx[_f64] = ctx[_f64].astype("float32")
    q = _ljoin(q, ctx.reset_index(), on="date", how="left")
    # --- 業種内での相対的な強さ ---
    sec = q.groupby(["date", "sector"])["ret20"].transform("median")
    q["rel_sec20"] = q["ret20"] - sec
    # --- 決算発表からの日数（発表日当日を含む過去の発表のみ） ---
    try:
        import cache
        f = cache.load("fin")
        if f is not None and "disclosed_date" in f.columns:
            f = f[["code", "disclosed_date"]].dropna().copy()
            f["code"] = f["code"].astype(str)
            f["disclosed_date"] = pd.to_datetime(f["disclosed_date"])
            f = f.drop_duplicates().sort_values("disclosed_date")
            q = _masof(q, f.rename(columns={"disclosed_date": "last_disc"}),
                              left_on="date", right_on="last_disc", by="code", direction="backward")
            q["since_disc"] = (q["date"] - q["last_disc"]).dt.days
            # 仮説(2026-11-21 14回目)：決算発表後の株価反応＝発表日前日の終値から t 終値までの騰落（発表から20日以内のみ）
            q = _sort_cd(q)
            pc = q.groupby("code", sort=False)["close"].shift(1)
            q["_pc_disc"] = pc.where(q["date"] == q["last_disc"])
            q["_pc_disc"] = q.groupby(["code", "last_disc"])["_pc_disc"].transform("first")
            q["disc_ret"] = (q["close"] / q["_pc_disc"] - 1).where(q["since_disc"] <= 20)
            q = _dropc(q, ["_pc_disc"])
            q = _dropc(q, ["last_disc"])
            # 仮説(2026-12-03 担当1 162周目)：決算発表の遅れ＝直近の発表の「期末→発表日」の日数（遅い発表は悪い知らせが多いという研究がある）。
            # 予想の修正など期末前の発表（日数<0）や大きく外れた値（>120日）は除き、同じ発表日に複数行あれば最小の日数。発表済みの値だけ（先読みなし）
            if "period_end" in cache.load("fin").columns:
                g_ = cache.load("fin")[["code", "disclosed_date", "period_end"]].dropna().copy()
                g_["code"] = g_["code"].astype(str)
                g_["disclosed_date"] = pd.to_datetime(g_["disclosed_date"])
                g_["_lag"] = (g_["disclosed_date"] - pd.to_datetime(g_["period_end"])).dt.days
                g_ = g_[(g_["_lag"] >= 0) & (g_["_lag"] <= 120)]
                g_ = g_.groupby(["code", "disclosed_date"], as_index=False)["_lag"].min().sort_values("disclosed_date")
                q = _masof(q, g_.rename(columns={"disclosed_date": "_dl_d", "_lag": "disc_lag"}),
                           left_on="date", right_on="_dl_d", by="code", direction="backward")
                q = _sort_cd(q)
                q = _dropc(q, ["_dl_d"])
    except Exception as e:
        print(f"[警告] 決算日データなし: {e}")
    # 仮説(担当2 51周目)：信用取引週末残高（需給）。急落中に個人が買い増した（信用買い残が増えた）銘柄は戻りの重し、
    # 投げ・追証で買い残が減った銘柄は戻りやすい。週末（金曜）基準の残高は通常2営業日後（火曜）に公表されるが、
    # 連休の週（GW など）は翌週金曜の公表になるため、先読みを避けて基準日+7日から使う
    q["mg_ratio"] = q["mg_long_chg4"] = q["mg_short_chg4"] = q["mg_long_d"] = q["mg_short_d"] = q["mg_long_chg12"] = q["mg_cost_gap"] = q["mg_cost_gap13"] = q["mg_short_gap"] = q["mg_due"] = q["mg_due_past"] = np.nan
    try:
        import cache
        mg = cache.load("margin")
        if mg is not None and {"code", "date", "long_margin", "short_margin"} <= set(mg.columns):
            mg = mg[["code", "date", "long_margin", "short_margin"]].dropna(subset=["date"]).copy()
            mg["code"] = mg["code"].astype(str)
            mg["date"] = pd.to_datetime(mg["date"])
            mg = mg.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
            mg["_l4"] = mg.groupby("code")["long_margin"].shift(4)
            mg["_s4"] = mg.groupby("code")["short_margin"].shift(4)
            mg["_l12"] = mg.groupby("code")["long_margin"].shift(12)   # 2026-12-03 担当1 160周目
            # 仮説(2026-12-19 担当1 12周目)：制度信用の6か月期日。22〜26週前に増えた買い残（期日が迫り決済売りが出やすい）と、
            # 27〜30週前に増えた買い残（期日を過ぎて重しが外れた）の、いまの買い残に対する割合。週末残高の公表遅れは下の _avail で吸収
            _dl = mg.groupby("code")["long_margin"].diff().clip(lower=0)
            _gd = _dl.groupby(mg["code"])
            mg["_due"] = _gd.transform(lambda x: x.shift(22).rolling(5, min_periods=3).sum())
            mg["_past"] = _gd.transform(lambda x: x.shift(27).rolling(4, min_periods=3).sum())
            # 仮説(2026-12-19 担当1 3周目)：信用買い方の推定含み損率。買い残が増えた週の終値を増加分で加重した26週の平均取得価格を推定し、
            # t の終値との差を見る（大きな含み損＝追証・投げが出尽くしたか、まだ戻り売りの重しか）。基準日の終値は基準日時点で確定
            try:
                _px = q[["code", "date", "close"]].dropna().copy()
                _px["code"] = _px["code"].astype(str)
                _px = _px.sort_values("date")
                _mm = mg.assign(_ix=mg.index).sort_values("date")
                _mm = pd.merge_asof(_mm, _px.rename(columns={"close": "_mpx"}), on="date", by="code",
                                    direction="backward", tolerance=pd.Timedelta(days=6))
                _mm = _mm.sort_values(["code", "date"])
                _inc = _mm.groupby("code")["long_margin"].diff().clip(lower=0)
                _wv = (_inc * _mm["_mpx"]).where(_mm["_mpx"].notna())
                _wn = _inc.where(_mm["_mpx"].notna())
                _sv = _wv.groupby(_mm["code"]).transform(lambda x: x.rolling(26, min_periods=8).sum())
                _sn = _wn.groupby(_mm["code"]).transform(lambda x: x.rolling(26, min_periods=8).sum())
                mg = mg.sort_values(["code", "date"])
                mg["_mcost"] = pd.Series((_sv / _sn.where(_sn > 0)).values, index=_mm["_ix"].values).reindex(mg.index)
                # 仮説(2026-12-19 担当1 4周目)：同じ推定を13週で（取得価格の窓の長さへの頑健さ）と、信用売り方の推定取得価格（売り残が増えた週で加重）
                _sv13 = _wv.groupby(_mm["code"]).transform(lambda x: x.rolling(13, min_periods=6).sum())
                _sn13 = _wn.groupby(_mm["code"]).transform(lambda x: x.rolling(13, min_periods=6).sum())
                mg["_mcost13"] = pd.Series((_sv13 / _sn13.where(_sn13 > 0)).values, index=_mm["_ix"].values).reindex(mg.index)
                _sinc = _mm.groupby("code")["short_margin"].diff().clip(lower=0)
                _swv = (_sinc * _mm["_mpx"]).where(_mm["_mpx"].notna())
                _swn = _sinc.where(_mm["_mpx"].notna())
                _ssv = _swv.groupby(_mm["code"]).transform(lambda x: x.rolling(26, min_periods=8).sum())
                _ssn = _swn.groupby(_mm["code"]).transform(lambda x: x.rolling(26, min_periods=8).sum())
                mg["_scost"] = pd.Series((_ssv / _ssn.where(_ssn > 0)).values, index=_mm["_ix"].values).reindex(mg.index)
            except Exception as _e:
                print(f"[警告] 信用買い方の取得価格の推定に失敗: {_e}")
                mg["_mcost"] = mg["_mcost13"] = mg["_scost"] = np.nan
            mg["_avail"] = mg["date"] + pd.Timedelta(days=7)
            mg = mg.drop(columns=["date"]).sort_values("_avail")
            q = _dropc(q, ["mg_ratio", "mg_long_chg4", "mg_short_chg4", "mg_long_d", "mg_short_d", "mg_long_chg12", "mg_cost_gap", "mg_cost_gap13", "mg_short_gap", "mg_due", "mg_due_past"])
            q = _masof(q, mg, left_on="date", right_on="_avail", by="code", direction="backward",
                              tolerance=pd.Timedelta(days=14))
            q = _sort_cd(q)
            _v20 = q.groupby("code", sort=False)["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
            q["mg_ratio"] = q["long_margin"] / q["short_margin"].where(q["short_margin"] > 0)
            q["mg_long_chg4"] = q["long_margin"] / q["_l4"].where(q["_l4"] > 0) - 1
            q["mg_short_chg4"] = q["short_margin"] / q["_s4"].where(q["_s4"] > 0) - 1
            q["mg_long_d"] = q["long_margin"] / _v20.where(_v20 > 0)
            # 仮説(2026-12-03 担当1 160周目)：売り残の回転日数（売り残/20日平均出来高。大きいほど買い戻しの燃料）と、買い残の12週変化（急落前からの押し目買いの積み上がり）
            q["mg_short_d"] = q["short_margin"] / _v20.where(_v20 > 0)
            q["mg_long_chg12"] = q["long_margin"] / q["_l12"].where(q["_l12"] > 0) - 1
            q["mg_due"] = (q["_due"] / q["long_margin"].where(q["long_margin"] > 0)).clip(upper=5) if "_due" in q.columns else np.nan
            q["mg_due_past"] = (q["_past"] / q["long_margin"].where(q["long_margin"] > 0)).clip(upper=5) if "_past" in q.columns else np.nan
            for _nm, _cc in (("mg_cost_gap", "_mcost"), ("mg_cost_gap13", "_mcost13"), ("mg_short_gap", "_scost")):
                q[_nm] = q["close"] / q[_cc].where(q[_cc] > 0) - 1 if _cc in q.columns else np.nan
            q = _dropc(q, ["long_margin", "short_margin", "_l4", "_s4", "_l12", "_avail", "_mcost", "_mcost13", "_scost", "_due", "_past"])
    except Exception as e:
        print(f"[警告] 信用残データなし: {e}")
    # 仮説(2026-12-19 担当2)：業種別の空売り比率（J-Quants・日次。空売りの売買代金/(空売り＋実売り)）。業種ぐるみの急落で
    # 空売りが膨らんだ業種は買い戻しの燃料が多い（戻りが速い）か、まだ売り込まれる途中か。全体(9999)との差・60日平均に対する急増も見る。
    # 先読みを避けて1営業日前までの値を使う（当日分は引け後の公表）
    q["sec_short5"] = q["sec_short_chg"] = q["sec_short_rel"] = q["mkt_short5"] = np.nan
    try:
        import cache
        sr = cache.load("short_ratio")
        lst2 = cache.load("listed")
        if sr is not None and len(sr) and lst2 is not None and {"sector33", "sector33_code"} <= set(lst2.columns):
            sr = sr[["sector33", "date", "short_ratio"]].copy()
            sr["sector33"] = sr["sector33"].astype(str).str.zfill(4)
            sr["date"] = pd.to_datetime(sr["date"])
            sr = sr.drop_duplicates(["sector33", "date"]).sort_values(["sector33", "date"])
            g_ = sr.groupby("sector33")["short_ratio"]
            sr["_s5"] = g_.transform(lambda x: x.rolling(5, min_periods=3).mean().shift(1))
            sr["_s60"] = g_.transform(lambda x: x.rolling(60, min_periods=40).mean().shift(1))
            mk = sr[sr["sector33"] == "9999"][["date", "_s5"]].rename(columns={"_s5": "mkt_short5"})
            sec = sr[sr["sector33"] != "9999"].merge(mk, on="date", how="left")
            sec["sec_short5"] = sec["_s5"]
            sec["sec_short_chg"] = sec["_s5"] / sec["_s60"].where(sec["_s60"] > 0) - 1
            sec["sec_short_rel"] = sec["_s5"] - sec["mkt_short5"]
            nm = lst2[["sector33", "sector33_code"]].dropna().drop_duplicates("sector33")
            nm["sector33_code"] = nm["sector33_code"].astype(str).str.zfill(4)
            sec = sec.merge(nm.rename(columns={"sector33": "sector", "sector33_code": "sector33"}), on="sector33", how="inner")
            sec = sec[["sector", "date", "sec_short5", "sec_short_chg", "sec_short_rel"]].drop_duplicates(["sector", "date"])
            q = _dropc(q, ["sec_short5", "sec_short_chg", "sec_short_rel", "mkt_short5"])
            q = _ljoin(q, sec, on=["sector", "date"], how="left")
            q = _ljoin(q, mk.drop_duplicates("date"), on="date", how="left")
            print(f"業種別の空売り比率 {sec['sector'].nunique()}業種 〜{sr['date'].max().date()}・付いた行 {q['sec_short5'].notna().mean()*100:.0f}%")
    except Exception as e:
        print(f"[警告] 空売り比率データなし: {e}")
        for _c in ("sec_short5", "sec_short_chg", "sec_short_rel", "mkt_short5"):
            if _c not in q.columns:
                q[_c] = np.nan
    # 仮説(2026-12-19 担当2)：大口の空売り残高（空売り残高報告：発行済株式数の0.5%以上の空売りを持つ機関ごとの報告）。
    # 機関ごとの最新の比率を足して銘柄ごとの合計にする（0.5%未満の報告＝手じまい）。急落後に大口の空売りが積み上がった銘柄は
    # 買い戻しの燃料（戻りが速い）か、下げを見込む情報を持つ売り手か。開示日の翌日から使う（先読みなし）
    q["ss_pos"] = q["ss_n"] = q["ss_chg20"] = np.nan
    try:
        import cache
        ss = cache.load("short_sale")
        if ss is not None and len(ss) and {"DiscDate", "Code", "SSName", "ShrtPosToSO"} <= set(ss.columns):
            ss = ss.copy()
            ss["Code"] = ss["Code"].astype(str)
            ss["DiscDate"] = pd.to_datetime(ss["DiscDate"])
            ss["_h"] = ss["SSName"].astype(str) + "|" + (ss["FundName"].astype(str) if "FundName" in ss.columns else "")
            ss["_r"] = pd.to_numeric(ss["ShrtPosToSO"], errors="coerce").fillna(0.0)
            ss["_r"] = ss["_r"].where(ss["_r"] >= 0.005, 0.0)
            _sk = ["Code", "_h", "DiscDate"] + (["CalcDate"] if "CalcDate" in ss.columns else [])
            ss = ss.sort_values(_sk).drop_duplicates(["Code", "_h", "DiscDate"], keep="last")
            _prev = ss.groupby(["Code", "_h"])["_r"].shift(1).fillna(0.0)
            ss["_d"] = ss["_r"] - _prev
            ss["_dn"] = (ss["_r"] > 0).astype(float) - (_prev > 0).astype(float)
            ev = ss.groupby(["Code", "DiscDate"], as_index=False)[["_d", "_dn"]].sum().sort_values(["Code", "DiscDate"])
            ev["ss_pos"] = ev.groupby("Code")["_d"].cumsum().clip(lower=0)
            ev["ss_n"] = ev.groupby("Code")["_dn"].cumsum().clip(lower=0)
            ev["_avail"] = ev["DiscDate"] + pd.Timedelta(days=1)
            ev = ev.rename(columns={"Code": "code"})[["code", "_avail", "ss_pos", "ss_n"]].sort_values("_avail")
            _st = ss["DiscDate"].min() + pd.Timedelta(days=90)   # 取得開始から90日は前からの持ち高を数えきれないので空のまま
            q = _dropc(q, ["ss_pos", "ss_n"])
            q = _masof(q, ev, left_on="date", right_on="_avail", by="code", direction="backward")
            q = _dropc(q, ["_avail"])
            _ok = q["date"] >= _st
            q["ss_pos"] = q["ss_pos"].fillna(0.0).where(_ok)
            q["ss_n"] = q["ss_n"].fillna(0.0).where(_ok)
            q = _sort_cd(q)
            q["ss_chg20"] = q["ss_pos"] - q.groupby("code", sort=False)["ss_pos"].shift(20)
            print(f"空売り残高報告 {ss['Code'].nunique()}銘柄 〜{ss['DiscDate'].max().date()}・大口の空売りがある行 {(q['ss_pos'] > 0).mean()*100:.1f}%")
    except Exception as e:
        print(f"[警告] 空売り残高報告データなし: {e}")
        for _c in ("ss_pos", "ss_n", "ss_chg20"):
            if _c not in q.columns:
                q[_c] = np.nan
    # 仮説(2026-11-25 担当1 100周目)：決算期末までの月数（季節性。期末前の配当・株主優待の権利取り、期末後の決算待ち）。
    # t までに開示された本決算(FY)の period_end の月を決算月とし、(決算月 − t の月) mod 12（0=決算月の当月）
    q["fye_months"] = np.nan
    try:
        import cache
        _fy = cache.load("fin")
        if _fy is not None and {"period_end", "period_type"} <= set(_fy.columns):
            _fy = _fy[_fy["period_type"] == "FY"][["code", "disclosed_date", "period_end"]].dropna().copy()
            _fy["code"] = _fy["code"].astype(str)
            _fy["disclosed_date"] = pd.to_datetime(_fy["disclosed_date"])
            _fy["_fym"] = pd.to_datetime(_fy["period_end"]).dt.month.astype(float)
            _fy = _fy.drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")[["code", "disclosed_date", "_fym"]]
            q = _dropc(q, ["fye_months"])
            q = _masof(q, _fy.rename(columns={"disclosed_date": "_d_fy"}),
                              left_on="date", right_on="_d_fy", by="code", direction="backward")
            q = _sort_cd(q)
            q["fye_months"] = ((q["_fym"] - q["date"].dt.month) % 12).where(q["_fym"].notna())
            q = _dropc(q, ["_d_fy", "_fym"])
    except Exception as e:
        print(f"[警告] 決算月データなし: {e}")
    # 仮説(2026-11-21 7回目)：PBR・会社予想（営業利益）の修正率（発表日当日までに開示された値のみ）
    try:
        import cache
        f = cache.load("fin")
        if f is not None and {"bps", "fc_operating_profit", "period_type"} <= set(f.columns):
            f = f[["code", "disclosed_date", "period_type", "bps", "fc_operating_profit"]].copy()
            f["code"] = f["code"].astype(str)
            f["disclosed_date"] = pd.to_datetime(f["disclosed_date"])
            f = f.sort_values(["code", "disclosed_date"])
            b = f.dropna(subset=["bps"])
            b = b[b["bps"] > 0][["code", "disclosed_date", "bps"]].drop_duplicates(["code", "disclosed_date"], keep="last")
            # 仮説(2026-11-22 46回目)：BPSの前回の決算からの変化（純資産の積み上がり＝利益の蓄積・自社株買い）。分割(±50%超)は除外
            b = b.sort_values(["code", "disclosed_date"])
            b["bps_chg"] = b.groupby("code")["bps"].pct_change()
            b.loc[b["bps_chg"].abs() > 0.5, "bps_chg"] = np.nan
            fc = f.dropna(subset=["fc_operating_profit"]).drop_duplicates(["code", "disclosed_date"], keep="last").copy()
            prev = fc.groupby("code")["fc_operating_profit"].shift(1)
            pgap = (fc["disclosed_date"] - fc.groupby("code")["disclosed_date"].shift(1)).dt.days
            ok = (fc["period_type"] != "FY") & (pgap <= 200) & (prev.abs() > 0)   # FYの発表は翌期の予想に切り替わるので除外
            fc["fc_rev"] = np.where(ok, (fc["fc_operating_profit"] - prev) / prev.abs(), np.nan)
            fc = fc.dropna(subset=["fc_rev"])[["code", "disclosed_date", "fc_rev"]]
            q = _masof(q, b.sort_values("disclosed_date").rename(columns={"disclosed_date": "d_bps"}),
                              left_on="date", right_on="d_bps", by="code", direction="backward")
            q["pbr"] = q["close"] / q["bps"]
            q = _masof(q, fc.sort_values("disclosed_date").rename(columns={"disclosed_date": "d_fc"}),
                              left_on="date", right_on="d_fc", by="code", direction="backward")
            q.loc[(q["date"] - q["d_fc"]).dt.days > 100, "fc_rev"] = np.nan   # 古い修正は使わない
            q = _dropc(q, ["d_bps", "bps", "d_fc"])
            # 仮説(2026-11-21 8回目)：会社予想に対する営業利益の進捗の上振れ・時価総額
            g0 = cache.load("fin")
            g0_ns = g0["fc_net_sales"].values if "fc_net_sales" in g0.columns else None
            g0 = g0[["code", "disclosed_date", "period_type", "operating_profit", "fc_operating_profit", "shares_outstanding"]
                    + (["net_sales"] if "net_sales" in g0.columns else [])].copy()
            g0["code"] = g0["code"].astype(str)
            g0["disclosed_date"] = pd.to_datetime(g0["disclosed_date"])
            exp = g0["period_type"].map({"1Q": 0.25, "2Q": 0.5, "3Q": 0.75})
            g0["prog_ex"] = np.where(g0["fc_operating_profit"] > 0,
                                     g0["operating_profit"] / g0["fc_operating_profit"] - exp, np.nan)
            pe = g0.dropna(subset=["prog_ex"])[["code", "disclosed_date", "prog_ex"]] \
                .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")
            q = _masof(q, pe.rename(columns={"disclosed_date": "d_pe"}),
                              left_on="date", right_on="d_pe", by="code", direction="backward")
            q.loc[(q["date"] - q["d_pe"]).dt.days > 100, "prog_ex"] = np.nan
            so = g0[g0["shares_outstanding"] > 0][["code", "disclosed_date", "shares_outstanding"]] \
                .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")
            # 仮説(2026-11-22 35回目)：発行済株式数の前回の決算からの変化（自己株式の消却＝減少、増資・転換＝増加）。分割(±50%超)は除外
            so = so.sort_values(["code", "disclosed_date"])
            so["sh_chg"] = so.groupby("code")["shares_outstanding"].pct_change()
            so.loc[so["sh_chg"].abs() > 0.5, "sh_chg"] = np.nan
            so = so.sort_values("disclosed_date")
            q = _masof(q, so.rename(columns={"disclosed_date": "d_so"}),
                              left_on="date", right_on="d_so", by="code", direction="backward")
            q["mcap"] = q["close"] * q["shares_outstanding"]
            q["turn20"] = q["tv20"] / q["mcap"].replace(0, np.nan)   # 仮説(14回目)：売買の回転率（20日平均売買代金/時価総額）
            q["turn_pre"] = q["tv_pre"] / q["mcap"].replace(0, np.nan) if "tv_pre" in q.columns else np.nan   # 仮説(2026-12-02 担当1 154周目)：急落前の平常時の回転率
            q = _dropc(q, ["d_pe", "d_so", "shares_outstanding"])
            # 仮説(2026-11-21 12回目)：予想営業利益の利回り（会社予想の営業利益/時価総額）・予想営業利益率（営業利益/売上）
            fz = g0[["code", "disclosed_date", "fc_operating_profit"]].copy()
            fz["fc_ns"] = g0_ns if g0_ns is not None else np.nan
            fz = fz.dropna(subset=["fc_operating_profit"]).drop_duplicates(["code", "disclosed_date"], keep="last")                 .sort_values("disclosed_date").rename(columns={"disclosed_date": "d_fz", "fc_operating_profit": "fc_op_now"})
            q = _masof(q, fz, left_on="date", right_on="d_fz", by="code", direction="backward")
            old = (q["date"] - q["d_fz"]).dt.days > 200
            q["op_yield"] = (q["fc_op_now"] / q["mcap"].replace(0, np.nan)).where(~old)
            q["fc_margin"] = (q["fc_op_now"] / q["fc_ns"].where(q["fc_ns"] > 0)).where(~old)
            # 仮説(2026-11-22 52回目)：予想売上高の利回り（会社予想の売上高/時価総額＝PSRの逆数。赤字でも測れる割安さ）
            q["sales_yld"] = (q["fc_ns"].where(q["fc_ns"] > 0) / q["mcap"].replace(0, np.nan)).where(~old)
            q = _dropc(q, ["d_fz", "fc_op_now", "fc_ns"])
            # 2026-12-03 利用者の依頼（研究②の最低限のリスク除外）：本業の赤字・債務超過・信用の急落を避ける。
            #   biz_ok ：直近の決算の営業利益（累計）がプラス、会社予想を出していればそれもプラス（200日より古い決算しか無ければ不明＝除外）
            #   bps_ok ：直近の決算の1株純資産がマイナスでない（債務超過でない。マイナスの決算も含めて最新の値で判定）
            #   safe2  ：上の2つ＋直近60営業日に1日で-15%以下の急落が無い（不祥事・信用失墜・悪材料の代わりの目安）
            #   いずれも t 以前に公表済みの決算と t の終値までで判定（先読みなし）
            # 決算の行ごとに欠けている項目があるので（四半期は1株純資産なし・予想なしの会社など）、項目ごとに「直近で値のある行」を使う
            for _col, _nm in (("operating_profit", "rk_op"), ("fc_operating_profit", "rk_fc")):
                _x = g0.dropna(subset=[_col])[["code", "disclosed_date", _col]].drop_duplicates(["code", "disclosed_date"], keep="last")                     .sort_values("disclosed_date").rename(columns={"disclosed_date": "d_" + _nm, _col: _nm})
                q = _masof(q, _x, left_on="date", right_on="d_" + _nm, by="code", direction="backward")
            # 本業の利益：直近200日以内の決算の営業利益がプラス、かつ会社予想が出ていればそれもプラス（予想を出さない会社は実績だけで判定）
            _op_ok = ((q["rk_op"] > 0) & ((q["date"] - q["d_rk_op"]).dt.days <= 200)) |                      (q["rk_op"].isna() & (q["rk_fc"] > 0) & ((q["date"] - q["d_rk_fc"]).dt.days <= 400))   # 営業利益を出さない会社（IFRSの一部など）は予想で
            _fc_ok = ~((q["rk_fc"] <= 0) & ((q["date"] - q["d_rk_fc"]).dt.days <= 400))
            q["biz_ok"] = (_op_ok & _fc_ok).astype(float)
            bk = f.dropna(subset=["bps"])[["code", "disclosed_date", "bps"]].drop_duplicates(["code", "disclosed_date"], keep="last")                 .sort_values("disclosed_date").rename(columns={"disclosed_date": "d_bk", "bps": "bps_last"})
            q = _masof(q, bk, left_on="date", right_on="d_bk", by="code", direction="backward")
            q["bps_ok"] = (~(q["bps_last"] <= 0)).astype(float)   # 直近の1株純資産がマイナス（債務超過）なら除外
            _r1 = q.groupby("code", sort=False)["close"].pct_change()
            _cr = (_r1 <= -0.15).astype(float).groupby(q["code"], sort=False).transform(lambda x: x.rolling(60, min_periods=1).max())
            q["safe2"] = ((q["biz_ok"] == 1) & (q["bps_ok"] == 1) & (_cr == 0)).astype(float)
            q = _dropc(q, ["d_rk_op", "rk_op", "d_rk_fc", "rk_fc", "d_bk", "bps_last"])
            del _r1, _cr, _op_ok, _fc_ok
            # 仮説(2026-11-21 15回目)：今期見通しの伸び＝直近の会社予想営業利益/直近の本決算(FY)の営業利益実績 − 1
            fya = g0[(g0["period_type"] == "FY") & (g0["operating_profit"] > 0)][["code", "disclosed_date", "operating_profit"]]                 .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")                 .rename(columns={"disclosed_date": "d_fya", "operating_profit": "fy_op"})
            fcz = g0.dropna(subset=["fc_operating_profit"])[["code", "disclosed_date", "fc_operating_profit"]]                 .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")                 .rename(columns={"disclosed_date": "d_fcz", "fc_operating_profit": "fc_op_g"})
            q = _masof(q, fya, left_on="date", right_on="d_fya", by="code", direction="backward")
            q = _masof(q, fcz, left_on="date", right_on="d_fcz", by="code", direction="backward")
            okg = ((q["date"] - q["d_fya"]).dt.days <= 300) & ((q["date"] - q["d_fcz"]).dt.days <= 200) & (q["d_fcz"] >= q["d_fya"] - pd.Timedelta(days=45))
            q["fc_growth"] = (q["fc_op_g"] / q["fy_op"] - 1).where(okg)
            q = _dropc(q, ["d_fya", "fy_op", "d_fcz", "fc_op_g"])
            # 仮説(2026-11-21 13回目)：売上の進捗率の上振れ＝累計売上/会社予想の売上 − 標準進捗（利益より振れが小さい）
            gs = cache.load("fin")
            if {"net_sales", "fc_net_sales"} <= set(gs.columns):
                gs = gs[["code", "disclosed_date", "period_type", "net_sales", "fc_net_sales"]].copy()
                gs["code"] = gs["code"].astype(str)
                gs["disclosed_date"] = pd.to_datetime(gs["disclosed_date"])
                exs = gs["period_type"].map({"1Q": 0.25, "2Q": 0.5, "3Q": 0.75})
                gs["sales_prog"] = np.where(gs["fc_net_sales"] > 0, gs["net_sales"] / gs["fc_net_sales"] - exs, np.nan)
                sp = gs.dropna(subset=["sales_prog"])[["code", "disclosed_date", "sales_prog"]]                     .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")
                q = _masof(q, sp.rename(columns={"disclosed_date": "d_sp"}),
                                  left_on="date", right_on="d_sp", by="code", direction="backward")
                q.loc[(q["date"] - q["d_sp"]).dt.days > 100, "sales_prog"] = np.nan
                q = _dropc(q, ["d_sp"])
            # 仮説(2026-12-04 担当1 192周目)：営業利益の進捗率の上振れ＝累計営業利益/会社予想の営業利益 − 標準進捗と、
            # 利益の進捗−売上の進捗（プラス＝利益率が会社の想定より良い＝予想の上方修正の余地）。発表日当日までの値のみ
            go = cache.load("fin")
            if {"operating_profit", "fc_operating_profit", "net_sales", "fc_net_sales"} <= set(go.columns):
                go = go[["code", "disclosed_date", "period_type", "operating_profit", "fc_operating_profit", "net_sales", "fc_net_sales"]].copy()
                go["code"] = go["code"].astype(str)
                go["disclosed_date"] = pd.to_datetime(go["disclosed_date"])
                exo = go["period_type"].map({"1Q": 0.25, "2Q": 0.5, "3Q": 0.75})
                go["op_prog"] = np.where(go["fc_operating_profit"] > 0, go["operating_profit"] / go["fc_operating_profit"] - exo, np.nan)
                go["op_prog"] = go["op_prog"].clip(-1, 1)
                _sp2 = np.where(go["fc_net_sales"] > 0, go["net_sales"] / go["fc_net_sales"] - exo, np.nan)
                go["prog_gap"] = (go["op_prog"] - _sp2).clip(-1, 1)
                op_ = go.dropna(subset=["op_prog"])[["code", "disclosed_date", "op_prog", "prog_gap"]] \
                    .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date")
                q = _masof(q, op_.rename(columns={"disclosed_date": "d_op"}),
                           left_on="date", right_on="d_op", by="code", direction="backward")
                q.loc[(q["date"] - q["d_op"]).dt.days > 100, ["op_prog", "prog_gap"]] = np.nan
                q = _dropc(q, ["d_op"])
            if "op_prog" not in q.columns:
                q["op_prog"] = q["prog_gap"] = np.nan
            # 仮説(2026-11-21 19回目2周目)：営業利益の前年同期比（同じ四半期区分の約1年前の開示と比較、発表日当日までの値のみ）
            gy = g0[["code", "disclosed_date", "period_type", "operating_profit"]].dropna(subset=["operating_profit"])                 .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date").copy()
            gy["d_prev"] = gy["disclosed_date"] - pd.Timedelta(days=365)
            py_ = gy[["code", "period_type", "disclosed_date", "operating_profit"]].rename(
                columns={"disclosed_date": "d_py", "operating_profit": "op_py"}).sort_values("d_py")
            gy = pd.merge_asof(gy.sort_values("d_prev"), py_, left_on="d_prev", right_on="d_py",
                               by=["code", "period_type"], direction="nearest", tolerance=pd.Timedelta(days=60))
            gy["op_yoy"] = np.where(gy["op_py"] > 0, gy["operating_profit"] / gy["op_py"] - 1, np.nan)
            gy = gy.dropna(subset=["op_yoy"])[["code", "disclosed_date", "op_yoy"]].sort_values("disclosed_date")
            q = _masof(q, gy.rename(columns={"disclosed_date": "d_yoy"}),
                              left_on="date", right_on="d_yoy", by="code", direction="backward")
            q.loc[(q["date"] - q["d_yoy"]).dt.days > 100, "op_yoy"] = np.nan
            q = _dropc(q, ["d_yoy"])
            # 仮説(2026-11-21 22回目3周目)：売上高の前年同期比（営業利益と同じ方法。発表日当日までの値のみ）
            if "net_sales" not in g0.columns:
                g0["net_sales"] = np.nan
            gs2 = g0[["code", "disclosed_date", "period_type", "net_sales"]].dropna(subset=["net_sales"])                 .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date").copy()
            gs2["d_prev"] = gs2["disclosed_date"] - pd.Timedelta(days=365)
            ps_ = gs2[["code", "period_type", "disclosed_date", "net_sales"]].rename(
                columns={"disclosed_date": "d_py", "net_sales": "ns_py"}).sort_values("d_py")
            gs2 = pd.merge_asof(gs2.sort_values("d_prev"), ps_, left_on="d_prev", right_on="d_py",
                                by=["code", "period_type"], direction="nearest", tolerance=pd.Timedelta(days=60))
            gs2["sales_yoy"] = np.where(gs2["ns_py"] > 0, gs2["net_sales"] / gs2["ns_py"] - 1, np.nan)
            gs2 = gs2.dropna(subset=["sales_yoy"])[["code", "disclosed_date", "sales_yoy"]].sort_values("disclosed_date")
            q = _masof(q, gs2.rename(columns={"disclosed_date": "d_syoy"}),
                              left_on="date", right_on="d_syoy", by="code", direction="backward")
            q.loc[(q["date"] - q["d_syoy"]).dt.days > 100, "sales_yoy"] = np.nan
            q = _dropc(q, ["d_syoy"])
            # 仮説(2026-11-22 29回目)：営業利益率の前年同期比の変化（%pt。同じ四半期区分の約1年前の開示と比較、発表日当日までの値のみ）
            gm = g0[["code", "disclosed_date", "period_type", "operating_profit", "net_sales"]].dropna(subset=["operating_profit", "net_sales"])                 .drop_duplicates(["code", "disclosed_date"], keep="last").sort_values("disclosed_date").copy()
            gm = gm[gm["net_sales"] > 0]
            gm["opm"] = gm["operating_profit"] / gm["net_sales"]
            gm["d_prev"] = gm["disclosed_date"] - pd.Timedelta(days=365)
            pm_ = gm[["code", "period_type", "disclosed_date", "opm"]].rename(
                columns={"disclosed_date": "d_pm", "opm": "opm_py"}).sort_values("d_pm")
            gm = pd.merge_asof(gm.sort_values("d_prev"), pm_, left_on="d_prev", right_on="d_pm",
                               by=["code", "period_type"], direction="nearest", tolerance=pd.Timedelta(days=60))
            gm["opm_chg"] = gm["opm"] - gm["opm_py"]
            gm = gm.dropna(subset=["opm_chg"])[["code", "disclosed_date", "opm_chg"]].sort_values("disclosed_date")
            q = _masof(q, gm.rename(columns={"disclosed_date": "d_opm"}),
                              left_on="date", right_on="d_opm", by="code", direction="backward")
            q.loc[(q["date"] - q["d_opm"]).dt.days > 100, "opm_chg"] = np.nan
            q = _dropc(q, ["d_opm"])
    except Exception as e:
        print(f"[警告] PBR・予想修正なし: {e}")
    # 仮説(2026-11-21 7回目)：業種ローテーション＝業種全体の20日騰落（中央値）
    q = _shrink(q)   # 2026-12-05 担当3：決算・信用残などの合流列（float64）をここで縮め、後半のメモリの山を下げる
    q["sec20"] = q.groupby(["date", "sector"])["ret20"].transform("median")
    # 仮説(2026-12-04 担当1 197周目)：業種のローテーションの強さ＝33業種の20日騰落（中央値）の順位と、その20営業日前の順位の相関
    # （マイナス＝主役の業種が入れ替わった、プラス＝同じ業種が勝ち続け・負け続け）。急落が「資金の移動」によるものか、
    # 「同じ業種の売りが続いている」ものかを見る。t の終値までで確定
    try:
        _sw = q[q["sector"] != "不明"].groupby(["date", "sector"])["ret20"].median().unstack().sort_index()
        _rk = _sw.rank(axis=1)
        _rot = _rk.apply(lambda r: r.corr(_rk.shift(20).loc[r.name]) if r.notna().sum() >= 10 else np.nan, axis=1)
        q["sec_rot20"] = q["date"].map(_rot)
        q["sec_rot_chg"] = q["date"].map(_rot - _rot.rolling(20, min_periods=10).mean())
    except Exception:
        q["sec_rot20"] = q["sec_rot_chg"] = np.nan
    # 仮説(2026-11-21 8回目)：業種全体の5日騰落（売られた業種の短期の戻り）
    q["sec5"] = q.groupby(["date", "sector"])["ret5"].transform("median")
    # 仮説(2026-11-21 10回目)：業種内の20日騰落のばらつき・業種の勢いの変化（20日前の業種騰落との差）
    q["sec_disp20"] = q.groupby(["date", "sector"])["ret20"].transform("std")
    sd = q.groupby(["sector", "date"])["sec20"].first().groupby(level=0).shift(20).rename("sec20_prev").reset_index()
    q = _ljoin(q, sd, on=["sector", "date"], how="left")
    q["sec_turn"] = q["sec20"] - q["sec20_prev"]
    # 仮説(2026-11-21 20回目)：業種ぐるみの急落＝同じ業種で20日騰落が-15%以下の銘柄の割合
    # 仮説(2026-11-21 20回目2周目)：業種全体のその日の騰落（中央値）＝業種の反発初日・続落
    q["sec_ret1"] = q.groupby(["date", "sector"])["ret1"].transform("median")
    # 仮説(2026-11-21 20回目3周目)：業種全体・市場全体の出来高の急増（出来高倍率の中央値）＝投げ売りの集中
    q["sec_vratio"] = q.groupby(["date", "sector"])["vratio"].transform("median")
    q["mkt_vratio"] = q.groupby("date")["vratio"].transform("median")
    q["sec_crash"] = (q["ret20"] <= -0.15).astype(float).where(q["ret20"].notna()).groupby([q["date"], q["sector"]]).transform("mean")
    # 仮説(2026-11-21 22回目)：業種ぐるみの急落の進み方＝同業種の急落割合の5日変化、20日の最大に対する現在の比（ピークアウト）
    scs = q.groupby(["sector", "date"])["sec_crash"].first().sort_index()
    scg = scs.groupby(level=0)
    scmax = scg.transform(lambda z: z.rolling(20, min_periods=10).max())
    sc = pd.DataFrame({"sec_crash_chg5": scs - scg.shift(5),
                       "sec_crash_pk": scs / scmax.replace(0, np.nan)}).reset_index()
    q = _ljoin(q, sc, on=["sector", "date"], how="left")
    # 仮説(2026-11-21 22回目4周目)：急落が広がった業種の割合（同業種の急落割合≥15%の業種数/全業種数）＝相場全体の売られ方の広さ
    q["sec_wide"] = (scs >= 0.15).astype(float).where(scs.notna()).groupby(level=1).mean().reindex(q["date"]).values
    # 仮説(2026-11-21 22回目)：業種の大型株（時価総額上位3銘柄）の5日騰落の平均＝業種の主力株が先に戻り始めたか
    if "mcap" in q.columns:
        rk = q.groupby(["date", "sector"])["mcap"].rank(ascending=False, method="first")
        q["sec_big5"] = q["ret5"].where(rk <= 3).groupby([q["date"], q["sector"]]).transform("mean")
        q["big_gap5"] = q["sec_big5"] - q["ret5"]
    q = _dropc(q, ["sec20_prev"])
    # 仮説(2026-11-21 9回目)：市場との連動（60日ベータ）・為替感応度（円安と株価の60日相関）
    q = _sort_cd(q)
    gc = q["code"]

    def _roll(s):
        return s.groupby(gc).transform(lambda z: z.rolling(60, min_periods=40).mean())
    x1 = q["ret1"]
    m1 = q.groupby("date")["ret1"].transform("median")
    cov = _roll(x1 * m1) - _roll(x1) * _roll(m1)
    var = _roll(m1 * m1) - _roll(m1) ** 2
    q["beta60"] = cov / var.replace(0, np.nan)
    # 仮説(53回目19周目 担当1)：上げの日・下げの日に分けたベータ（市場の中央値が上げた日/下げた日だけで回帰、60日・各15日以上）と
    # その差（プラス=下げには鈍く上げには敏感＝反発の恩恵を受けやすい）、直近20日の市場が上げた日の超過騰落の平均（戻る日の強さ）
    def _rollc(s, w=60, mp=15):
        return s.groupby(gc).transform(lambda z: z.rolling(w, min_periods=mp).mean())
    for _nm, _mk in (("beta_up60", m1 > 0), ("beta_dn60", m1 < 0)):
        _ok = _mk & x1.notna()
        _xa, _ma = x1.where(_ok), m1.where(_ok)
        _cv = _rollc(_xa * _ma) - _rollc(_xa) * _rollc(_ma)
        _vr = _rollc(_ma * _ma) - _rollc(_ma) ** 2
        q[_nm] = (_cv / _vr.where(_vr > 1e-8)).clip(-3, 5)
    q["beta_asym"] = q["beta_up60"] - q["beta_dn60"]
    # 仮説(担当2 56周目)：日経225寄りの度合い＝日次騰落を TOPIX ETF の騰落と「日経225 ETF − TOPIX ETF」の騰落の差で
    # 2変数回帰したときの、差への60日の感応度（TOPIXの動きを除いた後も日経225と一緒に動く＝値がさ・先物の影響を受ける銘柄）。
    # 先物・指数の売りで一緒に売られた分は戻りやすいか。nt_dn5：日経225−TOPIX の5日累計の騰落差。ETF の t 終値で確定
    q["nk_beta"] = q["nt_dn5"] = q["nk_beta120"] = q["nt_vol60"] = q["nk_tail20"] = np.nan
    _e_nk, _e_tp = _etf(q, ["1321", "13210"]), _etf(q, ["1306", "13060"])
    if _e_nk is not None and _e_tp is not None:
        _tr = _e_tp["close"].sort_index().pct_change()
        _sr = _e_nk["close"].sort_index().pct_change() - _tr
        _T, _S = q["date"].map(_tr), q["date"].map(_sr)
        _mT, _mS, _mR = _roll(_T), _roll(_S), _roll(x1)
        _cTS = _roll(_T * _S) - _mT * _mS
        _vT, _vS = _roll(_T * _T) - _mT ** 2, _roll(_S * _S) - _mS ** 2
        _cRT, _cRS = _roll(x1 * _T) - _mR * _mT, _roll(x1 * _S) - _mR * _mS
        _den = (_vT * _vS - _cTS ** 2)
        q["nk_beta"] = ((_cRS * _vT - _cRT * _cTS) / _den.where(_den.abs() > 1e-14)).clip(-5, 5)
        q["nt_dn5"] = q["date"].map(_sr.rolling(5, min_periods=5).sum())
        # 仮説(担当2 136周目)：5年分で日経寄りの上乗せは期間を追って大きくなった（+0/+3/+8pt）。感応度が効くのは
        # 日経225とTOPIXの差が大きく動く相場のはず。nt_vol60＝差の日次騰落の60日標準偏差（市場全体・t 終値で確定）、
        # nk_tail20＝日経寄り×差の20日累計（日経寄りの銘柄が差の下げでどれだけ巻き込まれたか。マイナス＝巻き込まれ）
        q["nt_vol60"] = q["date"].map(_sr.rolling(60, min_periods=40).std())
        q["nk_tail20"] = q["nk_beta"] * q["date"].map(_sr.rolling(20, min_periods=15).sum())
        # 担当2 60周目：同じ感応度の120日版（手元8か月で 30日・60日・相関版のどれでも効き、120日が最も強かった）
        def _r120(z):
            return z.groupby(gc).transform(lambda w: w.rolling(120, min_periods=80).mean())
        _mT, _mS, _mR = _r120(_T), _r120(_S), _r120(x1)
        _cTS = _r120(_T * _S) - _mT * _mS
        _vT, _vS = _r120(_T * _T) - _mT ** 2, _r120(_S * _S) - _mS ** 2
        _cRT, _cRS = _r120(x1 * _T) - _mR * _mT, _r120(x1 * _S) - _mR * _mS
        _den = (_vT * _vS - _cTS ** 2)
        q["nk_beta120"] = ((_cRS * _vT - _cRT * _cTS) / _den.where(_den.abs() > 1e-14)).clip(-5, 5)
        del _T, _S, _mT, _mS, _mR, _cTS, _vT, _vS, _cRT, _cRS, _den
    else:
        q["nk_beta120"] = np.nan
    q["up_day_xs20"] = _rollc((x1 - m1).where((m1 > 0) & x1.notna()), 20, 5)
    # 仮説(53回目20周目 担当1)：下げた日の超過騰落の平均（下げの日に余計に売られたか）、上げの日−下げの日の差、
    # 業種内の up_day_xs20 の中央値（業種ぐるみで戻っていないか）と銘柄−業種の差
    q["dn_day_xs20"] = _rollc((x1 - m1).where((m1 < 0) & x1.notna()), 20, 5)
    q["updn_xs20"] = q["up_day_xs20"] - q["dn_day_xs20"]
    q["sec_up_xs20"] = q.groupby(["date", "sector"])["up_day_xs20"].transform("median")
    q["up_xs_rel"] = q["up_day_xs20"] - q["sec_up_xs20"]
    if "usdjpy_ret1" in q.columns:
        ok = x1.notna() & q["usdjpy_ret1"].notna()
        xa, fa = x1.where(ok), q["usdjpy_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["fx_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        # 仮説(2026-11-22 53回目2周目 担当1)：為替の追い風・向かい風＝為替感応度×ドル円の20日変化（マイナス=為替の動きで売られた）
        if "usdjpy_ret20" in q.columns:
            q["fx_tail20"] = q["fx_corr60"] * q["usdjpy_ret20"]
        # 仮説(53回目3周目 担当1)：短期(5日)の為替の追い風
        if "usdjpy_ret5" in q.columns:
            q["fx_tail5"] = q["fx_corr60"] * q["usdjpy_ret5"]
    # 仮説(2026-11-22 53回目14周目 担当1)：金の追い風＝金(ETF)との60日相関×金の20日騰落（安全資産と連動する銘柄か）
    if {"gold_ret1", "gold_ret20"} <= set(q.columns):
        ok = x1.notna() & q["gold_ret1"].notna()
        xa, fa = x1.where(ok), q["gold_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["gold_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        q["gold_tail20"] = q["gold_corr60"] * q["gold_ret20"]
    else:
        q["gold_corr60"] = q["gold_tail20"] = np.nan
    # 仮説(2026-11-25 担当1 100周目)：恐怖への感応度（VIX の前日の1日変化との60日相関。マイナス=不安が強まると売られる銘柄）と
    # 恐怖の向かい風＝感応度×VIXの5日変化（マイナス=不安の高まりで売られた分）。不安で売られた分は不安が引けば戻るか。VIX は1日ずらし済み
    if {"vix_chg1", "vix_chg5"} <= set(q.columns):
        ok = x1.notna() & q["vix_chg1"].notna()
        xa, fa = x1.where(ok), q["vix_chg1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["vix_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        q["vix_tail5"] = q["vix_corr60"] * q["vix_chg5"]
    else:
        q["vix_corr60"] = q["vix_tail5"] = np.nan
    # 仮説(2026-11-22 53回目2周目 担当1)：金利感応度（日本10年金利の前日の変化との60日相関）と金利の追い風＝感応度×10年金利の20日変化
    if "jgb10y_chg1" in q.columns:
        ok = x1.notna() & q["jgb10y_chg1"].notna()
        xa, fa = x1.where(ok), q["jgb10y_chg1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["rate_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        if "jgb10y_chg20" in q.columns:
            q["rate_tail20"] = q["rate_corr60"] * q["jgb10y_chg20"]
        # 仮説(2026-12-19 担当1 1周目)：短期の金利の追い風＝金利感応度×10年金利の5日変化（金利上昇の効果が銘柄の金利感応度で強まるか＝銘柄の性質か時機か）
        if "jgb10y_chg5" in q.columns:
            q["rate_tail5"] = q["rate_corr60"] * q["jgb10y_chg5"]
    # 仮説(2026-11-23 担当2 42周目)：市場全体（日次騰落の中央値）と 日本10年金利の変化・ドル円 の60日相関（株と金利・為替の
    # 連動の局面）と、その20日相関−60日相関（連動の変わり目）。外部指標は前日までの確定値。t 終値時点で確定
    for _nm, _col in (("rate", "jgb10y_chg1"), ("fx", "usdjpy_ret1")):
        if _col in q.columns:
            _mr = q.groupby("date")["ret1"].median().sort_index()
            _ex = q.groupby("date")[_col].first().reindex(_mr.index)
            _c60 = _mr.rolling(60, min_periods=40).corr(_ex)
            _c20 = _mr.rolling(20, min_periods=15).corr(_ex)
            q[f"mkt_{_nm}_corr60"] = q["date"].map(_c60)
            q[f"mkt_{_nm}_corr_chg"] = q["date"].map(_c20 - _c60)
        else:
            q[f"mkt_{_nm}_corr60"] = q[f"mkt_{_nm}_corr_chg"] = np.nan
    # 仮説(2026-11-22 33回目)：前夜の米国株(S&P500)との60日相関（外需・米国連動株か）。sp500_ret1 は前日までの確定値
    if "sp500_ret1" in q.columns:
        ok = x1.notna() & q["sp500_ret1"].notna()
        xa, fa = x1.where(ok), q["sp500_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["us_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        # 仮説(53回目5周目 担当1)：米国株の追い風＝米国株との相関×S&P500の20日騰落（前日までの確定値）
        q["us_tail20"] = q["us_corr60"] * q["sp500_ret20"] if "sp500_ret20" in q.columns else np.nan
        # 仮説(2026-12-19 担当1 21周目)：米国株との連動の最近の変化（20日相関−60日相関）。プラス＝最近になって米国株につられて
        # 動き出した（世界的な売りに巻き込まれた）、マイナス＝米国から切り離されて国内要因で動いている。前日までの確定値
        _c20 = _rollc(xa * fa, 20, 15) - _rollc(xa, 20, 15) * _rollc(fa, 20, 15)
        _s20 = ((_rollc(xa * xa, 20, 15) - _rollc(xa, 20, 15) ** 2).clip(lower=0) * (_rollc(fa * fa, 20, 15) - _rollc(fa, 20, 15) ** 2).clip(lower=0)) ** 0.5
        q["us_corr_chg"] = (_c20 / _s20.replace(0, np.nan)).clip(-1, 1) - q["us_corr60"]
        del _c20, _s20
    else:
        q["us_corr60"] = np.nan
        q["us_tail20"] = np.nan
        q["us_corr_chg"] = np.nan
    # 仮説(2026-11-22 38回目)：前日の原油(WTI)との60日相関（原油高で売られる/買われる銘柄か）。wti_ret1 は前日までの確定値
    if "wti_ret1" in q.columns:
        ok = x1.notna() & q["wti_ret1"].notna()
        xa, fa = x1.where(ok), q["wti_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["oil_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        # 仮説(53回目3周目 担当1)：原油の追い風＝原油との相関×WTIの20日騰落（前日までの確定値）
        q["oil_tail20"] = q["oil_corr60"] * q["wti_ret20"] if "wti_ret20" in q.columns else np.nan
    else:
        q["oil_corr60"] = np.nan
        q["oil_tail20"] = np.nan
    # 仮説(2026-12-18 担当1 7周目)：銅(ETF 1693)の日次騰落との60日相関（世界景気に連動する銘柄か。原油相関の別の測り方。
    # 東証の円建てETFなので同じ日の終値どうし、t 終値で確定）。急落の軸の中で原油相関・銅相関の高い銘柄ほど戻る（速報）
    if "cu_ret1" in q.columns and q["cu_ret1"].notna().any():
        ok = x1.notna() & q["cu_ret1"].notna()
        xa, fa = x1.where(ok), q["cu_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["cu_corr60"] = cxy / (sx * sf).replace(0, np.nan)
    else:
        q["cu_corr60"] = np.nan
    # 仮説(2026-12-19 担当1 23周目)：中国株(上証50 ETF 1309)の日次騰落との60日相関（中国景気・インバウンドに連動する銘柄か）。
    # 米国株との相関が低い銘柄の急落ほど戻る（20〜22周目）ので、中国との連動でも同じかを見る。東証のETFなので同じ日の終値どうし
    if "cn_ret1" in q.columns and q["cn_ret1"].notna().any():
        ok = x1.notna() & q["cn_ret1"].notna() & (q["cn_ret1"] != 0)
        xa, fa = x1.where(ok), q["cn_ret1"].where(ok)
        cxy = _roll(xa * fa) - _roll(xa) * _roll(fa)
        sx = (_roll(xa * xa) - _roll(xa) ** 2).clip(lower=0) ** 0.5
        sf = (_roll(fa * fa) - _roll(fa) ** 2).clip(lower=0) ** 0.5
        q["cn_corr60"] = cxy / (sx * sf).replace(0, np.nan)
        q["sec_cn_corr"] = q.groupby(["date", "sector"])["cn_corr60"].transform("median") if "sector" in q.columns else np.nan
    else:
        q["cn_corr60"] = q["sec_cn_corr"] = np.nan
    # 仮説(2026-11-21 19回目)：市場要因を除いた20日騰落＝20日騰落 − 60日ベータ×市場全体の20日騰落（個別の悪材料による下げ）
    q["idio20"] = q["ret20"] - q["beta60"].clip(-1, 3) * q["mkt20"]
    # 仮説(53回目9周目 担当1)：下げの原因の割合＝20日の下げ(≤-5%の銘柄のみ)のうち 市場(ベータ×市場の20日騰落)・業種(業種の20日騰落の中央値)で説明できる割合
    _dn20 = q["ret20"].where(q["ret20"] <= -0.05)
    q["mkt_share"] = (q["beta60"].clip(-1, 3) * q["mkt20"] / _dn20).clip(-1, 2)
    q["sec_share"] = ((q["ret20"] - q["rel_sec20"]) / _dn20).clip(-1, 2) if "rel_sec20" in q.columns else np.nan
    # 仮説(2026-11-21 19回目)：市場全体の投げ売り度＝20日騰落が-20%以下の銘柄の割合（t 終値で確定）
    q["frac_crash"] = (q["ret20"] <= -0.2).astype(float).where(q["ret20"].notna()).groupby(q["date"]).transform("mean")
    return _sort_cd(q)


INV_COLS = (("frgn", "FrgnBal", "海外投資家"), ("ind", "IndBal", "個人"), ("trst", "TrstBnkBal", "信託銀行(年金など)"),
            ("busco", "BusCoBal", "事業法人(自社株買いなど)"))


def investor_weekly():
    """投資部門別売買状況（週次）をプライム（2022/4より前は東証1部）の1本にし、買い越し額÷売買代金合計を返す。無ければ None"""
    try:
        import cache
        inv = cache.load("investor")
    except Exception:
        inv = None
    if inv is None or len(inv) == 0:
        return None
    inv = inv.copy()
    inv["EnDate"] = pd.to_datetime(inv["EnDate"]); inv["PubDate"] = pd.to_datetime(inv["PubDate"])
    pr = inv[inv["Section"] == "TSEPrime"]
    old = inv[(inv["Section"] == "TSE1st") & (inv["EnDate"] < (pr["EnDate"].min() if len(pr) else pd.Timestamp("2100-01-01")))]
    w = pd.concat([old, pr]).drop_duplicates("EnDate", keep="last").sort_values("EnDate").reset_index(drop=True)
    tot = w["TotTot"].astype(float)
    out = pd.DataFrame({"EnDate": w["EnDate"], "PubDate": w["PubDate"]})
    for k, col, _ in INV_COLS:
        b = w[col].astype(float)
        out[f"{k}_net1"] = b / tot
        out[f"{k}_net4"] = b.rolling(4).sum() / tot.rolling(4).sum()
    return out


def investor_features(dates: pd.Series) -> dict:
    """各判定日 t に、公表日が t より前の最新の週の値を割り当てる（公表は引け後のことがあるので当日は使わない）"""
    cols = ["frgn_net1", "frgn_net4", "ind_net4", "trst_net4", "busco_net4"]
    w = investor_weekly()
    if w is None:
        return {c: np.nan for c in cols}
    days = pd.DataFrame({"date": np.sort(dates.unique())})
    w = w.assign(avail=w["PubDate"] + pd.Timedelta(days=1)).sort_values("avail")
    m = pd.merge_asof(days, w[["avail"] + cols], left_on="date", right_on="avail", direction="backward")
    return {c: dates.map(dict(zip(m["date"], m[c].astype("float32")))).astype("float32") for c in cols}


def add_features(q: pd.DataFrame) -> pd.DataFrame:
    g = q.groupby("code", sort=False)
    c, h, l, o, v = q["close"], q["high"], q["low"], q["open"], q["volume"]
    prev = g["close"].shift(1)
    q["ret1"] = c / prev - 1
    for n in (5, 20, 60):
        q[f"ret{n}"] = c / g["close"].shift(n) - 1
    for n in (5, 25, 75):
        q[f"ma{n}"] = g["close"].transform(lambda s, n=n: s.rolling(n, min_periods=n).mean())
    q["dev25"] = c / q["ma25"] - 1
    q["dev75"] = c / q["ma75"] - 1
    # 仮説(2026-11-22 担当1 23周目)：200日線乖離（長期のトレンドに対する位置）と、市場全体の200日線乖離の中央値
    # （長期の下げ相場か短期の調整か）。t 終値で確定。200日分の履歴が無い銘柄は欠損
    q["dev200"] = c / g["close"].transform(lambda s: s.rolling(200, min_periods=150).mean()) - 1
    q["mkt_dev200"] = q["dev200"].groupby(q["date"]).transform("median")
    q["dev200_rel"] = q["dev200"] - q["mkt_dev200"]
    q["ma_up"] = (q["ma5"] > q["ma25"]).astype(float)
    q["hi250"] = g["high"].transform(lambda s: s.rolling(250, min_periods=120).max())
    q["from_hi"] = c / q["hi250"] - 1
    q["lo60"] = g["low"].transform(lambda s: s.rolling(60, min_periods=40).min())
    q["from_lo60"] = c / q["lo60"] - 1
    # 仮説(2026-12-16 担当1)：1年安値からの位置（長期の支え）。t 終値で確定
    q["from_lo250"] = c / g["low"].transform(lambda s: s.rolling(250, min_periods=120).min()) - 1
    # 仮説(2026-12-16 担当1)：上場からの営業日数（データに初めて現れた日がデータ全体の開始より30日以上後の銘柄＝期間中の新規上場。
    #  それ以外は 9999）。新規上場株の急落（ロックアップ明け・公募割れ）は戻りにくいか。過去の日付だけを使うので t 終値で確定
    _d = pd.to_datetime(q["date"])
    _first = _d.groupby(q["code"]).transform("min")
    q["ipo_age"] = g.cumcount().astype(float).where(_first > _d.min() + pd.Timedelta(days=30), 9999.0)
    del _d, _first
    q["vol20"] = g["ret1"].transform(lambda s: s.rolling(20, min_periods=15).std())
    tv = q["turnover_value"] if "turnover_value" in q.columns else c * v
    q["tv20"] = tv.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
    # 仮説(2026-12-02 担当1 154周目)：急落前（平常時）の売買代金＝t-80〜t-21日の平均（急落時の一時的な売買急増を含まない）
    q["tv_pre"] = tv.groupby(q["code"]).transform(lambda s: s.shift(21).rolling(60, min_periods=40).mean())
    q["vratio"] = v / v.groupby(q["code"]).transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    d = q["ret1"].fillna(0)
    up = d.clip(lower=0).groupby(q["code"]).transform(lambda s: s.rolling(14, min_periods=14).mean())
    dn = (-d.clip(upper=0)).groupby(q["code"]).transform(lambda s: s.rolling(14, min_periods=14).mean())
    q["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rng = (h - l).replace(0, np.nan)
    q["clpos"] = (c - l) / rng
    q["gap"] = o / prev - 1
    q["body"] = (c - o) / o
    # 仮説(2026-11-21)：連続陽線・出来高の枯れ・52週高値更新（すべて t 終値時点で確定）
    bull = (c > o).astype(int)
    grp = (bull == 0).groupby(q["code"]).cumsum()
    q["up_streak"] = bull.groupby([q["code"], grp]).cumsum().astype(float)
    v5 = v.groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=5).mean())
    v60 = v.groupby(q["code"]).transform(lambda s: s.shift(5).rolling(60, min_periods=40).mean())
    q["vdry"] = v5 / v60.replace(0, np.nan)
    phi = g["high"].transform(lambda s: s.shift(1).rolling(250, min_periods=120).max())
    q["new_hi"] = (c > phi).astype(float).where(phi.notna())
    # 仮説(2026-11-21 2回目)：値幅の収縮・75日線の傾き（t 終値時点で確定）
    h20 = g["high"].transform(lambda s: s.rolling(20, min_periods=20).max())
    l20 = g["low"].transform(lambda s: s.rolling(20, min_periods=20).min())
    q["rng20"] = (h20 - l20) / c
    q["ma75_slope"] = q["ma75"] / q.groupby("code", sort=False)["ma75"].shift(20) - 1
    # 仮説(2026-11-21 3回目)：下ヒゲ・直近20日の最大日次上昇・ゴールデンクロス直後（t 終値時点で確定）
    q["shadow_lo"] = (np.minimum(o, c) - l) / c
    q["max1_20"] = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(20, min_periods=15).max())
    g2 = q.groupby("code", sort=False)
    cross = (q["ma25"] > q["ma75"]) & (g2["ma25"].shift(1) <= g2["ma75"].shift(1))
    q["gc5"] = cross.astype(float).groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=1).max()).where(q["ma75"].notna())
    # 仮説(2026-11-21 10回目)：直近20日のうち下落した日の割合（じり安＝売りが続いた銘柄）
    q["down_frac20"] = (q["ret1"] < 0).astype(float).where(q["ret1"].notna())         .groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).mean())
    # 仮説(2026-11-21 12回目)：終値ベースの連続下落日数（売りが途切れない銘柄の反発）
    dnb = (q["ret1"] < 0).astype(int)
    grp2 = (dnb == 0).groupby(q["code"]).cumsum()
    q["dn_streak"] = dnb.groupby([q["code"], grp2]).cumsum().astype(float)
    # 仮説(2026-12-02 担当1 141周目)：連続安の後の初めての陽線＝当日上げたとき、その直前の連続下落日数（当日下げた日は0）。売りの一巡を確かめてから入る
    _pds = q.groupby("code", sort=False)["dn_streak"].shift(1)
    q["turn_up"] = _pds.where(q["ret1"] > 0, 0.0).where(q["ret1"].notna() & _pds.notna())
    # 仮説(2026-12-02 担当1 142周目)：二番底＝終値と以前の安値(t-120〜t-21日の安値の最小)との距離（以前の急落の底で買いが入るか）
    _plo = q.groupby("code", sort=False)["low"].transform(lambda s: s.shift(21).rolling(100, min_periods=60).min())
    q["dbl_bot"] = q["close"] / _plo.where(_plo > 0) - 1
    # 仮説(2026-12-02 担当1 142周目)：個別の急落の鮮度＝20日騰落-15%以下が今日まで続いている日数（0=急落状態でない）
    _cb = (q["ret20"] <= -0.15).astype(int)
    _cg = (_cb == 0).groupby(q["code"]).cumsum()
    q["crash_days"] = _cb.groupby([q["code"], _cg]).cumsum().astype(float).where(q["ret20"].notna())
    # 仮説(2026-11-21 13回目)：ボラの急拡大＝直近5日の日次ボラ/前60日の日次ボラ（t 終値時点で確定）
    sd5 = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(5, min_periods=5).std())
    sd60 = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.shift(5).rolling(60, min_periods=40).std())
    q["vol_exp"] = sd5 / sd60.replace(0, np.nan)
    # 仮説(2026-11-21 15回目)：夜間(前日終値→当日始値)と日中(始値→終値)の20日累計騰落の分解（t 終値時点で確定）
    lg_on = np.log(o / prev)
    lg_in = np.log(c / o)
    q["ovn20"] = np.expm1(lg_on.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).sum()))
    q["intra20"] = np.expm1(lg_in.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).sum()))
    # 仮説(2026-11-21 16回目)：夜間騰落の短期版（5日累計）。直近の寄り付きの売り込みを捉える（t 終値時点で確定）
    q["ovn5"] = np.expm1(lg_on.groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=5).sum()))
    # 仮説(2026-11-23 担当1 70周目)：20日で最も大きい夜間の窓（1回の大きなショックか、小さな窓の積み重ねか）。t 終値で確定
    q["ovn_min20"] = np.expm1(lg_on.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).min()))
    # 仮説(2026-12-01 担当1 118周目)：20日の下げのうち夜間（寄り付き）で起きた割合＝log夜間20日累計/log(夜間+日中)。
    #  20日の騰落が-5%以下の銘柄のみ。1に近い＝寄り付きの売り（海外・材料）で下げ、日中はむしろ買われた。t 終値で確定
    _lo20 = np.log1p(q["ovn20"]); _li20 = np.log1p(q["intra20"]); _lt = _lo20 + _li20
    q["ovn_share20"] = (_lo20 / _lt).where(_lt <= np.log(0.95)).clip(-1, 3)
    del _lo20, _li20, _lt
    # 仮説(2026-12-16 担当1)：寄り付きの売りを日中に買い戻した日数＝直近20日で夜間≤-1%かつ日中プラスの日数（国内の買いが海外の売りを吸収）、
    #  夜間がマイナスだった日の割合（夜間の売りの持続性）。5年分で夜間の下げの積み重なり(ovn20)が効いたので中身を分ける。t 終値で確定
    _ab = ((lg_on <= np.log(0.99)) & (lg_in > 0)).astype(float).where(lg_on.notna() & lg_in.notna())
    q["absorb20"] = _ab.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).sum())
    _od = (lg_on < 0).astype(float).where(lg_on.notna())
    q["ovn_dn_frac20"] = _od.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=20).mean())
    del _ab, _od
    # 仮説(2026-11-21 17回目)：上向きの反転足＝前日が下落し、当日の終値が前日の高値を上回る（t 終値時点で確定）
    ph = g["high"].shift(1)
    q["rev_up"] = ((c > ph) & (g["close"].shift(1) < g["close"].shift(2))).astype(float).where(ph.notna())
    # 仮説(2026-11-21 15回目)：市場全体の荒れ具合＝その日の全銘柄の騰落のばらつき（標準偏差）の5日平均
    xd = q.groupby("date")["ret1"].std().sort_index().rolling(5, min_periods=5).mean().rename("xs_disp5")
    q = _ljoin(q, xd, on="date", how="left")
    # 仮説(2026-11-21 18回目)：個別の窓＝その銘柄の当日の窓 − 全銘柄の窓の中央値（市場要因を除いた寄り付きの売られ方）
    q["xs_gap"] = q["gap"] - q.groupby("date")["gap"].transform("median")
    # 仮説(2026-11-21 19回目2周目)：市場全体の窓（全銘柄の窓の中央値＝寄り付きの一斉の売り/買い）・52週安値を終値で割り込み
    q["mkt_gap"] = q.groupby("date")["gap"].transform("median")
    # 仮説(2026-11-21 19回目4周目)：製造業（景気・為替・海外株に敏感な業種）かどうか（東証33業種で判定）
    MFG = {"食料品", "繊維製品", "パルプ･紙", "化学", "医薬品", "石油･石炭製品", "ゴム製品", "ガラス･土石製品", "鉄鋼",
           "非鉄金属", "金属製品", "機械", "電気機器", "輸送用機器", "精密機器", "その他製品"}
    q["mfg"] = q["sector"].isin(MFG).astype(float).where(q["sector"].notna()) if "sector" in q.columns else np.nan
    # 仮説(2026-11-21 20回目)：20日高値からの経過日数（下げの速さ。少ないほど急な下げ）
    q["days_hi20"] = g["high"].transform(lambda s: s.rolling(20, min_periods=20).apply(lambda a: 19 - np.argmax(a), raw=True))
    # 仮説(2026-11-21 21回目)：長期の勢い（250日騰落）・直近20日の最大の日次下落（一発の悪材料か、じり安か）・
    # 上昇日と下落日の出来高の比（20日。売り物の出尽くし／買い集め）。すべて t 終値時点で確定
    q["ret250"] = c / g["close"].shift(250) - 1
    # 担当2 115〜116周目：急落前の勢い（20日前/60日前の終値）を試したが、土台の中で ret60 と相関0.93・同じ日の中では差なし → 取り下げ
    q["min1_20"] = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(20, min_periods=15).min())
    vu = v.where(q["ret1"] > 0, 0.0).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).sum())
    vd = v.where(q["ret1"] < 0, 0.0).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).sum())
    q["ud_vol20"] = vu / vd.replace(0, np.nan)
    plo = g["low"].transform(lambda s: s.shift(1).rolling(250, min_periods=120).min())
    q["new_lo"] = (c < plo).astype(float).where(plo.notna())
    # 仮説(2026-11-22 24回目)：安値からの戻り始め（終値/直近5日安値）・下げの集中度（5日騰落/20日騰落）・
    # 出来高のクライマックス（当日の出来高/前60日の最大）。すべて t 終値時点で確定
    l5 = g["low"].transform(lambda s: s.rolling(5, min_periods=5).min())
    q["bounce5"] = c / l5 - 1
    q["crash_speed"] = (q["ret5"] / q["ret20"]).where(q["ret20"] <= -0.05)
    # 仮説(2026-12-16 担当1)：下げの集中度の窓違い。直近3日・直近10日の騰落/20日騰落（5日版は5年分で推奨の軸を +4.31%→+5.74%）。t 終値で確定
    q["crash_speed3"] = (g["close"].pct_change(3) / q["ret20"]).where(q["ret20"] <= -0.05)
    q["crash_speed10"] = (g["close"].pct_change(10) / q["ret20"]).where(q["ret20"] <= -0.05)
    vmx = v.groupby(q["code"]).transform(lambda s: s.shift(1).rolling(60, min_periods=40).max())
    q["vol_climax"] = v / vmx.replace(0, np.nan)
    # 仮説(2026-11-22 25回目)：日次騰落の歪度（60日。宝くじのような上振れ銘柄か、下振れが溜まった銘柄か）・
    # 非流動性（Amihud：|日次騰落|/売買代金(億円) の20日平均）・市場全体の5日騰落の歪み（全銘柄の歪度＝一部の銘柄だけの急落か）
    q["skew60"] = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(60, min_periods=40).skew())
    am = (q["ret1"].abs() / (tv / 1e8).replace(0, np.nan))
    q["illiq20"] = am.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
    # 仮説(2026-11-24 担当1 87周目)：流動性の急変（Amihud の5日平均/60日平均。大きい=薄い商いで値が飛んだ下げ、小さい=大商いをこなした下げ）・
    # 下げ日の売買代金の割合（20日の売買代金のうち前日比マイナスの日の割合＝売りの集中）。どちらも t 終値で確定
    _am5 = am.groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=4).mean())
    _am60 = am.groupby(q["code"]).transform(lambda s: s.rolling(60, min_periods=40).mean())
    q["illiq_chg"] = (_am5 / _am60.replace(0, np.nan))
    # 仮説(2026-11-25 担当1 97周目)：銘柄の跳ねやすさの実績＝過去の日 d の終値から d+1〜d+20 の高値が+10%に届いた割合。
    # 先読みを避けるため、結果が t までに確定した d（d≤t-20）だけを使う（20日ずらしてから最大230日の平均、60日以上）
    _hh = q.groupby("code", sort=False)["high"].transform(lambda s: s.shift(-20).rolling(20, min_periods=20).max())   # d+1〜d+20 の高値の最大
    _hit = (_hh / q["close"] >= 1.10).astype(float).where(_hh.notna())
    q["hit10_rate"] = _hit.groupby(q["code"], sort=False).transform(lambda s: s.shift(20).rolling(230, min_periods=60).mean())
    # 96周目：期間の取り方の確認（10日平均/60日平均）
    q["illiq10_chg"] = am.groupby(q["code"]).transform(lambda s: s.rolling(10, min_periods=8).mean()) / _am60.replace(0, np.nan)
    # 88周目：市場全体の流動性の急変（全銘柄の illiq_chg の中央値）と、市場に対する銘柄の流動性の急変の比（その銘柄だけ商いが細ったか）
    q["mkt_illiq_chg"] = q.groupby("date")["illiq_chg"].transform("median")
    q["illiq_chg_rel"] = q["illiq_chg"] / q["mkt_illiq_chg"].replace(0, np.nan)
    # 99周目：業種ぐるみの流動性の急変（同じ日・同じ業種の illiq_chg の中央値）。t 終値で確定
    q["sec_illiq_chg"] = q.groupby(["date", "sector"])["illiq_chg"].transform("median") if "sector" in q.columns else np.nan
    # 91周目：判定日当日の値の飛び方（当日の Amihud/60日平均）と、下げ日と上げ日の値の飛びやすさの比（20日。大きい=売りで値が飛びやすい＝買い手が薄い）
    q["illiq1_chg"] = am / _am60.replace(0, np.nan)
    _amd = am.where(q["ret1"] < 0).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=3).mean())   # 20日の中の下げ日だけ（3日以上）
    _amu = am.where(q["ret1"] > 0).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=3).mean())
    q["illiq_asym20"] = _amd / _amu.replace(0, np.nan)
    _tvd = tv.where(q["ret1"] < 0, 0.0).where(q["ret1"].notna())
    _tvd20 = _tvd.groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).sum())
    _tva20 = tv.where(q["ret1"].notna()).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).sum())
    q["dn_tv_share20"] = (_tvd20 / _tva20.replace(0, np.nan))
    xsk =q.groupby("date")["ret5"].skew().rename("xs_skew5")
    q = _ljoin(q, xsk, on="date", how="left")
    # 仮説(2026-11-22 26回目)：ボラで割った下げの深さ（20日騰落/(60日の日次ボラ×√20)＝その銘柄にとって異例の下げか）・
    # 窓を開けて下げた日の日中の戻り（(終値-始値)/(前日終値-始値)、窓≤-2%のみ）・60日安値からの経過日数。すべて t 終値時点で確定
    sd60b = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(60, min_periods=40).std())
    q["z_drop20"] = q["ret20"] / (sd60b * np.sqrt(20)).replace(0, np.nan)
    pc = q.groupby("code", sort=False)["close"].shift(1)
    q["gap_rec"] = ((q["close"] - q["open"]) / (pc - q["open"]).replace(0, np.nan)).where(q["gap"] <= -0.02)
    q["lo_days60"] = q.groupby("code", sort=False)["low"].transform(lambda s: s.rolling(60, min_periods=40).apply(lambda a: len(a) - 1 - np.argmin(a), raw=True))
    # 市場全体（全銘柄の20日騰落の中央値＝相場の地合い）
    mk = q.groupby("date")["ret20"].median().rename("mkt20")
    q = _ljoin(q, mk, on="date", how="left")
    # 仮説(2026-11-21 13回目)：相場全体の短期の急落（全銘柄の5日騰落の中央値）
    mk5 = q.groupby("date")["ret5"].median().rename("mkt5")
    q = _ljoin(q, mk5, on="date", how="left")
    q = _shrink(q)
    q = _shrink(add_context(q))
    # 仮説(2026-11-21 20回目4周目)：日本株だけが売られた度合い＝市場全体の5日騰落(中央値) − 米国株(S&P500)の5日騰落(前日)
    q["jp_rel5"] = q["mkt5"] - q["sp500_ret5"] if "sp500_ret5" in q.columns else np.nan
    # 仮説(2026-11-22 26回目2周目)：市場全体の連続下落日数（全銘柄の前日比の中央値がマイナスの日の連続）・
    # 60日安値をつけた銘柄の割合（市場全体の投げ売り）・業種の5日騰落−市場全体の5日騰落（業種のローテーション）。t 終値時点で確定
    md1 = q.groupby("date")["ret1"].median().sort_index()
    dn_m = (md1 < 0).astype(int)
    q = _ljoin(q, dn_m.groupby((dn_m == 0).cumsum()).cumsum().astype(float).rename("mkt_dn_streak"), on="date", how="left")
    atlo = (q["low"] <= q["lo60"]).astype(float).where(q["lo60"].notna())
    q = _ljoin(q, atlo.groupby(q["date"]).mean().rename("mkt_lo60_frac"), on="date", how="left")
    # 仮説(2026-11-22 46回目)：市場全体の60日安値割合の5日変化（投げ売りが収まりつつあるか）。t 終値で確定
    _ml = q.groupby("date")["mkt_lo60_frac"].first().sort_index()
    q = _ljoin(q, (_ml - _ml.shift(5)).rename("mkt_lo60_chg5"), on="date", how="left")
    # 仮説(2026-12-03 担当1 181周目)：市場全体で60日高値（高値ベース）を付けた銘柄の割合と、高値割合−安値割合（相場の強さの広がり）。
    # 強い相場の中での個別・業種の急落（相場に置いていかれた銘柄）か、全面安の中の急落か。t の四本値で確定
    _hi60 = q.groupby("code", sort=False)["high"].transform(lambda s: s.rolling(60, min_periods=40).max())
    _athi = (q["high"] >= _hi60).astype(float).where(_hi60.notna())
    _mh = _athi.groupby(q["date"]).mean().sort_index()
    q["mkt_hi60_frac"] = q["date"].map(_mh)
    q["mkt_hl60"] = q["mkt_hi60_frac"] - q["mkt_lo60_frac"]
    q["sec_rel5"] = q["sec5"] - q["mkt5"] if "sec5" in q.columns else np.nan
    # 仮説(2026-11-22 27回目)：日本の市場全体の60日高値からの下落（全銘柄の前日比の中央値を積み上げた指数）・
    # 業種内での20日騰落の順位（0=業種で最も下げた銘柄）・直近5日で下ヒゲ≥2%をつけた日数（下値での買い支え）。t 終値時点で確定
    mix = (1 + md1.fillna(0)).cumprod()
    q = _ljoin(q, (mix / mix.rolling(60, min_periods=40).max() - 1).rename("mkt_dd60"), on="date", how="left")
    # 仮説(2026-11-22 担当2)：市場全体の下げが続いている長さ＝同じ指数の120日高値からの経過営業日数と120日高値からの下落
    # （数日の急落か、何か月も続く下げ相場か。採用ルールの弱点＝長い下げ相場が検証期間にほぼ無い点の確認用）。t 終値時点で確定
    _amax = mix.rolling(120, min_periods=60).apply(lambda a: len(a) - 1 - int(np.argmax(a)), raw=True)
    q = _ljoin(q, _amax.rename("mkt_hi_days"), on="date", how="left")
    q = _ljoin(q, (mix / mix.rolling(120, min_periods=60).max() - 1).rename("mkt_dd120"), on="date", how="left")
    q["sec_rank20"] = q.groupby(["date", "sector"])["ret20"].rank(pct=True) if "sector" in q.columns else np.nan
    # 仮説(2026-12-18 担当1 2周目)：値動き以外の3観点。
    #  mkt_eyg      市場全体の益回り(会社予想の営業利益/時価総額の中央値)−日本10年金利(前日)。株式が債券に比べて割安な局面ほど急落後の戻りが続くか（株式のリスクプレミアム）
    #  mkt_eyg_chg20 その20営業日変化（急落で益回りが跳ねた＝短期間で割安になった）
    #  fx_eq_gap20  ドル円の20日変化(前日まで)−市場全体の20日騰落(中央値)。円安（輸出の追い風）なのに株安＝為替で説明できない下げは戻りやすいか
    #  sec_bot_days20 直近20日で、その日の騰落が業種内の下位10%だった日数（1日の急落か、毎日のように業種内で売られ続けたか）。いずれも t 終値時点で確定
    if "op_yield" in q.columns and "jgb10y_lv" in q.columns:
        _ey = q.groupby("date")["op_yield"].median()
        _jl = q.groupby("date")["jgb10y_lv"].first() / 100.0
        _eyg = (_ey - _jl).sort_index()
        q = _ljoin(q, _eyg.rename("mkt_eyg"), on="date", how="left")
        q = _ljoin(q, (_eyg - _eyg.shift(20)).rename("mkt_eyg_chg20"), on="date", how="left")
    else:
        q["mkt_eyg"] = np.nan
        q["mkt_eyg_chg20"] = np.nan
    q["fx_eq_gap20"] = (q["usdjpy_ret20"] - q["mkt20"]) if "usdjpy_ret20" in q.columns else np.nan
    if "sector" in q.columns:
        _r1r = q.groupby(["date", "sector"])["ret1"].rank(pct=True)
        q["sec_bot_days20"] = (_r1r <= 0.1).astype(float).where(_r1r.notna()).groupby(q["code"]).transform(lambda s_: s_.rolling(20, min_periods=15).sum())
    else:
        q["sec_bot_days20"] = np.nan
    # 仮説(2026-12-18 担当1 3周目)：
    #  sec_bot5_days20 直近20日で騰落が業種内の下位5%だった日数（2周目の sec_bot_days20 の深掘り：より極端な売られ方の持続）
    #  sec_bot_days10  直近10日で業種内の下位10%だった日数（売られ続けが最近に集中しているか）
    #  sec_z20         業種の20日騰落(中央値)の、その業種自身の過去250日の分布での z 値（その業種にとって異例の下げか）
    #  wk_dn_streak    5営業日ごとの騰落（t, t-5, t-10…）が連続してマイナスの週数（週足の連続陰線）。いずれも t 終値時点で確定
    if "sector" in q.columns:
        _b5 = (_r1r <= 0.05).astype(float).where(_r1r.notna())
        q["sec_bot5_days20"] = _b5.groupby(q["code"]).transform(lambda s_: s_.rolling(20, min_periods=15).sum())
        q["sec_bot_days10"] = (_r1r <= 0.1).astype(float).where(_r1r.notna()).groupby(q["code"]).transform(lambda s_: s_.rolling(10, min_periods=8).sum())
        if "sec20" in q.columns:
            _s20 = q.groupby(["sector", "date"])["sec20"].first()
            _g = _s20.groupby(level=0)
            _mu = _g.transform(lambda s_: s_.rolling(250, min_periods=120).mean())
            _sd = _g.transform(lambda s_: s_.rolling(250, min_periods=120).std())
            _z = ((_s20 - _mu) / _sd.replace(0, np.nan)).rename("sec_z20").reset_index()
            q = q.merge(_z, on=["sector", "date"], how="left")
        else:
            q["sec_z20"] = np.nan
    else:
        q["sec_bot5_days20"] = np.nan
        q["sec_bot_days10"] = np.nan
        q["sec_z20"] = np.nan
    _gr5 = q.groupby("code", sort=False)["ret5"]
    _neg = [(_gr5.shift(5 * k) < 0) for k in range(6)]
    _ws = pd.Series(0.0, index=q.index)
    _alive = pd.Series(True, index=q.index)
    for _n in _neg:
        _alive = _alive & _n
        _ws = _ws + _alive.astype(float)
    q["wk_dn_streak"] = _ws.where(q["ret5"].notna())
    # 仮説(2026-12-18 担当1 4周目)：週足の連続下落（wk_dn_streak）の深掘り。
    #  sec_sudden  同業種で「前の週は上げていたのに今週-8%以下（wk_dn_streak≤1 かつ 5日騰落≤-8%）」の銘柄の割合（業種ごと突然崩れたか）
    #  mkt_wk_dn   市場全体の5日騰落(中央値)が連続してマイナスの週数（市場が何週も下げ続けた中の急落か、市場も突然の急落か）。いずれも t 終値時点で確定
    _sud = ((q["wk_dn_streak"] <= 1) & (q["ret5"] <= -0.08)).astype(float).where(q["ret5"].notna())
    q["sec_sudden"] = _sud.groupby([q["date"], q["sector"]]).transform("mean") if "sector" in q.columns else np.nan
    if "mkt5" in q.columns:
        _m5 = q.groupby("date")["mkt5"].first().sort_index()
        _mw = pd.Series(0.0, index=_m5.index)
        _ma = pd.Series(True, index=_m5.index)
        for _k in range(8):
            _ma = _ma & (_m5.shift(5 * _k) < 0)
            _mw = _mw + _ma.astype(float)
        q["mkt_wk_dn"] = q["date"].map(_mw.where(_m5.notna()))
    else:
        q["mkt_wk_dn"] = np.nan
    q["hammer5"] = (q["shadow_lo"] >= 0.02).astype(float).where(q["shadow_lo"].notna()).groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=5).sum())
    # 仮説(2026-12-03 担当1 168周目)：上ヒゲ（高値−始値・終値の高い方）/株価と、直近5日で上ヒゲ≥2%の日数。
    # 急落中の戻りが毎回売られている（上値の売り圧力・やれやれ売り）か、上ヒゲが無く素直に戻っているか。t の四本値で確定
    if "high" in q.columns:
        q["shadow_hi"] = (q["high"] - np.maximum(q["open"], q["close"])) / q["close"]
        q["shooting5"] = (q["shadow_hi"] >= 0.02).astype(float).where(q["shadow_hi"].notna()).groupby(q["code"]).transform(lambda s: s.rolling(5, min_periods=5).sum())
        # 仮説(2026-12-03 担当1 177周目)：市場全体で上ヒゲ≥2%・下ヒゲ≥2%の銘柄の割合（5日平均。この時点では ETF も含む）。上ヒゲが多い＝戻りを売る相場、
        # 下ヒゲが多い＝場中の投げの後に切り返す相場（売りのクライマックス）。t の四本値で確定
        _ne = ~q["etf"] if "etf" in q.columns else pd.Series(True, index=q.index)
        for _nm, _col in (("mkt_shoot5", "shadow_hi"), ("mkt_hammer5", "shadow_lo")):
            _f = (q[_col] >= 0.02).astype(float).where(q[_col].notna() & _ne).groupby(q["date"]).mean().sort_index()
            q[_nm] = q["date"].map(_f.rolling(5, min_periods=4).mean())
    else:
        q["shadow_hi"] = q["shooting5"] = q["mkt_shoot5"] = q["mkt_hammer5"] = np.nan
    # 仮説(2026-11-22 28回目)：日次リターンの20日の1次自己相関（負＝行き過ぎが戻りやすい銘柄）・株価の水準（低位株は%で動きやすい）・
    # 直近5日の引け位置（当日レンジ内の終値位置）の平均（引けにかけて買われる日が続くか）。すべて t 終値時点で確定
    r1p = q.groupby("code", sort=False)["ret1"].shift(1)
    xy = (q["ret1"] * r1p).groupby(q["code"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
    mx_ = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(20, min_periods=15).mean())
    sx_ = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(20, min_periods=15).std())
    q["ac20"] = (xy - mx_ ** 2) / (sx_ ** 2).replace(0, np.nan)
    q["px_lvl"] = q["close"]
    q["clpos5"] = q.groupby("code", sort=False)["clpos"].transform(lambda s: s.rolling(5, min_periods=4).mean())
    # 仮説(2026-11-22 担当2 37周目)：市場全体・業種の当日の引け位置（中央値）。市場全体が安値引け＝売りが引けまで続いた日で、
    # 翌朝もう一段安く寄りやすい（翌朝の窓が下の取引ほど勝つという点検結果の、判定日に分かる代わり）。t 終値時点で確定
    q["mkt_clpos"] = q.groupby("date")["clpos"].transform("median")
    q["sec_clpos"] = q.groupby(["date", "sector"])["clpos"].transform("median") if "sector" in q.columns else np.nan
    # 仮説(2026-11-22 30回目)：急落前の地合い＝t-20 から t-60 の騰落（急落前は強かった銘柄か）・その業種の中央値・
    # 業種との60日相関（下げが業種要因か個別要因か）。すべて t 終値時点で確定
    gc_ = q.groupby("code", sort=False)["close"]
    q["pre_trend"] = gc_.shift(20) / gc_.shift(60) - 1
    q["sec_pre"] = q.groupby(["date", "sector"])["pre_trend"].transform("median") if "sector" in q.columns else np.nan
    if "sector" in q.columns:
        smr = q.groupby(["date", "sector"])["ret1"].transform("median")
        rr = lambda s: s.groupby(q["code"]).transform(lambda x: x.rolling(60, min_periods=40).mean())
        cov_ = rr(q["ret1"] * smr) - rr(q["ret1"]) * rr(smr)
        v1 = rr(q["ret1"] ** 2) - rr(q["ret1"]) ** 2
        v2 = rr(smr ** 2) - rr(smr) ** 2
        q["sec_corr60"] = cov_ / np.sqrt((v1 * v2).where(v1 * v2 > 0))
    else:
        q["sec_corr60"] = np.nan
    # 仮説(2026-11-22 31回目)：60日安値からの戻りの業種内での先行度（銘柄の戻り−業種の中央値）・業種内の売買代金の順位（業種の主力株か）・
    # 当日に上げた業種内の銘柄の割合（業種ぐるみの反転の日か）。すべて t 終値時点で確定
    if "sector" in q.columns:
        q["bounce_rel"] = q["from_lo60"] - q.groupby(["date", "sector"])["from_lo60"].transform("median")
        q["sec_tv_rank"] = q.groupby(["date", "sector"])["tv20"].rank(pct=True)
        q["sec_up_frac"] = (q["ret1"] > 0).astype(float).where(q["ret1"].notna()).groupby([q["date"], q["sector"]]).transform("mean")
    else:
        q["bounce_rel"] = q["sec_tv_rank"] = q["sec_up_frac"] = np.nan
    # 仮説(2026-12-01 担当1 104周目)：業種ぐるみの戻りの初動（11/25〜30 の半導体株の一斉反発の観察から）。
    #  sec_bounce5 同業種の「直近5日の安値からの戻り」の中央値（業種全体がすでに底から戻り始めたか）
    #  bounce_sec_rel 銘柄の戻り−業種の中央値（業種の戻りに対して先行か出遅れか）
    #  mkt_bounce5 市場全体の5日安値からの戻りの中央値。すべて t 終値で確定
    if "sector" in q.columns and "bounce5" in q.columns:
        q["sec_bounce5"] = q.groupby(["date", "sector"])["bounce5"].transform("median")
        q["bounce_sec_rel"] = q["bounce5"] - q["sec_bounce5"]
    else:
        q["sec_bounce5"] = q["bounce_sec_rel"] = np.nan
    q["mkt_bounce5"] = q.groupby("date")["bounce5"].transform("median") if "bounce5" in q.columns else np.nan
    # 仮説(2026-12-01 担当1 114周目)：下げの勢いの停止（ローソク足）。inside1 はらみ足（当日の高値・安値が前日の範囲内）、
    #  nr4 当日の値幅(高値-安値)が直近4日で最小（値動きの収縮）。t 終値で確定
    _ph = q.groupby("code", sort=False)["high"].shift(1); _pl = q.groupby("code", sort=False)["low"].shift(1)
    q["inside1"] = ((q["high"] <= _ph) & (q["low"] >= _pl)).astype(float).where(_ph.notna())
    _rg = (q["high"] - q["low"])
    q["nr4"] = (_rg <= _rg.groupby(q["code"]).transform(lambda s: s.rolling(4, min_periods=4).min())).astype(float).where(_ph.notna())
    del _ph, _pl, _rg
    # 仮説(2026-12-01 担当1 111周目)：下げの途中の失敗した戻り＝t-20〜t-1 に「5日安値から+5%以上戻した日」があった日数と、
    #  その戻りの高値からの下げ（戻り売りに捕まった買い手＝やれやれ売りの多さ）。t 終値で確定
    if "bounce5" in q.columns:
        _rb = (q["bounce5"] >= 0.05).astype(float).where(q["bounce5"].notna())
        q["reb_cnt20"] = _rb.groupby(q["code"]).transform(lambda s: s.shift(1).rolling(20, min_periods=15).sum())
        _hb = q["close"].where(q["bounce5"] >= 0.05)
        _hmax = _hb.groupby(q["code"]).transform(lambda s: s.shift(1).rolling(20, min_periods=1).max())
        q["reb_fail"] = (q["close"] / _hmax - 1).where(_hmax.notna())
        del _rb, _hb, _hmax
    else:
        q["reb_cnt20"] = q["reb_fail"] = np.nan
    # 仮説(2026-12-01 担当1 108周目)：業績予想の修正の広がり（決算・財務）。fc_rev は直近100日以内の会社予想(営業利益)の修正率（それ以外は空欄）。
    #  sec_fc_rev 同業種の直近の予想修正率の中央値（3銘柄以上）＝業種ぐるみの上方/下方修正か
    #  mkt_fc_up 市場全体で直近に予想を修正した銘柄（据え置きを除く）のうち上方修正の割合（20銘柄以上）。t 時点で開示済みの値のみ
    if "fc_rev" in q.columns and "sector" in q.columns:
        _fr = q["fc_rev"].clip(-1, 1)
        _gfr = _fr.groupby([q["date"], q["sector"]])
        q["sec_fc_rev"] = _gfr.transform("median").where(_gfr.transform("count") >= 3)
        _gm = (_fr > 0).astype(float).where(_fr.notna() & (_fr != 0)).groupby(q["date"])   # 据え置き(0)は除く
        q["mkt_fc_up"] = _gm.transform("mean").where(_gm.transform("count") >= 20)
        del _fr, _gfr, _gm
    else:
        q["sec_fc_rev"] = q["mkt_fc_up"] = np.nan
    # 仮説(2026-11-22 31回目2周目)：直近20日で最大の日次下落からの経過日数（ショックが新しいか古いか）・
    # 売買代金の5日平均/60日平均（注目度が1週間単位で高まっているか）。すべて t 終値時点で確定
    q["min1_days"] = q.groupby("code", sort=False)["ret1"].transform(
        lambda s: s.rolling(20, min_periods=20).apply(lambda a: 19 - np.argmin(a), raw=True))
    tv_ = q["turnover_value"] if "turnover_value" in q.columns else q["close"] * q["volume"]
    gtv = tv_.groupby(q["code"])
    q["tv5_60"] = gtv.transform(lambda s: s.rolling(5, min_periods=5).mean()) / gtv.transform(lambda s: s.rolling(60, min_periods=40).mean()).replace(0, np.nan)
    # 仮説(2026-12-01 担当1 106周目)：業種への資金の出入り（業種のローテーション）。
    #  sec_tv_shr 市場全体の売買代金のうちその業種の割合の 5日平均/60日平均（>1＝資金が集まっている、<1＝見捨てられている）
    #  tv_shr_sec 業種の売買代金のうちその銘柄の割合の 5日平均/60日平均（業種の中で注目が集まっているか）。t 終値で確定
    if "sector" in q.columns:
        _st = tv_.groupby([q["date"], q["sector"]]).sum()
        _sh = (_st / _st.groupby(level=0).transform("sum")).rename("_shr").reset_index().sort_values(["sector", "date"])
        _gs = _sh.groupby("sector")["_shr"]
        _sh["sec_tv_shr"] = _gs.transform(lambda s: s.rolling(5, min_periods=5).mean()) / _gs.transform(lambda s: s.rolling(60, min_periods=40).mean()).replace(0, np.nan)
        # 仮説(2026-12-01 担当1 109周目)：直近10日の sec_tv_shr の最大（業種に一度資金が集中した＝投げ売りの山があったか）
        _sh["sec_tv_shr_pk10"] = _sh.groupby("sector")["sec_tv_shr"].transform(lambda s: s.rolling(10, min_periods=5).max())
        q = _ljoin(q, _sh[["date", "sector", "sec_tv_shr", "sec_tv_shr_pk10"]], on=["date", "sector"], how="left")
        _ws = tv_ / tv_.groupby([q["date"], q["sector"]]).transform("sum").replace(0, np.nan)
        _gw = _ws.groupby(q["code"])
        q["tv_shr_sec"] = _gw.transform(lambda s: s.rolling(5, min_periods=5).mean()) / _gw.transform(lambda s: s.rolling(60, min_periods=40).mean()).replace(0, np.nan)
        del _st, _sh, _gs, _ws, _gw
    else:
        q["sec_tv_shr"] = q["tv_shr_sec"] = q["sec_tv_shr_pk10"] = np.nan
    # 仮説(2026-11-22 32回目)：値幅の収縮＝直近5日の(高値最大-安値最小)/直近20日の同値（急落後に値動きが落ち着いたか＝売りの一巡）・
    # 5日線乖離（短期の戻り始めか、まだ下げの途中か）。すべて t 終値時点で確定
    gh_ = q.groupby("code", sort=False)["high"]; gl_ = q.groupby("code", sort=False)["low"]
    r5_ = gh_.transform(lambda s: s.rolling(5, min_periods=5).max()) - gl_.transform(lambda s: s.rolling(5, min_periods=5).min())
    r20_ = gh_.transform(lambda s: s.rolling(20, min_periods=20).max()) - gl_.transform(lambda s: s.rolling(20, min_periods=20).min())
    q["rng5_20"] = r5_ / r20_.replace(0, np.nan)
    q["dev5"] = q["close"] / q.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(5, min_periods=5).mean()) - 1
    # 仮説(2026-11-22 33回目)：業種内・市場全体で25日線より上にある銘柄の割合（業種・市場の地合いの広がり）。t 終値で確定
    ab25 = (q["dev25"] > 0).astype(float).where(q["dev25"].notna())
    q["mkt_above25"] = ab25.groupby(q["date"]).transform("mean")
    q["sec_above25"] = ab25.groupby([q["date"], q["sector"]]).transform("mean") if "sector" in q.columns else np.nan
    # 仮説(2026-11-22 34回目)：当日の騰落の業種差・直近20日で60日安値を更新した日数・業種内の時価総額の順位。t 終値で確定
    q["rel_sec1"] = q["ret1"] - q["sec_ret1"] if "sec_ret1" in q.columns else np.nan
    lo60c = q.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(60, min_periods=40).min())
    nlo = (q["close"] <= lo60c).astype(float).where(lo60c.notna())
    q["lo_cnt20"] = nlo.groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=20).sum())
    # 仮説(2026-12-04 担当1 204周目)：ダマシの安値割れ（スプリング）。前日までの60日安値（安値ベース）を当日の安値で割り込んだが、
    # 終値では前日までの60日安値以上に戻した日数（直近5日）と、その日の割り込み幅。売り手の投げを買いが吸収した跡。t 終値で確定
    _g = q.groupby("code", sort=False)
    _plo = _g["low"].transform(lambda s: s.shift(1).rolling(60, min_periods=40).min())
    _spr = ((q["low"] < _plo) & (q["close"] >= _plo)).astype(float).where(_plo.notna())
    q["spring5"] = _spr.groupby(q["code"], sort=False).transform(lambda s: s.rolling(5, min_periods=5).sum())
    # 仮説(2026-12-04 担当1 205周目)：連休明け。前の営業日からの暦日数（土日だけなら3、祝日を挟むと4以上）と、
    # 直近5営業日に連休明け（4日以上）があったか。休み中に溜まった海外の材料を一度に織り込む売りは戻りやすいか。t までの日付のみ
    _ud = pd.Series(pd.to_datetime(q["date"].unique())).sort_values()
    _gap = pd.Series(_ud.diff().dt.days.values, index=_ud.values)
    q["hol_prev"] = pd.to_datetime(q["date"]).map(_gap)
    q["hol_in5"] = pd.to_datetime(q["date"]).map((_gap >= 4).astype(float).rolling(5, min_periods=5).max())
    # 仮説(2026-12-04 担当1 210周目)：月の何営業日目か（月初の資金流入・月末の換金売り）。t までの日付のみ（月末までの残り日数は使わない）
    _udt = pd.Series(pd.to_datetime(q["date"].unique())).sort_values()
    _tdm = _udt.groupby(_udt.dt.to_period("M")).cumcount() + 1
    q["td_m"] = pd.to_datetime(q["date"]).map(pd.Series(_tdm.values, index=_udt.values)).astype(float)
    # 仮説(2026-12-05 担当1 228周目・季節性)：四半期の初め（1・4・7・10月の5営業日目まで）。期初の新しい売り（機関投資家の期初の入れ替え）で急落が続くか。t の日付のみ
    q["q_start5"] = (pd.to_datetime(q["date"]).dt.month.isin([1, 4, 7, 10]) & (q["td_m"] <= 5)).astype(float).where(q["td_m"].notna())
    _brk = ((q["close"] < _plo)).astype(float).where(_plo.notna())
    q["brk_cl5"] = _brk.groupby(q["code"], sort=False).transform(lambda s: s.rolling(5, min_periods=5).sum())
    if "mcap" in q.columns and "sector" in q.columns:
        q["sec_mcap_rank"] = q.groupby(["date", "sector"])["mcap"].rank(pct=True)
    else:
        q["sec_mcap_rank"] = np.nan
    # 仮説(2026-11-22 35回目)：個別の20日ボラ/業種の20日ボラ(中央値)＝業種の中で特に荒れているか・
    # 業種の60日騰落の業種間の順位（0=最も下げた業種）＝長めの業種ローテーション。t 終値で確定
    if "sector" in q.columns:
        q["vol_rel_sec"] = q["vol20"] / q.groupby(["date", "sector"])["vol20"].transform("median").replace(0, np.nan)
        s60 = q.groupby(["date", "sector"])["ret60"].median()
        q["sec60_rank"] = s60.groupby(level=0).rank(pct=True).reindex(pd.MultiIndex.from_arrays([q["date"], q["sector"]])).values
    else:
        q["vol_rel_sec"] = q["sec60_rank"] = np.nan
    if "sh_chg" not in q.columns:
        q["sh_chg"] = np.nan
    # 仮説(2026-11-22 37回目)：業種内のPBRの順位（業種の中で割安か）・市場全体で25日線より上の割合の5日変化（地合いの改善の始まり）・
    # 直近20日で窓≤-2%を開けて下げた日数（夜間のショックの繰り返し）。t 終値で確定
    if "pbr" in q.columns and "sector" in q.columns:
        q["sec_pbr_rank"] = q["pbr"].where(q["pbr"] > 0).groupby([q["date"], q["sector"]]).rank(pct=True)
        # 仮説(2026-12-03 担当1 172周目)：業種単位の割安さ＝業種のPBR中央値/市場のPBR中央値（log）と、業種の予想営業利益利回りの中央値−市場の中央値。
        # 業種ごと売られて割安になった急落（バリューの業種ローテーション）か、もともと割高な業種の調整か。t 終値と公表済みの決算で確定
        _pb = np.log(q["pbr"].where(q["pbr"] > 0))
        q["sec_pbr_rel"] = _pb.groupby([q["date"], q["sector"]]).transform("median") - _pb.groupby(q["date"]).transform("median")
        if "op_yield" in q.columns:
            q["sec_opy_rel"] = q["op_yield"].groupby([q["date"], q["sector"]]).transform("median") - q["op_yield"].groupby(q["date"]).transform("median")
        else:
            q["sec_opy_rel"] = np.nan
        # 仮説(2026-12-03 担当1 184周目)：業種の売上高利回り（売上/時価総額＝PSR の逆数）の中央値−市場の中央値。172周目の利益ベースの
        # 割高さ（sec_opy_rel）が、利益のぶれ（赤字・減益）に左右されない売上ベースでも同じ向きかを見る。公表済みの決算で確定
        if "sales_yld" in q.columns:
            _sy = np.log(q["sales_yld"].where(q["sales_yld"] > 0))
            q["sec_sy_rel"] = _sy.groupby([q["date"], q["sector"]]).transform("median") - _sy.groupby(q["date"]).transform("median")
        else:
            q["sec_sy_rel"] = np.nan
        # 仮説(2026-12-03 担当1 179周目)：急落前（40営業日前）の業種の割高さ。急落そのもので利回りが上がる分を除き、
        # 「もともと期待で買われていた業種か」を見る（sec_opy_rel の業種ごとの日次系列を40営業日ずらす）。過去の値だけで確定
        if "op_yield" in q.columns:
            _so = q.groupby(["sector", "date"])["sec_opy_rel"].first().sort_index()
            _so = _so.groupby(level=0).shift(40).rename("sec_opy_pre")
            q[_so.name] = _sdcol(q, _so)
        else:
            q["sec_opy_pre"] = np.nan
        # 仮説(2026-12-03 担当1 176周目)：業種の予想営業利益率の中央値−市場の中央値（高収益の業種か）。172周目の「業種の割高さ」が
        # 高収益の業種（質）によるものか、期待（評価）によるものかを切り分ける。公表済みの会社予想で確定
        if "fc_margin" in q.columns:
            q["sec_fcm_rel"] = q["fc_margin"].groupby([q["date"], q["sector"]]).transform("median") - q["fc_margin"].groupby(q["date"]).transform("median")
        else:
            q["sec_fcm_rel"] = np.nan
        # 仮説(2026-12-04 担当1 186周目)：業種の割高さ（172・184周目で効いた）を銘柄単位に掘り下げる。業種内での予想営業利益利回り・
        # 売上高利回りの順位（1に近い＝業種の中で割安）と、業種の割高さの20営業日前からの変化（急落で業種の割高さがどれだけ解消したか）。
        # 公表済みの会社予想と t 終値で確定
        if "op_yield" in q.columns:
            q["opy_rank_sec"] = q["op_yield"].groupby([q["date"], q["sector"]]).rank(pct=True)
            _so2 = q.groupby(["sector", "date"])["sec_opy_rel"].first().sort_index()
            _so2 = (_so2 - _so2.groupby(level=0).shift(20)).rename("sec_opy_chg20")
            q[_so2.name] = _sdcol(q, _so2)
        else:
            q["opy_rank_sec"] = q["sec_opy_chg20"] = np.nan
        if "sales_yld" in q.columns:
            q["sy_rank_sec"] = q["sales_yld"].where(q["sales_yld"] > 0).groupby([q["date"], q["sector"]]).rank(pct=True)
        else:
            q["sy_rank_sec"] = np.nan
    else:
        q["sec_pbr_rank"] = q["sec_pbr_rel"] = q["sec_opy_rel"] = q["sec_fcm_rel"] = q["sec_opy_pre"] = q["sec_sy_rel"] = np.nan
        q["opy_rank_sec"] = q["sec_opy_chg20"] = q["sy_rank_sec"] = np.nan
    ma25d = q.groupby("date")["mkt_above25"].first().sort_index()
    q = _ljoin(q, (ma25d - ma25d.shift(5)).rename("mkt_ab25_chg5"), on="date", how="left")
    gdn = (q["gap"] <= -0.02).astype(float).where(q["gap"].notna())
    q["gap_dn_cnt20"] = gdn.groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=20).sum())
    # 仮説(2026-11-22 38回目)：業種内で25日線より上の割合の5日変化（業種の地合いが戻り始めたか）・
    # 日本株と米国株の60日高値からの下落の差（日本固有の下げか）。t 終値・前夜までの確定値
    if "sector" in q.columns:
        sab = q.groupby(["date", "sector"])["sec_above25"].first().sort_index()
        sch = (sab - sab.groupby(level=1).shift(5)).rename("sec_ab25_chg5").reset_index()
        q = _ljoin(q, sch, on=["date", "sector"], how="left")
    else:
        q["sec_ab25_chg5"] = np.nan
    q["jp_us_dd"] = q["mkt_dd60"] - q["us_dd60"] if "us_dd60" in q.columns else np.nan
    # 仮説(2026-11-22 39回目)：直近20日で出来高が最大だった日の騰落（投げ売りの日か、買い集めの日か）・その日からの経過日数・
    # 10日騰落（20日より短い下げの速さ）。すべて t 終値時点で確定
    vol_ = q["volume"].astype(float)
    vidx = vol_.groupby(q["code"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=20).apply(lambda a: 19 - np.argmax(a), raw=True))
    q["vmax_days"] = vidx
    r1s = {k: q.groupby("code", sort=False)["ret1"].shift(k) for k in range(20)}
    vr = pd.Series(np.nan, index=q.index)
    for k in range(20):
        vr = vr.where(vidx != k, r1s[k])
    q["vmax_ret"] = vr
    q["ret10"] = q.groupby("code", sort=False)["close"].transform(lambda s: s / s.shift(10) - 1)
    # 仮説(2026-11-22 40回目)：物色の向き（小型株-大型株の5日騰落の差＝規模のローテーション、低PBR-高PBRの20日騰落の差＝割安株の
    # ローテーション）と、20日騰落の全銘柄内の順位（その日の相場に対する相対的な下げの深さ）。すべて t 終値時点で確定
    def _spread(col, key, lo=0.3, hi=0.7):
        if key not in q.columns:
            return pd.Series(np.nan, index=q.index)
        k = q[key].where(q[key] > 0)
        r = k.groupby(q["date"]).rank(pct=True)
        a_ = q[col].where(r <= lo).groupby(q["date"]).transform("median")
        b_ = q[col].where(r >= hi).groupby(q["date"]).transform("median")
        return a_ - b_
    q["size_sp5"] = _spread("ret5", "mcap")
    q["val_sp20"] = _spread("ret20", "pbr")
    q["ret20_xr"] = q.groupby("date")["ret20"].rank(pct=True)
    # 仮説(2026-11-22 41回目)：業種全体の52週高値からの位置（業種の中央値）と、銘柄-業種の差＝業種ごと深く下げたのか銘柄だけか
    q["sec_from_hi"] = q.groupby(["date", "sector"])["from_hi"].transform("median")
    q["from_hi_rel"] = q["from_hi"] - q["sec_from_hi"]
    # 仮説(2026-11-22 42回目)：2日RSI（短期の売られすぎ）・RSIの強気ダイバージェンス（20日安値圏なのにRSI14が20日の最低から戻っている）・
    # その日の市場全体の騰落（中央値、全面安の日に買うか）。すべて t 終値時点で確定
    d2 = q["ret1"].fillna(0)
    up2 = d2.clip(lower=0).groupby(q["code"], sort=False).transform(lambda s: s.rolling(2, min_periods=2).mean())
    dn2 = (-d2.clip(upper=0)).groupby(q["code"], sort=False).transform(lambda s: s.rolling(2, min_periods=2).mean())
    q["rsi2"] = (100 * up2 / (up2 + dn2).replace(0, np.nan))
    lo20c = q.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(20, min_periods=20).min())
    rmin = q.groupby("code", sort=False)["rsi14"].transform(lambda s: s.rolling(20, min_periods=20).min())
    q["rsi_div"] = (q["rsi14"] - rmin).where(q["close"] <= lo20c * 1.03)
    q = _ljoin(q, q.groupby("date")["ret1"].median().rename("mkt_ret1"), on="date", how="left")
    # 仮説(2026-11-22 43回目)：業種内の2日RSIの中央値（業種ぐるみの短期の売られすぎ）。t 終値時点で確定
    q["sec_rsi2"] = q.groupby(["date", "sector"])["rsi2"].transform("median")
    q = _shrink(q)   # 担当3 38周目：途中でも float32 に縮め、add_features の後半のメモリのピークを下げる（Actions の 16GB 対策。最後の _shrink と同じ処理）
    # 仮説(2026-11-22 44回目)：業種の連続下落日数（業種の前日比の中央値がマイナスの日の連続）・当日の騰落を20日ボラで割った値
    # （その日のショックの大きさ）・業種内で60日安値をつけた銘柄の割合（業種ぐるみの投げ売り）。すべて t 終値時点で確定
    if "sector" in q.columns and "sec_ret1" in q.columns:
        sr1 = q.groupby(["date", "sector"])["sec_ret1"].first().sort_index()
        sdn = (sr1 < 0).astype(int)
        sgrp = (sdn == 0).groupby(level=1).cumsum()
        sstk = sdn.groupby([sdn.index.get_level_values(1), sgrp]).cumsum().astype(float).rename("sec_dn_streak").reset_index()
        q = _ljoin(q, sstk, on=["date", "sector"], how="left")
        q["sec_lo60_frac"] = (q["low"] <= q["lo60"]).astype(float).where(q["lo60"].notna()).groupby([q["date"], q["sector"]]).transform("mean")
    else:
        q["sec_dn_streak"] = q["sec_lo60_frac"] = np.nan
    q["ret1_z"] = q["ret1"] / q["vol20"].replace(0, np.nan)
    # 仮説(2026-11-22 45回目)：業種の急落状態（業種内の20日騰落-15%以下の割合≥15%）の連続日数＝業種ぐるみの急落の初期か長期化か、
    # 業種内の5日騰落の順位（0=最も下げた）＝業種の中でも直近さらに売られたか。どちらも t 終値時点で確定
    if "sector" in q.columns:
        scs2 = q.groupby(["date", "sector"])["sec_crash"].first().sort_index()
        son = (scs2 >= 0.15).astype(int)
        sg2 = (son == 0).groupby(level=1).cumsum()
        scd = son.groupby([son.index.get_level_values(1), sg2]).cumsum().astype(float).where(scs2.notna()).rename("sec_crash_days").reset_index()
        q = _ljoin(q, scd, on=["date", "sector"], how="left")
        q["sec_rank5"] = q.groupby(["date", "sector"])["ret5"].rank(pct=True)
    else:
        q["sec_crash_days"] = q["sec_rank5"] = np.nan
    # 仮説(2026-11-22 46回目)：業種内の営業利益の前年同期比の中央値（業種の業績の向き）。発表済みの決算のみ
    q["sec_op_yoy"] = q.groupby(["date", "sector"])["op_yoy"].transform("median") if "op_yoy" in q.columns else np.nan
    # 仮説(2026-11-22 46回目2周目)：業種の5日騰落の業種間の順位（0=最も下げた業種、短期の業種ローテーション）・
    # 20日高値（終値）からの下落率（直近の戻り高値からの深さ）。t 終値時点で確定
    if "sector" in q.columns:
        s5r = q.groupby(["date", "sector"])["sec5"].first()
        q["sec5_rank"] = s5r.groupby(level=0).rank(pct=True).reindex(pd.MultiIndex.from_arrays([q["date"], q["sector"]])).values
    else:
        q["sec5_rank"] = np.nan
    q["dd20"] = q["close"] / q.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(20, min_periods=20).max()) - 1
    # 仮説(53回目22周目 担当1)：業種のローテーション＝ディフェンシブ業種（食料品・医薬品・電気ガス・陸運）への逃避度。
    # ディフェンシブ−それ以外の20日・5日騰落の差（中央値）。5日の差がマイナス＝逃避が巻き戻り始めた。t 終値で確定
    if "sector" in q.columns:
        _df = q["sector"].isin(["食料品", "医薬品", "電気･ガス業", "陸運業"])
        q["is_def"] = _df.astype(float).where(q["sector"].notna() & (q["sector"] != "不明"))
        # 仮説(2026-12-01 担当1 129周目)：電気機器（半導体・電子部品を含む）か。夜間の下げ×業種急落が電気機器に偏るため、それ以外でも効くかを5年分で確かめる
        q["is_elec"] = (q["sector"] == "電気機器").astype(float).where(q["sector"].notna() & (q["sector"] != "不明"))
        # 仮説(2026-12-18 担当1 6周目)：金融業（銀行・証券・保険・その他金融）か。急落の軸の中で金利と連動する金融株は戻りが弱い（速報：軸の金融 63件 36.5%）
        q["is_fin"] = q["sector"].isin(["銀行業", "証券･商品先物取引業", "保険業", "その他金融業"]).astype(float).where(q["sector"].notna() & (q["sector"] != "不明"))
        for _w in (20, 5):
            _a = q[f"ret{_w}"].where(q["is_def"] == 1).groupby(q["date"]).transform("median")
            _b = q[f"ret{_w}"].where(q["is_def"] == 0).groupby(q["date"]).transform("median")
            q[f"def_sp{_w}"] = _a - _b
        # 仮説(2026-12-03 担当1 163周目)：銀行株−それ以外の20日・5日騰落の差（中央値）。銀行株は金利・信用不安に最も敏感で、
        # 銀行株だけが崩れている局面（信用不安）か、銀行株が先に戻り始めた局面か。t 終値で確定
        _bk = q["sector"] == "銀行業"
        for _w in (20, 5):
            q[f"bank_sp{_w}"] = (q[f"ret{_w}"].where(_bk).groupby(q["date"]).transform("median")
                                 - q[f"ret{_w}"].where(~_bk & q["sector"].notna()).groupby(q["date"]).transform("median"))
        # 仮説(2026-12-03 担当1 165周目)：不動産株−それ以外の20日騰落の差（中央値）。不動産は銀行と逆に金利上昇で売られる業種。
        # 銀行株の相対の強さ（bank_sp20）が「金利」の代わりか「信用不安の無さ」の代わりかを、逆の金利感応度の業種で切り分ける。t 終値で確定
        _re = q["sector"] == "不動産業"
        q["re_sp20"] = (q["ret20"].where(_re).groupby(q["date"]).transform("median")
                        - q["ret20"].where(~_re & q["sector"].notna()).groupby(q["date"]).transform("median"))
    else:
        q["is_fin"] = q["is_def"] = q["def_sp20"] = q["def_sp5"] = q["is_elec"] = q["bank_sp20"] = q["bank_sp5"] = q["re_sp20"] = np.nan
    # 仮説(2026-11-22 47回目)：製造業-非製造業の20日騰落の差（景気敏感株のローテーション）・業種の20日騰落の業種間のばらつき
    # （業種ローテーションの激しさ）・業種内のボラ拡大(5日/60日)の中央値（業種ぐるみの変動の拡大）。すべて t 終値時点で確定
    if "sector" in q.columns and "mfg" in q.columns:
        _m = q["ret20"].where(q["mfg"] == 1).groupby(q["date"]).transform("median")
        _n = q["ret20"].where(q["mfg"] == 0).groupby(q["date"]).transform("median")
        q["mfg_sp20"] = _m - _n
    # 仮説(2026-11-24 担当1 92周目)：モメンタムの崩れ（5日前までの60日騰落の上位3割−下位3割の、直近5日騰落の中央値の差。大きくマイナス=勝ち組の投げ売り）。
    # 市場全体の値で t 終値で確定。（バリュー/グロースの val_sp20 は既存＝上の _spread("ret20", "pbr")。94周目に重複を削除）
    _mr =q.groupby("code", sort=False)["ret60"].shift(5).groupby(q["date"]).rank(pct=True)
    q["mom_sp5"] = (q["ret5"].where(_mr >= 0.7).groupby(q["date"]).transform("median")
                    - q["ret5"].where(_mr <= 0.3).groupby(q["date"]).transform("median"))
    if "sector" in q.columns and "mfg" in q.columns:
        _sd = q.groupby(["date", "sector"])["sec20"].first().groupby(level=0).std().rename("xsec_disp20")
        q = _ljoin(q, _sd, on="date", how="left")
        q["sec_vol_exp"] = q.groupby(["date", "sector"])["vol_exp"].transform("median")
        # 仮説(2026-11-22 担当2)：業種間のばらつき（採用ルールの柱）の派生。5日での広がり・60日平均に対する倍率
        # （ばらつきが急に広がった日か）・その業種の20日騰落の業種間の順位（0=最も下げた業種）。t 終値時点で確定
        _sd = _sd.sort_index()
        q["xsec_disp_chg5"] = q["date"].map(_sd - _sd.shift(5))
        q["xsec_disp_rel60"] = q["date"].map(_sd / _sd.rolling(60, min_periods=40).mean())
        # 仮説(2026-11-22 担当2 35周目)：ばらつきの直近10日の最大に対する位置（1=今日が山＝下げが最も広がった日、
        # 1未満=山を越えて縮み始めた）と、直近10日でばらつき≥4%の日数（局面の何日目か）。t 終値時点で確定
        q["xsec_disp_pk10"] = q["date"].map(_sd / _sd.rolling(10, min_periods=5).max())
        q["xsec_disp_d4"] = q["date"].map((_sd >= 0.04).astype(float).rolling(10, min_periods=5).sum())
        # 仮説(2026-11-23 担当2 39周目)：同業種急落≥15%（業種内で20日騰落-15%以下の割合）の業種の数と、その5日変化。
        # 信号が大量に出る日（多くの業種が同時に投げ売られた日）ほど勝つという点検結果の、判定日に分かる形。t 終値で確定
        _cn = (q.groupby(["date", "sector"])["sec_crash"].first() >= 0.15).groupby(level=0).sum().sort_index()
        q["crash_sec_n"] = q["date"].map(_cn).astype(float)
        q["crash_sec_chg5"] = q["date"].map(_cn - _cn.shift(5)).astype(float)
        _rk = q.groupby(["date", "sector"])["sec20"].first().groupby(level=0).rank(pct=True).rename("sec20_rank")
        q = _ljoin(q, _rk.reset_index(), on=["date", "sector"], how="left")
        # 仮説(2026-11-23 担当1 73周目)：業種のローテーション。業種の順位の20日変化（主力から売られる側へ回ったか）と、
        # 20〜80日前の順位の最大（少し前まで上位＝資金が抜けた業種）。業種×日付の表で計算、t 終値で確定
        _rw = _rk.unstack("sector").sort_index()
        _chg = _rw - _rw.shift(20)
        _pmx = _rw.shift(20).rolling(60, min_periods=40).max()
        _mi = pd.MultiIndex.from_arrays([q["date"], q["sector"]])   # merge で表全体を複製しない（Actions のメモリ対策）
        q["sec_rank_chg20"] = _chg.stack().reindex(_mi).to_numpy()
        q["sec_rank_pmax"] = _pmx.stack().reindex(_mi).to_numpy()
        del _rw, _chg, _pmx, _mi
    else:
        q["sec_rank_chg20"] = q["sec_rank_pmax"] = np.nan
        q["mfg_sp20"] = q["xsec_disp20"] = q["sec_vol_exp"] = np.nan
        q["xsec_disp_chg5"] = q["xsec_disp_rel60"] = q["sec20_rank"] = np.nan
        q["xsec_disp_pk10"] = q["xsec_disp_d4"] = q["crash_sec_n"] = q["crash_sec_chg5"] = np.nan
    # 仮説(2026-11-22 48回目)：陽の包み足（前日陰線を当日陽線が包む＝売りの一巡）・安値の連続切り下げ日数・
    # 直下の価格の節目（100円・1000円などの区切り）からの距離（節目が下値の支えになるか）。すべて t 終値時点で確定
    _g = q.groupby("code", sort=False)
    _po, _pc, _pl = _g["open"].shift(1), _g["close"].shift(1), _g["low"].shift(1)
    q["engulf"] = ((_pc < _po) & (q["close"] > q["open"]) & (q["close"] >= _po) & (q["open"] <= _pc)).astype(float)
    q.loc[_pc.isna(), "engulf"] = np.nan
    _ll = (q["low"] < _pl).astype(int)
    q["ll_streak"] = _ll.groupby([q["code"], (_ll == 0).groupby(q["code"]).cumsum()]).cumsum()
    _unit = 10 ** np.floor(np.log10(q["close"].where(q["close"] > 0)))
    q["rnd_up"] = q["close"] / (np.floor(q["close"] / _unit) * _unit) - 1
    # 仮説(2026-11-22 49回目)：業種内の大型株（時価総額上位3割）の5日騰落の中央値-業種全体の中央値（業種のリーダーが先に戻っているか）・
    # 2度目の急落か（t-60〜t-21 の間に20日騰落-15%以下の日があったか）。どちらも t 終値時点で確定
    if "sec_mcap_rank" in q.columns and "sector" in q.columns and q["sec_mcap_rank"].notna().any():
        _big5 = q["ret5"].where(q["sec_mcap_rank"] >= 0.7).groupby([q["date"], q["sector"]]).transform("median")
        q["sec_lead5"] = _big5 - q.groupby(["date", "sector"])["ret5"].transform("median")
        # 仮説(2026-12-16 担当1)：業種の大型株(時価総額上位3割)の20日騰落の中央値と、その銘柄の20日騰落との差。大型株も一緒に売られた
        #  (業種ごとの資金の流出)か、その銘柄だけが売られたか。5年分で「みんな一緒に売られた下げ」が戻りやすいので20日の窓で見る。t 終値で確定
        q["sec_big20"] = q["ret20"].where(q["sec_mcap_rank"] >= 0.7).groupby([q["date"], q["sector"]]).transform("median")
        q["big_gap20"] = q["sec_big20"] - q["ret20"]
    else:
        q["sec_lead5"] = np.nan
        q["sec_big20"] = q["big_gap20"] = np.nan
    _cr = (q["ret20"] <= -0.15).astype(float).where(q["ret20"].notna())
    q["prior_crash"] = _cr.groupby(q["code"], sort=False).transform(lambda s: s.shift(20).rolling(40, min_periods=20).max())
    # 仮説(2026-11-22 50回目)：20日の値動きの効率（|20日騰落|/日次騰落の絶対値の合計。1に近い=一方向に整然と下げた、0に近い=上下に振れながら）・
    # 20日の出来高加重平均価格(VWAP)からの乖離（直近20日に買った人の平均取得価格からの距離＝含み損の大きさ）。どちらも t 終値時点で確定
    _gc = q.groupby("code", sort=False)
    _r1a = _gc["close"].pct_change().abs()
    _sabs = _r1a.groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=20).sum())
    _lr20 = np.log(q["close"] / _gc["close"].shift(20)).abs()
    q["eff20"] = (_lr20 / _sabs).where(_sabs > 0)
    # 仮説(2026-12-16 担当1)：効率の長い窓(60日)と、業種全体の下げのまっすぐさ（符号つき効率の業種中央値。マイナスほど業種ごと一方向に下げた）。
    #  手元8か月で「まっすぐ売られた下げ」(eff20≥0.5)が推奨の軸で効いたので、業種単位・長い期間でも見る。t 終値で確定
    _sabs60 = _r1a.groupby(q["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=60).sum())
    q["eff60"] = (np.log(q["close"] / _gc["close"].shift(60)).abs() / _sabs60).where(_sabs60 > 0)
    _effs = (np.log(q["close"] / _gc["close"].shift(20)) / _sabs).where(_sabs > 0)
    q["sec_eff20"] = _effs.groupby([q["date"], q["sector"]]).transform("median") if "sector" in q.columns else np.nan
    del _sabs60, _effs
    _pv = (q["close"] * q["volume"]).groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=20).sum())
    _vv = q["volume"].groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=20).sum())
    q["vwap_dev20"] = (q["close"] / (_pv / _vv) - 1).where(_vv > 0)
    # 仮説(2026-12-04 担当1 187周目)：引けの買い圧力＝終値と当日の平均約定価格（売買代金/出来高）の差。プラス＝引けにかけて
    # 平均より高く買われた（下値で買いが入り引けまで続いた）。値幅の中の位置（clpos）と違い、出来高の多い時間帯の価格と比べる。
    # 5日平均と市場全体の中央値も。売買代金・出来高・終値とも t の確定値
    if "turnover_value" in q.columns:
        _ap = (q["turnover_value"] / q["volume"].where(q["volume"] > 0)).where(q["turnover_value"] > 0)
        q["cl_vwap1"] = (q["close"] / _ap - 1).clip(-0.2, 0.2)
        q["cl_vwap5"] = q["cl_vwap1"].groupby(q["code"], sort=False).transform(lambda s: s.rolling(5, min_periods=4).mean())
        q["mkt_cl_vwap"] = q["cl_vwap1"].groupby(q["date"]).transform("median")
        # 仮説(2026-12-04 担当1 188周目)：引けの買い圧力の続き方（直近5日で終値≥平均約定価格だった日数）と、業種全体の引けの強さ
        # （同じ業種の中央値。sector 列がこの時点で無ければ後で計算しない）。t の確定値のみ
        q["cl_up_cnt5"] = (q["cl_vwap1"] >= 0).astype(float).where(q["cl_vwap1"].notna()).groupby(q["code"], sort=False).transform(lambda s: s.rolling(5, min_periods=4).sum())
        if "sector" in q.columns:
            q["sec_cl_vwap"] = q["cl_vwap1"].groupby([q["date"], q["sector"]]).transform("median")
        else:
            q["sec_cl_vwap"] = np.nan
    else:
        q["cl_vwap1"] = q["cl_vwap5"] = q["mkt_cl_vwap"] = q["cl_up_cnt5"] = q["sec_cl_vwap"] = np.nan
    # 仮説(2026-11-22 51回目)：業種の投げ売りのピーク越え（業種内の60日安値割合−直近5日の最大値。マイナス=投げ売りが峠を越えた）・
    # 市場全体のボラ拡大（全銘柄の前日比の中央値の5日標準偏差/60日標準偏差）・高値の連続切り下げ日数。すべて t 終値時点で確定
    if "sec_lo60_frac" in q.columns and q["sec_lo60_frac"].notna().any():
        _st = q[["date", "sector", "sec_lo60_frac"]].dropna().drop_duplicates(["date", "sector"]).sort_values("date")
        _st["_pk5"] = _st.groupby("sector")["sec_lo60_frac"].transform(lambda s: s.rolling(5, min_periods=3).max())
        _st = (_st["sec_lo60_frac"] - _st["_pk5"]).set_axis(pd.MultiIndex.from_frame(_st[["date", "sector"]]))
        q["sec_lo60_off"] = pd.MultiIndex.from_frame(q[["date", "sector"]]).map(_st).astype(float)
    else:
        q["sec_lo60_off"] = np.nan
    _m1 = q.groupby("date")["ret1"].median().sort_index()
    _rvx = _m1.rolling(5, min_periods=5).std() / _m1.rolling(60, min_periods=40).std()
    q["mkt_rv_exp"] = q["date"].map(_rvx)
    _ph = q.groupby("code", sort=False)["high"].shift(1)
    _lh = (q["high"] < _ph).astype(int)
    q["lh_streak"] = _lh.groupby([q["code"], (_lh == 0).groupby(q["code"]).cumsum()]).cumsum()
    # 仮説(2026-11-22 51回目3周目)：市場全体のボラ拡大の峠越え（当日の値−直近5日の最大値。マイナス=乱高下が収まりつつある）・
    # 市場全体の下げの速さ（5日騰落の中央値/20日騰落の中央値。市場が20日で2%以上下げている日のみ。1に近い=直近5日で一気に下げた）
    _rvo = _rvx - _rvx.rolling(5, min_periods=3).max()
    q["mkt_rv_off"] = q["date"].map(_rvo)
    if {"mkt5", "mkt20"} <= set(q.columns):
        q["mkt_speed"] = (q["mkt5"] / q["mkt20"]).where(q["mkt20"] <= -0.02)
    else:
        q["mkt_speed"] = np.nan
    # 仮説(2026-11-22 52回目)：市場全体の売買代金のうち下落銘柄が占める割合（件数でなく金額で見た売り圧力）の当日値と5日平均
    _tv = q["turnover_value"] if "turnover_value" in q.columns else q["close"] * q["volume"]
    _dn = _tv.where(q["ret1"] < 0, 0.0).groupby(q["date"]).sum() / _tv.groupby(q["date"]).sum().replace(0, np.nan)
    _dn = _dn.sort_index()
    q["mkt_dn_tv"] = q["date"].map(_dn)
    q["mkt_dn_tv5"] = q["date"].map(_dn.rolling(5, min_periods=4).mean())
    # 仮説(2026-11-22 担当2)：市場との連動の変化。市場全体の日次騰落(中央値)との20日相関・60日相関の差
    # （急落で個別株が市場と一緒に売られた＝連れ安か）と、全銘柄の20日相関の平均（相場全体が一斉に動いている度合い）。t 終値時点で確定
    if "mkt_ret1" in q.columns:
        _mr = q["mkt_ret1"]
        def _cr(w, mp):
            rr = lambda s: s.groupby(q["code"]).transform(lambda x: x.rolling(w, min_periods=mp).mean())
            c = rr(q["ret1"] * _mr) - rr(q["ret1"]) * rr(_mr)
            v = (rr(q["ret1"] ** 2) - rr(q["ret1"]) ** 2) * (rr(_mr ** 2) - rr(_mr) ** 2)
            return c / np.sqrt(v.where(v > 0))
        q["mkt_corr20"] = _cr(20, 15)
        q["mkt_corr_chg"] = q["mkt_corr20"] - _cr(60, 40)
        q["mkt_corr_avg"] = q.groupby("date")["mkt_corr20"].transform("mean")
    else:
        q["mkt_corr20"] = q["mkt_corr_chg"] = q["mkt_corr_avg"] = np.nan
    q = _shrink(q)   # 担当3 38周目：途中でも float32 に縮め、add_features の後半のメモリのピークを下げる（Actions の 16GB 対策。最後の _shrink と同じ処理）
    # 仮説(2026-11-22 53回目 担当1)：季節性・投資家心理
    #  disc_season 市場全体で直近10日以内に決算を発表した銘柄の割合（決算シーズンの最中か）
    #  mkt_disc_ret 直近10日以内に発表した銘柄の決算反応(disc_ret)の中央値（その決算シーズンの地合い。20銘柄以上の日のみ）
    #  round_up 上の切りのよい株価（桁の半分単位：1234円→1500円）までの距離（+10%の手前に節目があるか）
    if "since_disc" in q.columns:
        _rec = (q["since_disc"] <= 10)
        q["disc_season"] = q["date"].map(_rec.groupby(q["date"]).mean())
        if "disc_ret" in q.columns:
            _dr = q["disc_ret"].where(_rec)
            _cnt = _dr.groupby(q["date"]).count()
            q["mkt_disc_ret"] = q["date"].map(_dr.groupby(q["date"]).median().where(_cnt >= 20))
            # 仮説(53回目6周目 担当1)：同業他社の決算反応の波及＝同じ業種で直近10日に発表した銘柄の決算反応の中央値（3銘柄以上）
            _g = [q["date"], q["sector"]]
            _sc = _dr.groupby(_g).transform("count")
            q["sec_disc_ret"] = _dr.groupby(_g).transform("median").where(_sc >= 3)
            q["sec_disc_ret"] = q.groupby(["date", "sector"])["sec_disc_ret"].transform("max")
        else:
            q["mkt_disc_ret"] = np.nan
            q["sec_disc_ret"] = np.nan
    else:
        q["sec_disc_ret"] = np.nan
        q["disc_season"] = np.nan
        q["mkt_disc_ret"] = np.nan
    # 仮説(53回目4周目 担当1)：業種全体の為替の追い風（業種内の fx_tail20 の中央値）と、銘柄の追い風−業種の中央値
    if "fx_tail20" in q.columns:
        q["sec_fx_tail20"] = q.groupby(["date", "sector"])["fx_tail20"].transform("median")
        q["sec_us_tail20"] = q.groupby(["date", "sector"])["us_tail20"].transform("median") if "us_tail20" in q.columns else np.nan
        q["fx_tail_rel"] = q["fx_tail20"] - q["sec_fx_tail20"]
    else:
        q["sec_fx_tail20"] = q["fx_tail_rel"] = q["sec_us_tail20"] = np.nan
    # 仮説(2026-12-19 担当1 21周目)：米国株との相関が低い銘柄の急落が戻りやすい（20周目）のは、業種の性質（内需業種）か銘柄固有か。
    # 業種の中央値と、それとの差を分けて見る
    if "us_corr60" in q.columns and "sector" in q.columns:
        q["sec_us_corr"] = q.groupby(["date", "sector"])["us_corr60"].transform("median")
        q["us_corr_rel"] = q["us_corr60"] - q["sec_us_corr"]
    else:
        q["sec_us_corr"] = q["us_corr_rel"] = np.nan
    # 仮説(53回目10周目 担当1)：月替わりの季節性＝前月の月間騰落（前月末/前々月末の終値。当月に入れば確定済み）と月初来騰落（前月末→t）
    _ym = q["date"].dt.year * 12 + q["date"].dt.month
    # 2026-11-30 担当1：q.assign(...) は表全体（約380列）を複製してメモリの山になっていたため、必要な列だけで集計（結果は同じ）
    _me = pd.DataFrame({"code": q["code"].values, "_ym": _ym.values, "close": q["close"].values}).groupby(["code", "_ym"], sort=False)["close"].last().rename("_mc").reset_index()
    _me = _me.sort_values(["code", "_ym"])
    _me["_pm_ret"] = _me.groupby("code")["_mc"].pct_change()
    _me["_ym"] = _me["_ym"] + 1      # 翌月から使う
    _mm = q[["code"]].assign(_ym=_ym).merge(_me[["code", "_ym", "_mc", "_pm_ret"]], on=["code", "_ym"], how="left")
    q["pm_ret"] = _mm["_pm_ret"].values
    q["mtd_ret"] = (q["close"] / _mm["_mc"].values - 1)
    # 仮説(2026-12-03 担当1 159周目)：年初来騰落（前年末の終値→t）。年末（11〜12月）の損失確定売り（節税売り）で年初来の負け銘柄が売られ、年明けに戻る季節性
    _yr = q["date"].dt.year
    _ye = pd.DataFrame({"code": q["code"].values, "_y": _yr.values, "close": q["close"].values}).groupby(["code", "_y"], sort=False)["close"].last().rename("_yc").reset_index()
    _ye["_y"] = _ye["_y"] + 1        # 翌年から使う（前年末の終値は確定済み）
    _yy = q[["code"]].assign(_y=_yr.values).merge(_ye, on=["code", "_y"], how="left")
    q["ytd_ret"] = (q["close"] / _yy["_yc"].values - 1)
    # 仮説(2026-12-03 担当1 159周目)：日次騰落の尖度(60日)＝ふだんは静かで時々大きく飛ぶ銘柄か（歪度 skew60 とは別の形）
    q["kurt60"] = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(60, min_periods=40).kurt())
    # 仮説(53回目12周目 担当1)：値幅制限（東証の制限値幅表）＝前日終値の価格帯ごとの制限値幅の95%以上動いて引けた日数（直近20日）。
    # 分割の調整後の株価なので厳密ではない（目安）。t 終値時点で確定
    _pc = q.groupby("code", sort=False)["close"].shift(1)
    _br = [100, 200, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 50000, 70000, 100000]
    _lw = [30, 50, 80, 100, 150, 300, 400, 500, 700, 1000, 1500, 3000, 4000, 5000, 7000, 10000, 15000, 30000]
    _lim = pd.Series(np.array(_lw, dtype=float)[np.searchsorted(_br, _pc.fillna(0).values, side="right")], index=q.index).where(_pc > 0)
    _d = q["close"] - _pc
    _ldn = (_d <= -0.95 * _lim).astype(float).where(_lim.notna())
    _lup = (_d >= 0.95 * _lim).astype(float).where(_lim.notna())
    q["lim_dn20"] = _ldn.groupby(q["code"]).transform(lambda x: x.rolling(20, min_periods=15).sum())
    q["lim_up20"] = _lup.groupby(q["code"]).transform(lambda x: x.rolling(20, min_periods=15).sum())
    # 仮説(53回目25周目 担当1)：下げの形＝直近20日の大陰線（前日比-5%以下）の日数と、20日の下げ（≤-5%の銘柄）のうち大陰線の日の下げの割合
    # （数回の急落で下げたか、じわじわ下げたか）。t 終値で確定
    _bd = q["ret1"].where(q["ret1"] <= -0.05, 0.0).where(q["ret1"].notna())
    q["big_dn20"] = (_bd < 0).astype(float).where(_bd.notna()).groupby(q["code"]).transform(lambda x: x.rolling(20, min_periods=15).sum())
    _bds = _bd.groupby(q["code"]).transform(lambda x: x.rolling(20, min_periods=15).sum())
    q["big_dn_share"] = (_bds / q["ret20"].where(q["ret20"] <= -0.05)).clip(0, 2)
    # 仮説(2026-12-04 担当2 172周目)：2度目の急落＝21〜60営業日前（今の20日の窓と重ならない期間）にも20日騰落≤-15%だった日数。
    # 手元8か月では同じ信号日・同じボラ帯の中でも ≥1 の方が勝ちやすい（≤-15% で +21pt）。t 時点で確定した過去の値だけ
    _c15 = (q["ret20"] <= -0.15).astype("float32").where(q["ret20"].notna())
    q["crash_d40"] = _c15.groupby(q["code"]).shift(21).groupby(q["code"]).transform(lambda x: x.rolling(40, min_periods=30).sum())
    # 担当2 176周目：市場全体で、今急落中（20日騰落≤-15%）の銘柄のうち2度目の急落（crash_d40≥1）の割合（局面の性質。t で確定）
    _cr = q["ret20"] <= -0.15
    _x2 = (_cr & (q["crash_d40"] >= 1)).groupby(q["date"]).sum()
    _n2 = (_cr & q["crash_d40"].notna()).groupby(q["date"]).sum()
    _ok2 = q["crash_d40"].notna().groupby(q["date"]).sum() >= 500
    q["mkt_crash2"] = q["date"].map((_x2 / _n2.where(_n2 >= 20)).where(_ok2)).astype("float32")
    _c = q["close"].where(q["close"] > 0)
    _unit = (10.0 ** np.floor(np.log10(_c))) / 2
    q["round_up"] = (np.floor(_c / _unit) + 1) * _unit / _c - 1
    # 仮説(2026-12-05 担当1 229周目・投資家心理)：直近5日で切りのよい株価（桁の半分単位）を何段割り込んだか。節目割れの投げ売り（損切りの集中）の後は戻りやすいか。
    # 単位は t の終値の桁で決め、5営業日前の終値（分割調整後）と比べる。t 終値で確定
    _c5 = _c.groupby(q["code"], sort=False).shift(5)
    q["rnd_x5"] = (np.floor(_c5 / _unit) - np.floor(_c / _unit)).clip(lower=0).where(_c5.notna() & _c.notna())
    # 仮説(2026-11-22 担当2)：値幅制限（東証の制限値幅表）いっぱいまで下げて安値引け＝ストップ安（需給の投げ）・ストップ高。
    # 前日終値（分割調整後のため、分割前の期間は近似）から制限値幅を求め、前日比が制限値幅の9割以上で安値(高値)引けの日。t 終値で確定
    _pc = q.groupby("code", sort=False)["close"].shift(1)
    _edges = [100, 200, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 50000, 70000, 100000, 150000, 200000, 300000, 500000]
    _lims = [30, 50, 80, 100, 150, 300, 400, 500, 700, 1000, 1500, 3000, 4000, 5000, 7000, 10000, 15000, 30000, 40000, 50000, 70000, 100000]
    _lim = pd.Series(np.array(_lims, dtype=float)[np.searchsorted(_edges, _pc.fillna(0).to_numpy(), side="right")], index=q.index).where(_pc.notna())
    _sl = ((q["close"] - _pc <= -0.9 * _lim) & (q["close"] <= q["low"] * 1.001)).astype(float).where(_pc.notna())
    _sh = ((q["close"] - _pc >= 0.9 * _lim) & (q["close"] >= q["high"] * 0.999)).astype(float).where(_pc.notna())
    q["stop_lo5"] = _sl.groupby(q["code"]).transform(lambda x: x.rolling(5, min_periods=5).sum())
    q["stop_hi20"] = _sh.groupby(q["code"]).transform(lambda x: x.rolling(20, min_periods=20).sum())
    # 仮説(2026-12-04 担当1 203周目)：銘柄自身が投機の対象だったか＝直近60日でストップ高で引けた日数（195周目の業種の投機熱の銘柄版）。t の確定値のみ
    q["stop_hi60"] = _sh.groupby(q["code"]).transform(lambda x: x.rolling(60, min_periods=40).sum())
    q["mkt_stop_lo"] = _sl.groupby(q["date"]).transform("mean")
    # 仮説(2026-12-04 担当1 193周目)：市場全体の投機熱＝ストップ高で引けた銘柄の割合（5日平均）と、ストップ高−ストップ安の割合の差（5日平均）。
    # 個人の投機マネーが残っている（急落中でも値幅取りの買いが入る）局面か、投機熱が冷えた局面か。t の確定値のみ
    _msh = _sh.groupby(q["date"]).mean().sort_index()
    _msl = _sl.groupby(q["date"]).mean().sort_index()
    q["mkt_stop_hi5"] = q["date"].map(_msh.rolling(5, min_periods=4).mean())
    q["mkt_stop_net5"] = q["date"].map((_msh - _msl).rolling(5, min_periods=4).mean())
    # 相対版：ストップ高の割合（5日平均）/ 60日平均（市場の構造で水準が変わるため、5年分では相対で見る）
    q["mkt_stop_hi_rel"] = q["date"].map(_msh.rolling(5, min_periods=4).mean() / _msh.rolling(60, min_periods=40).mean())
    # 仮説(2026-12-04 担当1 199周目)：投機熱の別の物差し＝前日比+10%以上で引けた銘柄の割合（5日平均）と60日平均との比。
    # 値幅制限の表に頼らない（193周目の結果が物差しに依存しないかの確認）。t の確定値のみ
    _u10 = (q["ret1"] >= 0.10).astype(float).where(q["ret1"].notna()).groupby(q["date"]).mean().sort_index()
    q["mkt_up10_5"] = q["date"].map(_u10.rolling(5, min_periods=4).mean())
    # 仮説(2026-12-04 担当1 202周目)：投機熱の峠越え＝ストップ高の割合(5日平均)の直近10日の最大に対する比（1未満で小さい＝熱が冷め始めた）。
    _h5 = _msh.rolling(5, min_periods=4).mean()
    q["mkt_stop_cool"] = q["date"].map(_h5 / _h5.rolling(10, min_periods=8).max())
    q["mkt_up10_rel"] = q["date"].map(_u10.rolling(5, min_periods=4).mean() / _u10.rolling(60, min_periods=40).mean())
    # 仮説(2026-12-04 担当1 195周目)：業種の投機熱＝同じ業種でストップ高で引けた銘柄の割合（20日平均）と、市場全体の同じ値との差。
    # 投機の集まった業種の崩れか、投機と無縁の業種の崩れか。t の確定値のみ
    if "sector" in q.columns:
        _ssh = _sh.groupby([q["sector"], q["date"]]).mean().sort_index()
        _ssh20 = _ssh.groupby(level=0).transform(lambda x: x.rolling(20, min_periods=15).mean()).rename("sec_stop_hi20")
        q[_ssh20.name] = _sdcol(q, _ssh20)
        q["sec_stop_rel20"] = q["sec_stop_hi20"] - q["date"].map(_msh.rolling(20, min_periods=15).mean())
        # 仮説(2026-12-04 担当1 201周目)：業種の投げ＝同じ業種でストップ安で引けた銘柄の割合（5日平均）。業種ぐるみの投げ売りが
        # 起きたか（需給の売り切り）。t の確定値のみ
        _ssl = _sl.groupby([q["sector"], q["date"]]).mean().sort_index()
        _ssl5 = _ssl.groupby(level=0).transform(lambda x: x.rolling(5, min_periods=4).mean()).rename("sec_stop_lo5")
        q[_ssl5.name] = _sdcol(q, _ssl5)
    else:
        q["sec_stop_hi20"] = q["sec_stop_rel20"] = q["sec_stop_lo5"] = np.nan
    # 仮説(2026-11-22 担当2)：20日の下げのうち決算発表後の反応が占める割合（決算が原因の下げか、地合い・需給の下げか）。
    # 直近20日以内に発表が無い銘柄は0。disc_ret・ret20 とも t 終値で確定
    if "disc_ret" in q.columns:
        _ds = (q["disc_ret"] / q["ret20"]).where((q["ret20"] < -0.05) & q["disc_ret"].notna())
        q["disc_share"] = _ds.clip(-1, 2).where(q["disc_ret"].notna(), 0.0).where(q["ret20"].notna())
    else:
        q["disc_share"] = np.nan
    # 仮説(2026-11-22 担当2)：日本市場全体（日次騰落の中央値）と前夜の米国株(S&P500)の20日相関とその60日相関からの変化
    # （日本だけの下げ＝米国と切り離された下げか、世界同時の下げか）。sp500_ret1 は前日までの確定値
    if "sp500_ret1" in q.columns and "mkt_ret1" in q.columns:
        _dd = q.groupby("date")[["mkt_ret1", "sp500_ret1"]].first().sort_index()
        _c20 = _dd["mkt_ret1"].rolling(20, min_periods=15).corr(_dd["sp500_ret1"])
        _c60 = _dd["mkt_ret1"].rolling(60, min_periods=40).corr(_dd["sp500_ret1"])
        q["mkt_us_corr20"] = q["date"].map(_c20)
        q["mkt_us_corr_chg"] = q["date"].map(_c20 - _c60)
    else:
        q["mkt_us_corr20"] = q["mkt_us_corr_chg"] = np.nan
    # 仮説(2026-12-03 担当1 185周目)：相場全体の値動きの癖（トレンド型か反転型か）。市場全体の日次騰落(中央値)の
    # 1日ずれの自己相関（20日・60日）と、60日の分散比（5日騰落の分散/(5×1日騰落の分散)。1未満＝戻りやすい相場）。t 終値まで
    if "mkt_ret1" in q.columns:
        _m1 = q.groupby("date")["mkt_ret1"].first().sort_index()
        q["mkt_ac20"] = q["date"].map(_m1.rolling(20, min_periods=15).corr(_m1.shift(1)))
        q["mkt_ac60"] = q["date"].map(_m1.rolling(60, min_periods=40).corr(_m1.shift(1)))
        _m5 = _m1.rolling(5).sum()
        q["mkt_vr60"] = q["date"].map(_m5.rolling(60, min_periods=40).var() / (5 * _m1.rolling(60, min_periods=40).var()))
    else:
        q["mkt_ac20"] = q["mkt_ac60"] = q["mkt_vr60"] = np.nan
    cnum =pd.to_numeric(q["code"].str[:4], errors="coerce")
    q["etf"] = cnum.between(1300, 1699) | cnum.between(2500, 2599)
    # 仮説(53回目21周目 担当1)：PBR1倍割れ（東証の資本効率の改善要請で下値の目安になりやすい）。急落で新たに1倍を割ったか
    # （20日前のPBR>1・当日≤1 → 1）、PBRの20日前との比、市場全体（ETF除く）でPBR1倍割れの銘柄の割合（割安感の広がり）。t 終値で確定
    if "pbr" in q.columns:
        _pb = q["pbr"].where(q["pbr"] > 0)
        _pb20 = _pb.groupby(q["code"], sort=False).shift(20)
        q["pbr_cross1"] = ((_pb <= 1.0) & (_pb20 > 1.0)).astype(float).where(_pb.notna() & _pb20.notna())
        q["pbr_vs1"] = _pb - 1.0
        q["mkt_pbr1_frac"] = (_pb <= 1.0).astype(float).where(_pb.notna() & ~q["etf"]).groupby(q["date"]).transform("mean")
        _mf = q.groupby("date")["mkt_pbr1_frac"].first().sort_index()
        q["mkt_pbr1_chg20"] = q["date"].map(_mf - _mf.shift(20))
    else:
        q["pbr_cross1"] = q["pbr_vs1"] = q["mkt_pbr1_frac"] = q["mkt_pbr1_chg20"] = np.nan
    # 仮説(53回目23周目 担当1)：直近の株式分割（調整係数<1 の日＝分割の効力発生日。事前に公表されるので先読みではない）。
    # 分割で最低投資金額が下がり個人の買いが入りやすい。直近60日・120日以内に分割があったか、株式併合（係数>1）があったか
    if "adj_factor" in q.columns:
        _af = q["adj_factor"].fillna(1.0)
        _sp = (_af < 0.999).astype(float)
        _rs = (_af > 1.001).astype(float)
        _g = q["code"]
        q["split60"] = _sp.groupby(_g, sort=False).transform(lambda x: x.rolling(60, min_periods=1).max())
        q["split120"] = _sp.groupby(_g, sort=False).transform(lambda x: x.rolling(120, min_periods=1).max())
        q["rsplit120"] = _rs.groupby(_g, sort=False).transform(lambda x: x.rolling(120, min_periods=1).max())
    else:
        q["split60"] = q["split120"] = q["rsplit120"] = np.nan
    # 結果（未来）: 翌日始値で買い、t+1..t+20 の高値最大
    g = q.groupby("code", sort=False)
    q["buy"] = g["open"].shift(-1)
    q["fmax"] = g["high"].transform(lambda s: s[::-1].rolling(HOLD, min_periods=HOLD).max()[::-1].shift(-1))
    q["fmin"] = g["low"].transform(lambda s: s[::-1].rolling(HOLD, min_periods=HOLD).min()[::-1].shift(-1))
    q["fclose"] = g["close"].shift(-HOLD)
    q["win"] = (q["fmax"] >= q["buy"] * (1 + TP)).astype(float)
    q["pnl"] = np.where(q["win"] == 1, TP, q["fclose"] / q["buy"] - 1)
    q["dd10"] = (q["fmin"] <= q["buy"] * 0.90).astype(float)
    if SL:   # 研究②：損切りあり。保有中に安値が買値×(1−SL)以下になったらその値で売る（その日の始値がすでに下なら始値で売る）。
        #       同じ日に利確と損切りの両方に届いた日は、損切りが先と見なす（保守的）。どちらにも届かなければ HOLD 日目の終値で売る
        _b = q["buy"].to_numpy(float)
        _tp, _sl = _b * (1 + TP), _b * (1 - SL)
        _w = np.zeros(len(q)); _p = np.full(len(q), np.nan); _done = np.zeros(len(q), bool)
        for _k in range(1, HOLD + 1):
            _hk = g["high"].shift(-_k).to_numpy(float); _lk = g["low"].shift(-_k).to_numpy(float)
            _ok = g["open"].shift(-_k).to_numpy(float)
            _s = ~_done & (_lk <= _sl)
            _t = ~_done & ~_s & (_hk >= _tp)
            _p[_s] = np.where((_k > 1) & (_ok[_s] <= _sl[_s]), _ok[_s] / _b[_s] - 1, -SL)
            _p[_t] = TP; _w[_t] = 1
            _done |= _s | _t
        _rest = ~_done
        _p[_rest] = (q["fclose"].to_numpy(float) / _b - 1)[_rest]
        q["win"], q["pnl"] = _w, _p
        del _b, _tp, _sl, _w, _p, _done, _hk, _lk, _ok, _s, _t, _rest
    q.loc[q["fclose"].isna() | q["buy"].isna(), ["win", "pnl", "dd10"]] = np.nan
    # 仮説(2026-11-21 17回目)：その銘柄の過去の+10%到達のしやすさ＝t-20 日以前に買った場合の勝ち（t 終値までに確定済み）の60日平均
    q["hit_hist"] = q.groupby("code", sort=False)["win"].transform(lambda s: s.shift(HOLD).rolling(60, min_periods=40).mean())
    # 仮説(53回目24周目 担当1)：確定済みの過去の結果（t-20 日以前に買った分＝t 終値までに確定）から
    # その銘柄の-10%下落の起きやすさ・平均損益、その銘柄が急落(20日騰落≤-15%)した日に買った場合の勝ち（直近120日）、
    # 市場全体で最近の急落買い（20日騰落≤-15%・売買代金5億円以上）が勝てているか（確定済みの直近20営業日の平均）＝押し目買いの地合い
    _gc = q["code"]
    q["dd_hist"] = q.groupby(_gc, sort=False)["dd10"].transform(lambda s: s.shift(HOLD).rolling(60, min_periods=40).mean())
    q["pnl_hist"] = q.groupby(_gc, sort=False)["pnl"].transform(lambda s: s.shift(HOLD).rolling(60, min_periods=40).mean())
    _cw = q["win"].where(q["ret20"] <= -0.15)
    q["crash_hit_hist"] = _cw.groupby(_gc, sort=False).transform(lambda s: s.shift(HOLD).rolling(120, min_periods=5).mean())
    _ok = (q["ret20"] <= -0.15) & ~q["etf"] & (q["tv20"] >= 5e8)
    _dw = q["win"].where(_ok).groupby(q["date"]).mean().sort_index()
    _dn = q["win"].where(_ok).groupby(q["date"]).count().sort_index()
    _dw = _dw.where(_dn >= 5)
    q["mkt_crash_hit"] = q["date"].map(_dw.shift(HOLD).rolling(20, min_periods=5).mean())
    # 仮説(2026-11-23 担当1 38周目)：業種の急落買いの過去の勝率（同業種で20日騰落≤-15%・売買代金5億円以上を買った分の勝ち、
    # 確定済み=t-20日以前の買い・直近60営業日の日次平均の平均）。業種ごとに急落後の戻りやすさが違うか。
    # grw_sp20/grw_sp5：グロース市場−プライム市場の20日/5日騰落の差（中央値。リスク選好の強さ）。
    # bd_left：月末までの残り平日数（月末の資金の出入り・ドレッシング。平日の暦で数えるので先読みではない）
    if "sector" in q.columns:
        _sw = q["win"].where(_ok).groupby([q["date"], q["sector"]]).agg(["mean", "count"])
        _sw = _sw["mean"].where(_sw["count"] >= 2).unstack().sort_index()
        _sw = _sw.shift(HOLD).rolling(60, min_periods=5).mean().stack()
        _sw.name = "sec_crash_hit"
        q["sec_crash_hit"] = _map_ds(q, _sw)
    else:
        q["sec_crash_hit"] = np.nan
    if "mkt_seg" in q.columns:
        for _w, _nm in ((20, "grw_sp20"), (5, "grw_sp5")):
            _r = q["ret20"] if _w == 20 else q["ret5"]
            _gm = _r.where(q["mkt_seg"] == 3).groupby(q["date"]).median()
            _pm = _r.where(q["mkt_seg"] == 1).groupby(q["date"]).median()
            q[_nm] = q["date"].map(_gm - _pm)
        # 仮説(2026-12-03 担当1 174周目)：売買代金に占めるグロース市場の割合（5日平均）の60日平均からの比。個人の投機熱の代わり
        # （高い＝小型株の値幅取りが盛ん、低い＝個人が手を引いている）。t 終値で確定
        _tvg = q["turnover_value"] if "turnover_value" in q.columns else q["close"] * q["volume"]
        _tall = _tvg.where(q["mkt_seg"].notna()).groupby(q["date"]).sum().sort_index()
        _tg = _tvg.where(q["mkt_seg"] == 3).groupby(q["date"]).sum().reindex(_tall.index)
        _gs = (_tg / _tall.replace(0, np.nan)).rolling(5, min_periods=4).mean()
        q["grw_tv_rel"] = q["date"].map(_gs / _gs.rolling(60, min_periods=40).mean() - 1)
    else:
        q["grw_sp20"] = q["grw_sp5"] = q["grw_tv_rel"] = np.nan
    _ud = pd.Series(pd.to_datetime(q["date"].unique())).sort_values()
    _me = _ud + pd.offsets.MonthEnd(0)
    _bl = np.busday_count((_ud + pd.Timedelta(days=1)).values.astype("datetime64[D]"), (_me + pd.Timedelta(days=1)).values.astype("datetime64[D]"))
    q["bd_left"] = q["date"].map(pd.Series(_bl.astype(float), index=_ud.values))
    q = _shrink(q)   # 担当3 38周目：途中でも float32 に縮め、add_features の後半のメモリのピークを下げる（Actions の 16GB 対策。最後の _shrink と同じ処理）
    # 仮説(2026-11-22 担当1 30周目)：上値の売り圧力（価格帯別の売買代金）と、上に残った窓（窓埋めの目標）
    # ovh10：直近60日の売買代金のうち、その日の平均価格((高+安+終)/3)が t 終値〜+10% の範囲だった割合
    #        （+10%までの間で買って含み損を抱えた人＝戻り売りの多さ。少ないほど+10%に届きやすい仮説）
    # ovh_all：直近60日の売買代金のうち t 終値より上で売買された割合（上に捕まった買い手の多さ）
    # gap_fill：直近40日に開けて埋まっていない下窓（前日安値>当日高値、1%以上）のうち最も近い窓の上端までの距離
    #          （窓なし=9.9。窓埋めの買い戻し・目標価格として+10%に届きやすい仮説）。いずれも t 終値で確定
    from numpy.lib.stride_tricks import sliding_window_view as _swv
    _tp_all = ((q["high"] + q["low"] + q["close"]) / 3).to_numpy(float)
    _tv_all = (q["turnover_value"] if "turnover_value" in q.columns else q["close"] * q["volume"]).to_numpy(float)
    _c_all, _h_all, _l_all = q["close"].to_numpy(float), q["high"].to_numpy(float), q["low"].to_numpy(float)
    _o10 = np.full(len(q), np.nan); _oa = np.full(len(q), np.nan); _gf = np.full(len(q), np.nan); _gc = np.full(len(q), np.nan)
    _sp5 = np.full(len(q), np.nan); _poc = np.full(len(q), np.nan)
    _gage = np.full(len(q), np.nan); _gsz = np.full(len(q), np.nan); _gxs = np.full(len(q), np.nan)
    _gp_all = q["gap"].to_numpy(float) if "gap" in q.columns else np.full(len(q), np.nan)
    _mg_all = q["mkt_gap"].to_numpy(float) if "mkt_gap" in q.columns else np.full(len(q), np.nan)
    for _ix in q.groupby("code", sort=False).indices.values():
        n = len(_ix)
        if n < 41:
            continue
        tp, tv, cc, hh, ll = _tp_all[_ix], np.nan_to_num(_tv_all[_ix]), _c_all[_ix], _h_all[_ix], _l_all[_ix]
        if n >= 60:
            W = 60
            tpw, tvw = _swv(tp, W), _swv(tv, W)
            cl = cc[W - 1:, None]
            tot = tvw.sum(1)
            tot = np.where(tot > 0, tot, np.nan)
            _o10[_ix[W - 1:]] = (tvw * ((tpw > cl) & (tpw <= cl * 1.10))).sum(1) / tot
            _oa[_ix[W - 1:]] = (tvw * (tpw > cl)).sum(1) / tot
            _sp5[_ix[W - 1:]] = (tvw * ((tpw <= cl) & (tpw >= cl * 0.95))).sum(1) / tot
            with np.errstate(invalid="ignore", divide="ignore"):
                _bn = np.clip(np.floor(np.log(tpw / cl) / 0.02), -25, 25)
            _bn = np.nan_to_num(_bn, nan=-25).astype(int) + 25
            _hist = np.zeros((len(cl), 51))
            np.add.at(_hist, (np.repeat(np.arange(len(cl)), W), _bn.ravel()), tvw.ravel())
            _pk = _hist.argmax(1)
            _poc[_ix[W - 1:]] = np.where(np.isfinite(tot), np.exp((_pk - 25 + 0.5) * 0.02) - 1, np.nan)
        G = 40
        top = np.r_[np.nan, ll[:-1]]                         # 前日の安値（窓の上端）
        with np.errstate(invalid="ignore"):
            isg = hh < top * 0.99                            # 下窓
        hw = _swv(np.nan_to_num(hh, nan=-np.inf), G)         # 各 t の直近40日の高値
        mx_after = np.maximum.accumulate(hw[:, ::-1], axis=1)[:, ::-1]   # j から t までの最高値
        mx_after = np.c_[mx_after[:, 1:], np.full(len(hw), -np.inf)]      # j の翌日から t まで
        topw, gw = _swv(top, G), _swv(isg, G)
        cl = cc[G - 1:, None]
        with np.errstate(invalid="ignore"):
            open_g = gw & (mx_after < topw) & (topw > cl)
            dist = np.where(open_g, topw / cl - 1, np.inf).min(1)
        _gf[_ix[G - 1:]] = np.where(np.isfinite(dist), dist, 9.9)
        _gc[_ix[G - 1:]] = open_g.sum(1)
        _has = np.isfinite(dist)
        _j = np.where(open_g, topw / cl - 1, np.inf).argmin(1)
        _rows = np.arange(len(_j))
        _gage[_ix[G - 1:]] = np.where(_has, G - 1 - _j, np.nan)
        _gsz[_ix[G - 1:]] = np.where(_has, topw[_rows, _j] / _swv(hh, G)[_rows, _j] - 1, np.nan)
        _gxs[_ix[G - 1:]] = np.where(_has, _swv(_gp_all[_ix], G)[_rows, _j] - _swv(_mg_all[_ix], G)[_rows, _j], np.nan)
    q["ovh10"], q["ovh_all"], q["gap_fill"] = _o10, _oa, _gf
    # 仮説(2026-11-22 担当1 31周目)：埋まっていない下窓の数（窓を開けて下げた回数）、市場全体で+10%以内に窓が残る銘柄の割合
    # （一斉に窓を開けて下げた相場か）、TOPIX ETF(1306)自身の窓埋め余地（指数の戻り目標）。t 終値で確定
    q["gap_cnt"] = _gc
    # 仮説(2026-11-22 担当1 32周目)：下値の支え（60日の売買代金のうち終値〜-5%で売買された割合＝今の水準で買った人の多さ）と、
    # 最も売買が多かった価格帯（60日の価格帯別売買代金の山・2%刻み）の終値からの距離（上に山があれば戻りの目標になる仮説）
    q["sup5"], q["poc_dist"] = _sp5, _poc
    # 仮説(2026-11-23 担当1 33周目)：最も近い埋まっていない下窓の性質。gap_age 窓を開けてからの営業日数、gap_sz 窓の大きさ
    # （前日安値/当日高値-1）、gap_xs その日の個別の窓(始値/前日終値-1)−全銘柄の窓の中央値（マイナス=その銘柄だけの悪材料の窓）
    q["gap_age"], q["gap_sz"], q["gap_xs"] = _gage, _gsz, _gxs
    # 仮説(2026-11-23 担当1 36周目)：同業種で+10%以内に埋まっていない下窓がある銘柄の割合（業種ごと窓を開けて下げたか）と、
    # その銘柄の窓までの距離−業種の中央値（業種の中で戻りの目標が近いか）。t 終値で確定
    if "sector" in q.columns:
        _sk = [q["date"], q["sector"]]
        q["sec_gap_frac"] = (q["gap_fill"] <= 0.10).astype(float).where(q["gap_fill"].notna()).groupby(_sk).transform("mean")
    else:
        q["sec_gap_frac"] = np.nan
    # 仮説(2026-11-23 担当1 34周目)：市場全体の下げが夜間（海外発）か日中（国内の売り）か。全銘柄の ovn20・intra20 の中央値と、
    # 直近20日で市場全体の窓（全銘柄の窓の中央値）が-1%以下だった日数（海外発のショックの回数）。t 終値で確定
    _gok2 = ~q["etf"] if "etf" in q.columns else pd.Series(True, index=q.index)
    if "ovn20" in q.columns and "intra20" in q.columns:
        q["mkt_ovn20"] = q["ovn20"].where(_gok2).groupby(q["date"]).transform("median")
        q["mkt_intra20"] = q["intra20"].where(_gok2).groupby(q["date"]).transform("median")
        # 仮説(2026-11-23 担当1 70周目)：夜間の下げのうち市場全体で説明できない分（個別のニュース）と、業種全体の夜間の下げ。t 終値で確定
        q["ovn_xs20"] = q["ovn20"] - q["mkt_ovn20"]
        q["sec_ovn20"] = q["ovn20"].where(_gok2).groupby([q["date"], q["sector"]]).transform("median") if "sector" in q.columns else np.nan
    else:
        q["mkt_ovn20"] = q["mkt_intra20"] = np.nan
        q["ovn_xs20"] = q["sec_ovn20"] = np.nan
    _mgd = (q.groupby("date")["mkt_gap"].first().sort_index() <= -0.01).astype(float)
    q["mkt_gapdn20"] = q["date"].map(_mgd.rolling(20, min_periods=15).sum())
    _gok = ~q["etf"] if "etf" in q.columns else pd.Series(True, index=q.index)
    q["mkt_gap_frac"] = (q["gap_fill"] <= 0.10).astype(float).where(q["gap_fill"].notna() & _gok).groupby(q["date"]).transform("mean")
    _ig = q.loc[q["code"].isin(["1306", "13060"]), ["date", "gap_fill"]].drop_duplicates("date").set_index("date")["gap_fill"]
    q["idx_gap_fill"] = q["date"].map(_ig) if len(_ig) else np.nan
    # 仮説(2026-11-23 担当1 39周目)：利益利回り(予想営業利益/時価総額)の自社の過去120日の中央値に対する上昇率
    # （急落で自社の普段より割安になった度合い。予想の下方修正で下げた分は上がらない）と、出来高を伴った陽線
    # （直近5日で 終値>始値 かつ 前日比プラス の日の出来高/20日平均 の最大。反転の買いが入ったか）。t 終値で確定
    if "op_yield" in q.columns:
        _oy = q["op_yield"].where(q["op_yield"] > 0)
        _om = _oy.groupby(q["code"], sort=False).transform(lambda s: s.shift(1).rolling(120, min_periods=60).median())
        q["op_yld_rel"] = _oy / _om - 1
    else:
        q["op_yld_rel"] = np.nan
    _pc = q.groupby("code", sort=False)["close"].shift(1)
    _uv = q["vratio"].where((q["close"] > q["open"]) & (q["close"] > _pc), 0.0)
    q["up_vol5"] = _uv.groupby(q["code"], sort=False).transform(lambda s: s.rolling(5, min_periods=5).max())
    # 仮説(2026-11-23 担当1 45周目)：その銘柄自身の直近5日の最も大きい前日比の下げ（業種の投げ売りに自分も巻き込まれたか）
    q["min1_5"] = q.groupby("code", sort=False)["ret1"].transform(lambda s: s.rolling(5, min_periods=5).min())
    # 仮説(2026-11-23 担当1 40周目)：投げ売りの日。前日比-5%以下で引けた銘柄の割合（市場全体・同業種）の直近5日の最大と、
    # 今日の割合−その最大（マイナス＝投げ売りの峠を越えた）。t 終値で確定
    _ng = ~q["etf"] if "etf" in q.columns else pd.Series(True, index=q.index)
    _cp = (q["ret1"] <= -0.05).astype(float).where(q["ret1"].notna() & _ng)
    _md = _cp.groupby(q["date"]).mean().sort_index()
    q["mkt_cap_pk5"] = q["date"].map(_md.rolling(5, min_periods=3).max())
    q["mkt_cap_off"] = q["date"].map(_md - _md.rolling(5, min_periods=3).max())
    if "sector" in q.columns:
        _sdd = _cp.groupby([q["date"], q["sector"]]).mean().unstack().sort_index()
        # 仮説(2026-11-23 担当1 42周目)：業種の投げ売りのタイミング。直近10日で同業種の前日比-5%以下の割合が最大だった日から
        # 今日までの日数（最大が10%未満なら欠損）と、直近10日でその割合が10%以上だった日数（投げ売りが何日続いたか）
        _v = _sdd.values
        _age = np.full(_v.shape, np.nan)
        for _i in range(9, len(_v)):
            _w = _v[_i - 9:_i + 1]
            _ok2 = np.isfinite(_w).sum(0) >= 7
            _mx = np.nanmax(np.where(np.isfinite(_w), _w, -1), 0)
            _am = np.nanargmax(np.where(np.isfinite(_w), _w, -1), 0)
            _age[_i] = np.where(_ok2 & (_mx >= 0.10), 9 - _am, np.nan)
        _sa = pd.DataFrame(_age, index=_sdd.index, columns=_sdd.columns).stack()
        _sa.name = "sec_cap_age"
        _sc = (_sdd >= 0.10).astype(float).where(_sdd.notna()).rolling(10, min_periods=7).sum().stack()
        _sc.name = "sec_cap_days10"
        # 仮説(2026-11-23 担当1 48周目)：同業種の20〜60日前の投げ売り（-5%以下の割合の最大）。2回目の投げ売りか（繰り返すショック）
        _sr = _sdd.shift(20).rolling(40, min_periods=30).max().stack()
        _sr.name = "sec_cap_prev"
        for _x in (_sa, _sc, _sr):
            q[_x.name] = _map_ds(q, _x)
        _sd = _cp.groupby([q["date"], q["sector"]]).mean().unstack().sort_index().rolling(5, min_periods=3).max().stack()
        _sd.name = "sec_cap_pk5"
        q["sec_cap_pk5"] = _map_ds(q, _sd)
    else:
        q["sec_cap_pk5"] = q["sec_cap_age"] = q["sec_cap_days10"] = q["sec_cap_prev"] = np.nan
    # 仮説(2026-11-23 担当1 43周目)：業種の投げ売りの定義の感度（前日比-3%以下・-8%以下の割合の直近5日の最大）と、
    # 業種の投げ売り−市場全体の投げ売り（5日最大どうしの差。プラス＝その業種に固有の投げ売り）。t 終値で確定
    if "sector" in q.columns:
        for _th, _nm in ((-0.03, "sec_cap3_pk5"), (-0.08, "sec_cap8_pk5")):
            _c2 = (q["ret1"] <= _th).astype(float).where(q["ret1"].notna() & _ng)
            _x = _c2.groupby([q["date"], q["sector"]]).mean().unstack().sort_index().rolling(5, min_periods=3).max().stack()
            _x.name = _nm
            q[_nm] = _map_ds(q, _x)
        q["sec_cap_xs"] = q["sec_cap_pk5"] - q["mkt_cap_pk5"]
    else:
        q["sec_cap3_pk5"] = q["sec_cap8_pk5"] = q["sec_cap_xs"] = np.nan
    q = _shrink(q)   # 2026-12-05 担当3：後半の要因（float64）が増えたため途中でも縮める（Actions の 16GB 対策。最後の _shrink と同じ処理）
    # 仮説(2026-12-19 担当1 8周目)：信用買い残・売り残の重さ＝残高/発行済株式数（≒回転日数×回転率。時価総額に対する信用の買い・売りの割合）。
    # 出来高で割る mg_long_d は商いが膨らむと小さく見えるため、株数に対する割合で「戻り売りの重し」「買い戻しの燃料」を測る
    if {"mg_long_d", "mg_short_d", "turn20"} <= set(q.columns):
        q["mg_long_sh"] = q["mg_long_d"] * q["turn20"]
        q["mg_short_sh"] = q["mg_short_d"] * q["turn20"]
        _ls = q["mg_long_sh"].where(~q["etf"] & q["mg_long_sh"].notna() & (q["tv20"] >= 5e8))
        q["mg_long_sh_rel"] = q["mg_long_sh"] / _ls.groupby([q["date"], q["sector"]]).transform("median").replace(0, np.nan)
    else:
        q["mg_long_sh"] = q["mg_short_sh"] = q["mg_long_sh_rel"] = np.nan
    # 仮説(2026-12-19 担当1 5周目)：市場全体・業種全体の信用買い方の推定含み損率（中央値）と、その銘柄の業種に対する差。
    # 3周目の mg_cost_gap の効きの多くが「日を選ぶ」効果だったため、局面の変数（信用の投げの進み具合）と銘柄の相対を分けて測る
    if "mg_cost_gap" in q.columns:
        _cg = q["mg_cost_gap"].where(~q["etf"] & q["mg_cost_gap"].notna() & (q["tv20"] >= 5e8))
        q["mkt_mg_gap"] = q["date"].map(_cg.groupby(q["date"]).median())
        q["sec_mg_gap"] = _cg.groupby([q["date"], q["sector"]]).transform("median")
        q["mg_gap_rel"] = q["mg_cost_gap"] - q["sec_mg_gap"]
    else:
        q["mkt_mg_gap"] = q["sec_mg_gap"] = q["mg_gap_rel"] = np.nan
    # 仮説(担当2 55周目)：市場全体の信用買い残の4週変化（銘柄の中央値）。個人が買い増している局面の急落は戻りにくいか（局面の変数）
    if "mg_long_chg4" in q.columns:
        _mg = q["mg_long_chg4"].where(~q["etf"] & q["mg_long_chg4"].notna() & (q["tv20"] >= 5e8))
        q["mkt_mg_chg4"] = q["date"].map(_mg.groupby(q["date"]).median())
        q["sec_mg_chg4"] = _mg.groupby([q["date"], q["sector"]]).transform("median")   # 2026-12-03 担当1 160周目：業種ぐるみの買い残の4週変化
        q["mg_rel_sec"] = q["mg_long_chg4"] - q["sec_mg_chg4"]                         # 業種に対する買い残の増え方
    else:
        q["mkt_mg_chg4"] = q["sec_mg_chg4"] = q["mg_rel_sec"] = np.nan
    # 2026-12-15 戦略レビュー（利用者「投資家の流れ・資金の動きも見て」）：投資部門別売買状況（JPX 週次）。
    # プライム（2022/4より前は東証1部）の各部門の差し引き買い越し額 ÷ 売買代金合計。公表日の翌日から使う（先読みしない）
    for _c, _v in investor_features(q["date"]).items():
        q[_c] = _v
    # 仮説(2026-12-15 担当1)：投資家の向きの食い違い。個人が買い・海外が売り（flow_div4 大）は個人の逆張りが下支えしているだけで戻りにくいか。
    # 海外の売りの和らぎ（直近1週−4週の週平均。プラス＝売り越しが買い越しへ転じ始め）は押し目の底入れの合図か。どちらも公表日の翌日から（先読みなし）
    q["flow_div4"] = (q["ind_net4"] - q["frgn_net4"]).astype("float32")
    q["frgn_turn"] = (q["frgn_net1"] - q["frgn_net4"] / 4).astype("float32")
    # 仮説(2026-12-15 担当1 16周目)：押し目の古さ。20日騰落≤-15%の状態が何営業日続いているか（0=押し目でない、1=今日はじめて）。
    # 出始めの押し目と、長引いて戻らない押し目（下げ相場入り）を分ける。t 終値で確定（先読みなし）
    _dm = (q["ret20"] <= -0.15).fillna(False)
    _gid = (~_dm).astype(int).groupby(q["code"], sort=False).cumsum()
    q["dip_age"] = _dm.astype(int).groupby([q["code"], _gid], sort=False).cumsum().astype("float32")
    # 仮説(2026-12-03 担当1 161周目)：回転率の効き（5年分で +4〜5pt）が業種の性質か銘柄の性質かを分ける。
    # 業種の回転率の中央値・業種に対する倍率、急落前(t-80〜t-21)からの回転率の膨らみ。t 終値で確定
    if "turn20" in q.columns and "sector" in q.columns:
        _tn = q["turn20"].where(~q["etf"]) if "etf" in q.columns else q["turn20"]
        q["sec_turn20"] = _tn.groupby([q["date"], q["sector"]]).transform("median")
        q["turn_rel_sec"] = q["turn20"] / q["sec_turn20"].where(q["sec_turn20"] > 0)
        q["turn_exp"] = (q["turn20"] / q["turn_pre"].where(q["turn_pre"] > 0)) if "turn_pre" in q.columns else np.nan
    else:
        q["sec_turn20"] = q["turn_rel_sec"] = q["turn_exp"] = np.nan
    # 仮説(担当1 77周目)：①市場全体の売買代金(ETF以外の合計)の5日平均/60日平均＝相場全体の商いの膨らみ（投げ売りの商いか薄商いの下げか）、
    # ②60日高値(終値)からの経過日数＝下げの古さ、③直近5日の下げた日の平均出来高/6〜20日前の下げた日の平均出来高＝売りの枯れ。t 終値で確定
    _tvd = (q["turnover_value"] if "turnover_value" in q.columns else q["close"] * q["volume"]).where(~q["etf"])
    _mt = _tvd.groupby(q["date"]).sum().sort_index()
    q["mkt_tv_rel"] = q["date"].map(_mt.rolling(5, min_periods=5).mean() / _mt.rolling(60, min_periods=40).mean())
    q["hi_age60"] = q.groupby("code", sort=False)["close"].transform(
        lambda s: s.rolling(60, min_periods=40).apply(lambda a: len(a) - 1 - np.argmax(a), raw=True))
    _dv = q["volume"].where(q["ret1"] < 0)
    _gd = _dv.groupby(q["code"], sort=False)
    _r5 = _gd.transform(lambda s: s.rolling(5, min_periods=1).mean())
    _r20 = _gd.transform(lambda s: s.shift(5).rolling(15, min_periods=3).mean())
    q["dn_vol_dry"] = _r5 / _r20.replace(0, np.nan)
    q = _shrink(q)   # 2026-12-05 担当3：後半の要因（float64）が増えたため途中でも縮める（Actions の 16GB 対策。最後の _shrink と同じ処理）
    # 仮説(2026-12-05 担当1 213周目・投資家心理)：価格と出来高の20日相関（日次騰落と log(出来高/20日平均出来高) の相関）。
    # マイナスが大きい＝下げた日ほど商いが膨らむ（狼狽売り・投げが続いている）、プラス＝上げた日に商い（買い集め）。
    # 業種の中央値と、それとの差も見る（業種ぐるみの投げか、その銘柄だけか）。t 終値で確定
    _gv = q.groupby("code", sort=False)
    _lvz = np.log(q["volume"].where(q["volume"] > 0) / _gv["volume"].transform(lambda s: s.rolling(20, min_periods=15).mean()).replace(0, np.nan))
    _rr = q["ret1"].where(_lvz.notna())
    _vv = _lvz.where(_rr.notna())
    _rm = lambda x: x.groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=15).mean())
    _mr, _mv = _rm(_rr), _rm(_vv)
    _cov = _rm(_rr * _vv) - _mr * _mv
    _den = np.sqrt((_rm(_rr * _rr) - _mr ** 2).clip(lower=0) * (_rm(_vv * _vv) - _mv ** 2).clip(lower=0))
    q["pv_corr20"] = (_cov / _den.replace(0, np.nan)).clip(-1, 1)
    # 仮説(2026-12-05 担当1 220周目)：チャイキン・マネーフロー20日（Σ 引け位置((C-L)-(H-C))/(H-L)×出来高 / Σ出来高）。
    # 商いの多い日に安値寄りで引けた＝売り抜け、高値寄り＝下げの中の買い集め（急落中の吸収）。業種の中央値との差も。t 終値で確定
    _hl = (q["high"] - q["low"]).replace(0, np.nan)
    _clv = (((q["close"] - q["low"]) - (q["high"] - q["close"])) / _hl).fillna(0.0)
    _vol0 = q["volume"].fillna(0.0)
    _s20 = lambda x: x.groupby(q["code"], sort=False).transform(lambda s: s.rolling(20, min_periods=15).sum())
    q["cmf20"] = _s20(_clv * _vol0) / _s20(_vol0).replace(0, np.nan)
    q["cmf_rel"] = q["cmf20"] - q.groupby(["date", "sector"])["cmf20"].transform("median") if "sector" in q.columns else np.nan
    # 担当1 215周目：同じ相関の60日版との差（投げの商いが最近になって始まったか）と、市場全体の中央値（相場全体の狼狽度）
    _rm6 = lambda x: x.groupby(q["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).mean())
    _mr6, _mv6 = _rm6(_rr), _rm6(_vv)
    _den6 = np.sqrt((_rm6(_rr * _rr) - _mr6 ** 2).clip(lower=0) * (_rm6(_vv * _vv) - _mv6 ** 2).clip(lower=0))
    q["pv_corr_chg"] = q["pv_corr20"] - ((_rm6(_rr * _vv) - _mr6 * _mv6) / _den6.replace(0, np.nan)).clip(-1, 1)
    # 担当1 221周目：40日版の業種の中央値との差（長く続く「下げた日ほど商いが膨らむ」投げの癖。10日版は効かず、20日→40日で強まった）
    _rm4 = lambda x: x.groupby(q["code"], sort=False).transform(lambda s: s.rolling(40, min_periods=30).mean())
    _mr4, _mv4 = _rm4(_rr), _rm4(_vv)
    _den4 = np.sqrt((_rm4(_rr * _rr) - _mr4 ** 2).clip(lower=0) * (_rm4(_vv * _vv) - _mv4 ** 2).clip(lower=0))
    _pv40 = ((_rm4(_rr * _vv) - _mr4 * _mv4) / _den4.replace(0, np.nan)).clip(-1, 1)
    q["pv40_rel"] = _pv40 - _pv40.groupby([q["date"], q["sector"]]).transform("median") if "sector" in q.columns else np.nan
    del _rm4, _mr4, _mv4, _den4, _pv40
    q["mkt_pv_corr20"] = q["date"].map(q.loc[~q["etf"], "pv_corr20"].groupby(q.loc[~q["etf"], "date"]).median()) if "etf" in q.columns else np.nan
    if "sector" in q.columns:
        q["sec_pv_corr20"] = q.groupby(["date", "sector"])["pv_corr20"].transform("median")
        q["pv_corr_rel"] = q["pv_corr20"] - q["sec_pv_corr20"]
    else:
        q["sec_pv_corr20"] = q["pv_corr_rel"] = np.nan
    # 仮説(2026-12-03 担当1 169周目)：市場の売買代金の上位集中度（その日の売買代金上位20銘柄の合計/全銘柄の合計、ETF除く）と20日変化。
    # 資金が一部の大型・人気株に集まっている（集中度が高い・上がっている）局面では、急落した中小型株に買いが戻りにくいか。t 終値で確定
    _tvc = _tvd.groupby(q["date"])
    _top = _tvc.transform(lambda s: s.nlargest(20).sum()) / _tvc.transform("sum").replace(0, np.nan)
    _cs = _top.groupby(q["date"]).first().sort_index()
    q["tv_conc"] = q["date"].map(_cs)
    q["tv_conc_chg20"] = q["date"].map(_cs - _cs.rolling(20, min_periods=15).mean())
    # 仮説(2026-12-03 担当1 167周目)：市場全体のストレスの同時発生数（0〜5）。5年分の要因別で強い相場全体の合図
    # （ディフェンシブ逃避 def_sp20≥+5%・市場の夜間20日累計≤-5%・製造業の不振 mfg_sp20≤-3%・市場の120日高値から≤-15%・
    # 日本10年金利が1年高値から≤-0.3pt）を数え、何個重なると反発が強いか、和らぎ始め（10日最大からの低下）がよいかを見る。
    # どれも t 終値（外部指標は前日）で確定。5つのうち3つ以上が計算できる日だけ値を持つ
    _sc = [("def_sp20", ">=", 0.05), ("mkt_ovn20", "<=", -0.05), ("mfg_sp20", "<=", -0.03), ("mkt_dd120", "<=", -0.15), ("jgb_hi250", "<=", -0.3)]
    _hit, _ok = 0.0, 0
    for _c, _o, _t in _sc:
        if _c in q.columns:
            _v = q[_c]
            _hit = _hit + ((_v >= _t) if _o == ">=" else (_v <= _t)).astype(float)
            _ok = _ok + _v.notna().astype(int)
    if isinstance(_ok, int):
        q["stress_n"] = q["stress_off"] = np.nan
    else:
        q["stress_n"] = pd.Series(_hit, index=q.index).where(_ok >= 3)
        _sd = q.groupby("date")["stress_n"].first().sort_index()
        q["stress_off"] = q["date"].map(_sd - _sd.rolling(10, min_periods=5).max())
    return _shrink(q)


# --------------------------------------------------------------------------
# ルール
# --------------------------------------------------------------------------
BASE = [["tv20", ">=", 5e8], ["close", ">=", 200]]   # 流動性（既存 config と同じ水準）
if PROFILE == "short":   # 研究②は最低限のリスク除外を必ず付ける（利用者指定 2026-12-03）
    BASE = BASE + [["safe2", ">=", 1]]
elif PROFILE == "momo":  # 研究③は上昇トレンド（20日で+5%以上・25日線の上）の銘柄だけ。リスク除外も付ける
    BASE = BASE + [["safe2", ">=", 1], ["ret20", ">=", 0.05], ["dev25", ">=", 0]]

GRID = {
    "ret1":      [(">=", 0.03), (">=", 0.05), (">=", 0.08), ("<=", -0.03), ("<=", -0.05)],
    "ret5":      [(">=", 0.05), (">=", 0.10), ("<=", -0.05), ("<=", -0.10)],
    "ret20":     [(">=", 0.10), (">=", 0.20), ("<=", -0.10), ("<=", -0.20)],
    "ret60":     [(">=", 0.20), (">=", 0.40), ("<=", -0.15)],
    "dev25":     [(">=", 0.05), (">=", 0.10), ("<=", -0.05), ("<=", -0.10)],
    "dev75":     [(">=", 0.10), ("<=", -0.10)],
    "dev200":    [("<=", -0.30), ("<=", -0.15), (">=", 0.0)],
    "mkt_dev200": [("<=", -0.05), ("<=", 0.0), (">=", 0.05)],
    "dev200_rel": [("<=", -0.2), (">=", 0.0)],
    "ma_up":     [(">=", 1)],
    "from_hi":   [(">=", -0.03), (">=", -0.10), ("<=", -0.30), ("<=", -0.50)],
    "from_lo60": [("<=", 0.05), (">=", 0.30)],
    "vol20":     [(">=", 0.03), (">=", 0.04), (">=", 0.05), ("<=", 0.02)],
    "tv20":      [(">=", 2e9), ("<=", 2e9)],
    "vratio":    [(">=", 2), (">=", 3), (">=", 5), ("<=", 0.7)],
    "rsi14":     [("<=", 30), ("<=", 40), (">=", 60), (">=", 70)],
    "clpos":     [(">=", 0.8), ("<=", 0.2)],
    "gap":       [(">=", 0.02), ("<=", -0.02)],
    "body":      [(">=", 0.03), ("<=", -0.03)],
    "mkt20":     [(">=", 0.0), ("<=", 0.0), (">=", 0.03)],
    "close":     [("<=", 1000), (">=", 3000)],
    # 相場全体・投資家心理
    "breadth":   [(">=", 0.6), ("<=", 0.3)],
    "adr25":     [(">=", 120), ("<=", 80), ("<=", 70)],
    "lev_z":     [(">=", 1), ("<=", -1)],
    "rel_sec20": [(">=", 0.05), (">=", 0.10), ("<=", -0.05)],
    # 他の資産（金・国債・REIT）
    "gold_ret20": [(">=", 0.03), ("<=", -0.03)],
    "bond_ret20": [(">=", 0.005), ("<=", -0.005)],
    "reit_ret20": [(">=", 0.03), ("<=", -0.03)],
    "nk_ret20":  [(">=", 0.05), ("<=", -0.05)],
    # 金利・為替・海外
    "vix":       [(">=", 25), ("<=", 15), (">=", 20)],
    "vix_chg5":  [(">=", 3), ("<=", -3)],
    "us10y_chg20": [(">=", 0.2), ("<=", -0.2)],
    "us10y_chg60": [(">=", 0.3), ("<=", 0.0), ("<=", -0.3)],
    "us10y_hi250": [(">=", -0.1), ("<=", -0.3), ("<=", -0.6)],
    "sp_dev200": [(">=", 0.0), (">=", 0.05), ("<=", 0.0), ("<=", -0.05)],
    "jgb10y_chg20": [(">=", 0.1), ("<=", -0.1), (">=", 0.0), (">=", -0.05)],   # 担当3 2026-12-16：金利が下がっていない局面（速報で押し目の損益を押し上げた）
    "jgb_slope": [(">=", 1.0), ("<=", 0.5)],
    "usdjpy_ret20": [(">=", 0.02), ("<=", -0.02)],
    "wti_ret20": [(">=", 0.08), ("<=", -0.08)],
    "sp500_ret1": [(">=", 0.01), ("<=", -0.01), ("<=", -0.02)],
    "sp500_ret20": [(">=", 0.03), ("<=", -0.03), ("<=", 0)],   # 2026-12-02 担当1 145周目：≤0（米国株も下げている時の業種急落）を追加
    "nasdaq_ret5": [(">=", 0.03), ("<=", -0.03)],
    # 季節性・決算タイミング
    "month":     [("==", m) for m in range(1, 13)],
    "dow":       [("==", d) for d in range(5)],
    "since_disc": [("<=", 3), ("<=", 10), (">=", 60)],
    # 仮説(2026-11-21)
    "up_streak": [(">=", 3), (">=", 5)],
    "vdry":      [("<=", 0.5), ("<=", 0.7), (">=", 1.5)],
    "new_hi":    [(">=", 1)],
    # 仮説(2026-11-21 2回目)
    "rng20":     [("<=", 0.08), ("<=", 0.12), (">=", 0.40)],
    "ma75_slope": [(">=", 0.03), (">=", 0.08), ("<=", -0.03)],
    "dom":       [("<=", 5), (">=", 25)],
    # 仮説(2026-11-21 3回目)
    "shadow_lo": [(">=", 0.02), (">=", 0.04)],
    "max1_20":   [(">=", 0.08), (">=", 0.15), ("<=", 0.02)],
    "gc5":       [(">=", 1)],
    # 仮説(2026-11-21 7回目)
    "pbr":       [("<=", 0.7), ("<=", 1.0), (">=", 3.0)],
    "fc_rev":    [(">=", 0.05), (">=", 0.15), ("<=", -0.05)],
    "sec20":     [(">=", 0.05), ("<=", -0.05), ("<=", -0.10)],
    # 仮説(2026-11-21 8回目)
    "prog_ex":   [(">=", 0.10), (">=", 0.20), ("<=", -0.10)],
    "mcap":      [("<=", 3e10), ("<=", 1e11), (">=", 5e11)],
    "sec5":      [(">=", 0.03), ("<=", -0.03)],
    # 仮説(2026-11-21 9回目)
    "hol_next":  [(">=", 1)],
    "beta60":    [(">=", 1.5), ("<=", 0.5)],
    "fx_corr60": [(">=", 0.3), ("<=", -0.1)],
    # 仮説(2026-11-21 10回目)
    "down_frac20": [(">=", 0.65), ("<=", 0.35)],
    "sec_disp20": [(">=", 0.15), ("<=", 0.05)],
    "sec_turn":  [(">=", 0.08), ("<=", -0.08)],
    # 仮説(2026-11-21 12回目)
    "op_yield":  [(">=", 0.10), (">=", 0.15), ("<=", 0.03)],
    "fc_margin": [(">=", 0.10), (">=", 0.15), ("<=", 0.03)],
    "dn_streak": [(">=", 4), (">=", 6)],
    "sales_prog": [(">=", 0.05), (">=", -0.02), ("<=", -0.05)],
    "vol_exp":   [(">=", 2.0), ("<=", 0.6)],
    "mkt5":      [("<=", -0.02), (">=", 0.02)],
    "disc_ret":  [("<=", -0.10), ("<=", -0.05), (">=", 0.05)],
    "us_dd60":   [("<=", -0.03), ("<=", -0.06)],
    "turn20":    [(">=", 0.01), (">=", 0.02), ("<=", 0.002)],
    # 仮説(2026-11-21 15回目)：夜間・日中の騰落の分解、市場全体の荒れ具合、来期見通しの伸び
    "ovn20":     [("<=", -0.10), ("<=", -0.08), ("<=", -0.04), (">=", 0.05)],
    "intra20":   [("<=", -0.15), ("<=", -0.08), (">=", 0.10)],
    "ovn5":      [("<=", -0.06), ("<=", -0.04), ("<=", -0.025)],
    "is_elec": [(">=", 1), ("<=", 0)],
    "absorb20":  [(">=", 6), (">=", 4), (">=", 2), ("<=", 0)],
    "ovn_dn_frac20": [(">=", 0.75), (">=", 0.65), ("<=", 0.4)],
    "from_lo250": [("<=", 0.03), ("<=", 0.08), (">=", 0.3)],
    "ipo_age": [("<=", 120), ("<=", 250), ("<=", 500), (">=", 9000)],
    "ovn_share20": [(">=", 1.5), (">=", 1.0), (">=", 0.7), ("<=", 0.3), ("<=", 0.0)],
    "xs_disp5":  [(">=", 0.03), ("<=", 0.018)],
    "fc_growth": [(">=", 0.20), (">=", 0.10), ("<=", -0.10)],
    # 仮説(2026-11-21 17回目)
    "usdjpy_ret5": [(">=", 0.015), ("<=", -0.015), ("<=", -0.01), ("<=", 0.0)],
    "rev_up":    [(">=", 1)],
    "hit_hist":  [(">=", 0.5), (">=", 0.3), ("<=", 0.05)],
    # 仮説(2026-11-21 18回目)：個別の窓・VIXの相対水準・市場区分
    "xs_gap":    [("<=", -0.05), ("<=", -0.03), (">=", 0.03)],
    "vix_rel60": [(">=", 1.3), (">=", 1.15), ("<=", 0.85)],
    "mkt_seg":   [("==", 1), ("==", 2), ("==", 3), ("<=", 2)],
    # 仮説(2026-11-21 19回目)：市場要因を除いた下げ・市場全体の投げ売り度・日米金利差
    "idio20":    [("<=", -0.25), ("<=", -0.15), (">=", 0.15)],
    "frac_crash": [(">=", 0.10), (">=", 0.05), ("<=", 0.01)],
    "spread_chg20": [(">=", 0.2), ("<=", -0.2)],
    "spread_chg5": [(">=", 0.05), ("<=", -0.05)],
    "rate_tail5": [(">=", 0.005), ("<=", -0.005)],
    "mkt_gap":   [("<=", -0.015), ("<=", -0.008), (">=", 0.01)],
    "new_lo":    [(">=", 1)],
    "op_yoy":    [(">=", 0.30), (">=", 0.10), ("<=", -0.20)],
    "mfg":       [(">=", 1), ("<=", 0)],
    # 仮説(2026-11-21 20回目)：VIXのピークアウト・業種ぐるみの急落・下げの速さ
    "vix_chg1":  [("<=", -1), ("<=", -2), (">=", 2)],
    "sec_crash": [(">=", 0.30), (">=", 0.15), ("<=", 0.02)],
    "days_hi20": [("<=", 5), ("<=", 10), (">=", 15)],
    "sec_ret1":  [(">=", 0.02), (">=", 0.01), ("<=", -0.02)],
    "wti_ret5":  [(">=", 0.05), ("<=", -0.05)],
    "sec_vratio": [(">=", 1.5), (">=", 1.2), ("<=", 0.8)],
    "mkt_vratio": [(">=", 1.3), (">=", 1.1), ("<=", 0.8)],
    "jp_rel5":   [("<=", -0.03), ("<=", -0.015), (">=", 0.02)],
    # 仮説(2026-11-21 21回目)：長期の勢い・最大の日次下落・上昇日/下落日の出来高比
    "ret250":    [(">=", 0.30), (">=", 0.0), ("<=", -0.20)],
    "min1_20":   [("<=", -0.10), ("<=", -0.06), (">=", -0.025)],
    "ud_vol20":  [(">=", 1.5), ("<=", 0.6), ("<=", 0.4)],
    # 仮説(2026-11-21 22回目)：業種ぐるみの急落の進み方・業種の大型株の戻り
    "sec_crash_chg5": [(">=", 0.10), (">=", 0.05), ("<=", -0.05)],
    "sec_crash_pk":   [("<=", 0.5), ("<=", 0.8), (">=", 1)],
    "sec_big5":  [(">=", 0.03), ("<=", -0.03), ("<=", -0.06)],
    "big_gap5":  [(">=", 0.08), (">=", 0.04), ("<=", -0.03)],
    # 仮説(2026-11-21 22回目2周目)：米金利の短期の急変・VIXのピークアウト・前日の為替の急変
    "us10y_chg5": [(">=", 0.15), ("<=", -0.15)],
    "baa_lv": [(">=", 2.2), ("<=", 1.6)], "baa_chg20": [(">=", 0.15), ("<=", -0.12)],
    "baa_pk60": [(">=", -0.03), ("<=", -0.3)], "t10y2y": [("<=", 0.0), (">=", 0.6)],
    "t10y2y_chg60": [(">=", 0.3), ("<=", -0.3)],
    "vix_ts": [(">=", 1.0), (">=", 0.95), ("<=", 0.85)], "vix_ts_pk10": [("<=", -0.1), ("<=", -0.15), (">=", -0.01)],
    "ovx_rel60": [(">=", 1.3), ("<=", 0.8)], "btc_ret20": [("<=", -0.2), ("<=", -0.1), (">=", 0.15)], "btc_dd60": [("<=", -0.3), ("<=", -0.2), (">=", -0.03)], "gvz_rel60": [(">=", 1.25), ("<=", 0.85)],
    "vix_pk20":  [(">=", 0.95), ("<=", 0.8), ("<=", 0.65)],
    "usdjpy_ret1": [(">=", 0.007), ("<=", -0.007)],
    # 仮説(2026-11-21 22回目3周目)：売上高の前年同期比
    "sales_yoy": [(">=", 0.15), (">=", 0.05), ("<=", -0.05)],
    "sec_wide":  [(">=", 0.5), (">=", 0.25), ("<=", 0.1)],
    # 仮説(2026-11-22 24回目)：安値からの戻り始め・下げの集中度・出来高のクライマックス
    "bounce5":   [(">=", 0.05), (">=", 0.02), ("<=", 0.005)],
    "sec_bounce5": [(">=", 0.08), (">=", 0.05), (">=", 0.03), ("<=", 0.01)],
    "bounce_sec_rel": [(">=", 0.05), (">=", 0.02), ("<=", -0.02), ("<=", -0.05)],
    "mkt_bounce5": [(">=", 0.05), (">=", 0.03), ("<=", 0.01)],
    "sec_tv_shr": [(">=", 1.5), (">=", 1.2), ("<=", 0.8), ("<=", 0.6)],
    "tv_shr_sec": [(">=", 2.0), (">=", 1.3), ("<=", 0.8)],
    "sec_tv_shr_pk10": [(">=", 1.5), (">=", 1.3), ("<=", 1.0)],
    "reb_cnt20": [("<=", 0), (">=", 2), (">=", 5)],
    "inside1": [(">=", 1), ("<=", 0)],
    "nr4": [(">=", 1), ("<=", 0)],
    "reb_fail": [("<=", -0.15), ("<=", -0.08), (">=", -0.03)],
    "spring5": [(">=", 1), (">=", 2), ("<=", 0)],
    "td_m": [("<=", 3), ("<=", 8), (">=", 15)],
    "is_hd": [(">=", 1), ("<=", 0)],
    "hol_prev": [(">=", 4), ("<=", 3)],
    "hol_in5": [(">=", 1), ("<=", 0)],
    "brk_cl5": [(">=", 1), (">=", 3), ("<=", 0)],
    "sec_fc_rev": [(">=", 0.05), (">=", 0.0), ("<=", -0.05), ("<=", -0.15)],
    "mkt_fc_up": [(">=", 0.6), (">=", 0.5), ("<=", 0.4), ("<=", 0.3)],
    "crash_speed3": [(">=", 0.5), (">=", 0.3), ("<=", 0.1)],
    "crash_speed10": [(">=", 0.8), (">=", 0.6), ("<=", 0.4)],
    "crash_speed": [(">=", 0.7), (">=", 0.5), (">=", 0.4), ("<=", 0.3), ("<=", 0.0)],   # 担当1 2026-12-16：推奨の軸で ≥0.4・≥0.5 が効いた（速報）
    "vol_climax": [(">=", 1.0), (">=", 0.7), ("<=", 0.2)],
    # 仮説(2026-11-22 25回目)：歪度・非流動性・市場全体の騰落の歪み
    "skew60":    [(">=", 1.0), (">=", 0.3), ("<=", -0.5)],
    "illiq20":   [(">=", 0.005), (">=", 0.002), ("<=", 0.0005)],
    "xs_skew5":  [(">=", 1.0), ("<=", -1.0), ("<=", 0.0)],
    # 仮説(2026-11-24 担当1 87周目)：流動性の急変（Amihud 5日/60日）・下げ日の売買代金の割合（20日）
    "illiq_chg": [(">=", 2.5), (">=", 1.5), ("<=", 0.8)],
    "dn_tv_share20": [(">=", 0.75), (">=", 0.6), ("<=", 0.4)],
    "mkt_illiq_chg": [(">=", 1.1), (">=", 1.0), ("<=", 0.9)],
    "illiq_chg_rel": [(">=", 2.0), (">=", 1.3), ("<=", 0.8)],
    "illiq1_chg": [(">=", 3.0), (">=", 1.5), ("<=", 0.7)],
    "illiq10_chg": [(">=", 2.0), (">=", 1.2), ("<=", 0.8)],
    "illiq_asym20": [(">=", 2.0), (">=", 1.3), ("<=", 0.8)],
    "hit10_rate": [(">=", 0.5), (">=", 0.35), ("<=", 0.15)],
    "sec_illiq_chg": [(">=", 1.3), (">=", 1.1), ("<=", 0.9)],
    # 仮説(2026-11-25 担当1 100周目)：恐怖への感応度・恐怖の向かい風・決算期末までの月数
    "vix_corr60": [("<=", -0.3), ("<=", -0.15), (">=", 0.0)],
    "vix_tail5": [("<=", -1.0), ("<=", -0.3), (">=", 0.3)],
    "fye_months": [("<=", 1), ("<=", 3), (">=", 9)],
    # 仮説(2026-11-22 26回目)：ボラで割った下げの深さ・窓を開けて下げた日の日中の戻り・60日安値からの経過日数
    "z_drop20":  [("<=", -2.5), ("<=", -1.5), (">=", 0.0)],
    "gap_rec":   [(">=", 1.0), (">=", 0.5), ("<=", 0.0)],
    "lo_days60": [("<=", 0), ("<=", 3), (">=", 20)],
    # 仮説(2026-11-22 26回目2周目)：市場全体の連続下落日数・60日安値をつけた銘柄の割合・業種の市場に対する5日騰落の差
    "mkt_dn_streak": [(">=", 4), (">=", 2), ("<=", 0)],
    "mkt_lo60_frac": [(">=", 0.2), (">=", 0.1), ("<=", 0.03)],
    "sec_rel5":  [("<=", -0.05), ("<=", -0.02), (">=", 0.03)],
    # 仮説(2026-11-22 27回目)：日本の市場全体の60日高値からの下落・業種内の20日騰落の順位・直近5日の下ヒゲの日数
    "mkt_dd60":  [("<=", -0.10), ("<=", -0.05), (">=", -0.01)],
    "mkt_hi_days": [("<=", 10), ("<=", 30), (">=", 60)],
    "mkt_dd120": [("<=", -0.15), ("<=", -0.10), (">=", -0.03)],
    "sec_rank20": [("<=", 0.1), ("<=", 0.25), (">=", 0.75)],
    "mkt_eyg": [(">=", 0.08), (">=", 0.06), ("<=", 0.04)],                 # 担当1 2026-12-18：株式の益回り−国債金利
    "mkt_eyg_chg20": [(">=", 0.01), (">=", 0.005), ("<=", 0.0)],
    "fx_eq_gap20": [(">=", 0.1), (">=", 0.05), ("<=", -0.05)],          # 円安なのに株安
    "sec_bot_days20": [(">=", 6), (">=", 4), ("<=", 1)],
    "sec_bot5_days20": [(">=", 4), (">=", 2), ("<=", 0)],
    "sec_bot_days10": [(">=", 4), (">=", 2), ("<=", 0)],
    "sec_z20": [("<=", -2.5), ("<=", -1.5), (">=", 0.0)],
    "wk_dn_streak": [(">=", 4), (">=", 3), ("<=", 0)],
    "sec_sudden": [(">=", 0.3), (">=", 0.1), ("<=", 0.0)],          # 担当1 2026-12-18 4周目：業種ごと突然崩れた
    "mkt_wk_dn": [(">=", 3), (">=", 2), ("<=", 1)],
    "hammer5":   [(">=", 3), (">=", 2), ("<=", 0)],
    # 仮説(2026-11-22 28回目)：日次リターンの自己相関・株価の水準・直近5日の引け位置の平均
    "ac20":      [("<=", -0.3), ("<=", -0.15), (">=", 0.15)],
    "px_lvl":    [("<=", 300), ("<=", 1000), (">=", 5000)],
    "clpos5":    [(">=", 0.65), ("<=", 0.35), ("<=", 0.25)],
    "mkt_clpos": [("<=", 0.25), ("<=", 0.4), (">=", 0.6)],
    "sec_clpos": [("<=", 0.25), ("<=", 0.4), (">=", 0.6)],
    # 仮説(2026-11-22 29回目)：営業利益率の前年同期比の変化・ドル円の20日ボラ・日本2年金利の20日変化
    "opm_chg":   [(">=", 0.03), (">=", 0.01), ("<=", -0.02)],
    "fx_vol20":  [(">=", 0.008), (">=", 0.006), ("<=", 0.004)],
    "wti_vol20": [(">=", 0.035), (">=", 0.025), ("<=", 0.015)],
    "rate_vol20": [(">=", 0.08), (">=", 0.06), ("<=", 0.04)],
    "jgb2y_chg20": [(">=", 0.1), (">=", 0.05), ("<=", 0.0)],
    # 仮説(2026-11-22 30回目)：急落前の地合い（個別・業種）・業種との60日相関
    "pre_trend": [(">=", 0.15), (">=", 0.05), ("<=", -0.10)],
    "sec_pre":   [(">=", 0.10), (">=", 0.03), ("<=", 0.10), ("<=", -0.05)],   # 担当1 2026-12-15：<=0.10＝業種ごと人気化した後の崩れを除く
    "sec_corr60": [(">=", 0.6), (">=", 0.4), ("<=", 0.2)],
    # 仮説(2026-11-22 31回目)：業種内の戻りの先行度・業種内の売買代金の順位・当日に上げた業種内の割合
    "bounce_rel": [(">=", 0.03), (">=", 0.0), ("<=", -0.03)],
    "sec_tv_rank": [(">=", 0.8), (">=", 0.5), ("<=", 0.3)],
    "sec_up_frac": [(">=", 0.7), (">=", 0.5), ("<=", 0.3)],
    "min1_days": [("<=", 2), ("<=", 5), (">=", 12)],
    "tv5_60":    [(">=", 2.0), (">=", 1.5), ("<=", 0.8)],
    "rng5_20":   [("<=", 0.3), ("<=", 0.45), (">=", 0.8)],
    "dev5":      [(">=", 0.03), (">=", 0.0), ("<=", -0.03)],
    # 仮説(2026-11-22 33回目)：米国株との60日相関・業種内/市場全体で25日線より上の割合
    "us_corr60": [(">=", 0.3), (">=", 0.15), ("<=", 0.0)], "us_corr_chg": [(">=", 0.2), ("<=", -0.2)], "sec_us_corr": [("<=", 0.15), (">=", 0.3)], "us_corr_rel": [("<=", -0.1), (">=", 0.1)],
    "sec_above25": [("<=", 0.1), ("<=", 0.25), (">=", 0.6)],
    "mkt_above25": [("<=", 0.2), ("<=", 0.35), (">=", 0.6)],
    # 仮説(2026-11-22 34回目)：当日の騰落の業種差・60日安値の更新回数・業種内の時価総額の順位
    "rel_sec1":  [("<=", -0.03), ("<=", -0.015), (">=", 0.02)],
    "lo_cnt20":  [(">=", 8), (">=", 4), ("<=", 1)],
    "sec_mcap_rank": [(">=", 0.8), (">=", 0.5), ("<=", 0.3)],
    # 仮説(2026-11-22 35回目)：発行済株式数の変化・業種内でのボラの相対・業種の60日騰落の業種間順位
    "sh_chg":    [("<=", -0.01), (">=", 0.005), (">=", 0.02)],
    "vol_rel_sec": [(">=", 1.5), (">=", 1.2), ("<=", 0.8)],
    "sec60_rank": [("<=", 0.15), ("<=", 0.3), ("<=", 0.8), (">=", 0.85)],   # 担当1 2026-12-15：<=0.8＝人気業種の崩れを除く
    # 仮説(2026-11-22 37回目)：業種内のPBRの順位・市場全体の25日線より上の割合の5日変化・窓を開けて下げた日数
    "sec_pbr_rank": [("<=", 0.2), ("<=", 0.4), (">=", 0.8)],
    "mkt_ab25_chg5": [(">=", 0.15), (">=", 0.05), ("<=", -0.15)],
    "gap_dn_cnt20": [(">=", 4), (">=", 2), ("<=", 0)],
    "oil_corr60": [(">=", 0.15), (">=", 0.05), ("<=", -0.1)],
    "cu_corr60": [(">=", 0.35), (">=", 0.25), ("<=", 0.1)], "cn_corr60": [(">=", 0.3), ("<=", 0.1)], "sec_cn_corr": [(">=", 0.25), ("<=", 0.1)],
    "sec_ab25_chg5": [(">=", 0.2), (">=", 0.05), ("<=", -0.2)],
    "jp_us_dd": [("<=", -0.08), ("<=", -0.04), (">=", 0.02)],
    "vmax_ret": [("<=", -0.05), ("<=", -0.02), (">=", 0.02)],
    "vmax_days": [("<=", 2), ("<=", 6), (">=", 12)],
    "ret10": [("<=", -0.15), ("<=", -0.08), (">=", 0.05)],
    "size_sp5": [("<=", -0.02), ("<=", -0.01), (">=", 0.01)],
    "val_sp20": [("<=", -0.03), ("<=", -0.02), (">=", -0.02), (">=", 0.02), (">=", 0.04)],   # ≤/≥-2% は担当1 92周目（グロース主導の局面の除外）
    "ret20_xr": [("<=", 0.02), ("<=", 0.05), (">=", 0.95)],
    "sq_days": [("<=", 4), ("<=", 10), (">=", 20)],
    "div_days": [("<=", 10), ("<=", 30), (">=", 90)],
    "div_after": [("<=", 7), ("<=", 14), (">=", 30)],
    "sec_from_hi": [("<=", -0.30), ("<=", -0.20), (">=", -0.08)],
    "from_hi_rel": [("<=", -0.20), ("<=", -0.10), (">=", 0.0)],
    "rsi2": [("<=", 5), ("<=", 15), (">=", 90)],
    "rsi_div": [(">=", 10), (">=", 5), ("<=", 1)],
    "mkt_ret1": [("<=", -0.02), ("<=", -0.01), (">=", 0.01)],
    "mkt_corr20": [(">=", 0.7), (">=", 0.5), ("<=", 0.2)],
    "mkt_corr_chg": [(">=", 0.2), (">=", 0.1), ("<=", -0.1)],
    "mkt_corr_avg": [(">=", 0.45), (">=", 0.4), ("<=", 0.3)],
    "ndx_spx5": [("<=", -0.015), ("<=", -0.005), (">=", 0.01)],
    "usdjpy_dev60": [("<=", -0.03), ("<=", -0.01), (">=", 0.02)],
    "sec_rsi2": [("<=", 10), ("<=", 25), (">=", 75)],
    "sec_dn_streak": [(">=", 4), (">=", 2), ("<=", 0)],
    "ret1_z": [("<=", -2), ("<=", -1), (">=", 1)],
    "sec_lo60_frac": [(">=", 0.3), (">=", 0.15), ("<=", 0.03)],
    "rate_sp": [(">=", 2.6), (">=", 2.3), ("<=", 2.0)],
    "sec_crash_days": [("<=", 3), ("<=", 8), (">=", 15)],
    "sec_rank5": [("<=", 0.1), ("<=", 0.25), (">=", 0.75)],
    "bps_chg": [(">=", 0.03), (">=", 0.01), ("<=", -0.01)],
    "mkt_lo60_chg5": [("<=", -0.1), ("<=", -0.03), (">=", 0.05)],
    "sec_op_yoy": [(">=", 0.15), (">=", 0.0), ("<=", -0.15)],
    "sec5_rank": [("<=", 0.1), ("<=", 0.25), (">=", 0.8)],
    "dd20": [("<=", -0.20), ("<=", -0.12), (">=", -0.03)],
    "mfg_sp20": [("<=", -0.03), ("<=", -0.01), (">=", 0.02)],
    "mom_sp5": [("<=", -0.03), ("<=", -0.015), (">=", 0.0)],
    "xsec_disp20": [(">=", 0.06), (">=", 0.04), ("<=", 0.025)],
    "mkt_us_corr20": [(">=", 0.5), (">=", 0.3), ("<=", 0.1)],
    "mkt_us_corr_chg": [(">=", 0.2), ("<=", -0.2)],
    "disc_share": [(">=", 0.5), (">=", 0.2), ("<=", 0.0)],
    "stop_lo5": [(">=", 1), (">=", 2)],
    "stop_hi20": [(">=", 1), (">=", 2)],
    "mkt_stop_lo": [(">=", 0.001), (">=", 0.002)],
    "xsec_disp_chg5": [(">=", 0.01), (">=", 0.005), ("<=", -0.005)],
    "xsec_disp_rel60": [(">=", 1.5), (">=", 1.2), ("<=", 0.8)],
    "xsec_disp_pk10": [(">=", 0.98), (">=", 0.9), ("<=", 0.85)],
    "xsec_disp_d4": [("<=", 1), ("<=", 3), (">=", 4)],
    "crash_sec_n": [(">=", 10), (">=", 5), ("<=", 2)],
    "crash_sec_chg5": [(">=", 5), (">=", 2), ("<=", 0)],
    "mkt_rate_corr60": [(">=", 0.2), ("<=", -0.2), ("<=", 0)],
    # 担当2 51周目：信用残（需給）
    "mg_ratio": [(">=", 10), (">=", 5), ("<=", 2)],
    "mg_long_chg4": [("<=", 0), ("<=", -0.1), (">=", 0.1), (">=", 0.3)],
    "mg_cost_gap": [("<=", -0.2), ("<=", -0.1), (">=", -0.05)],   # 担当1 2026-12-19 3周目：信用買い方の推定含み損率
    "mg_cost_gap13": [("<=", -0.2), (">=", -0.05)],
    "sec_short5": [(">=", 0.45), (">=", 0.5), ("<=", 0.38)],   # 担当2 2026-12-19：業種別の空売り比率
    "ss_pos": [(">=", 0.01), (">=", 0.02), (">=", 0.04), ("<=", 0.0)],   # 担当2 2026-12-19：大口の空売り残高（報告の合計）
    "ss_n": [(">=", 2), (">=", 3)],
    "ss_chg20": [(">=", 0.005), (">=", 0.01), ("<=", -0.005)],
    "sec_short_chg": [(">=", 0.08), (">=", 0.15), ("<=", -0.08)],
    "sec_short_rel": [(">=", 0.03), (">=", 0.05), ("<=", -0.03)],
    "mkt_short5": [(">=", 0.43), (">=", 0.45), ("<=", 0.38)],
    "mg_due": [(">=", 0.3), (">=", 0.15), ("<=", 0.03)],
    "mg_due_past": [(">=", 0.3), ("<=", 0.03)],
    "mg_short_gap": [("<=", -0.2), ("<=", -0.1), (">=", 0.0)],
    "mkt_mg_gap": [("<=", -0.15), ("<=", -0.1), (">=", -0.03)],
    "mg_long_sh": [(">=", 0.05), (">=", 0.02), ("<=", 0.005)],
    "mg_short_sh": [(">=", 0.01), ("<=", 0.001)],
    "mg_long_sh_rel": [(">=", 2.0), ("<=", 0.5)],
    "sec_mg_gap": [("<=", -0.2), ("<=", -0.1)],
    "mg_gap_rel": [("<=", -0.1), (">=", 0.05)],   # 担当1 2026-12-15：>=0.1 を追加（押し目で信用買いが増えた銘柄）
    "mg_short_chg4": [(">=", 0.5), ("<=", 0)],
    "mg_long_d": [("<=", 2), (">=", 5)],
    "mkt_mg_chg4": [(">=", 0.05), ("<=", 0)],
    # 2026-12-15 戦略レビュー：投資部門別売買状況（買い越し額÷売買代金合計。閾値は2022/4〜の分布の10・25・75・90%付近）
    "frgn_net1": [("<=", -0.005), (">=", 0.007)],
    "frgn_net4": [("<=", -0.004), ("<=", 0), (">=", 0.005)],
    "ind_net4": [(">=", 0.001), ("<=", -0.003)],
    "trst_net4": [(">=", 0.0005), ("<=", -0.004)],
    "busco_net4": [(">=", 0.004), ("<=", 0.002)],
    # 担当1 2026-12-15：個人−海外の4週買い越しの差（プラス大＝個人が買い海外が売る）・海外の直近1週−4週の週平均（プラス＝売りの和らぎ）
    "flow_div4": [(">=", 0.005), ("<=", -0.005)],
    "frgn_turn": [(">=", 0.004), (">=", -0.004), ("<=", -0.004)],
    "dip_age": [("<=", 3), ("<=", 10), (">=", 15), (">=", 30)],   # 担当1 16周目：押し目（20日騰落≤-15%）が続いている日数
    "mg_short_d": [(">=", 1), (">=", 3), ("<=", 0.2)],
    "mg_long_chg12": [(">=", 0.5), (">=", 0.2), ("<=", -0.1)],
    "sec_mg_chg4": [(">=", 0.1), ("<=", 0)],
    "mg_rel_sec": [("<=", -0.1), (">=", 0.2)],
    "sec_turn20": [(">=", 0.01), (">=", 0.006), ("<=", 0.003)],
    "turn_rel_sec": [(">=", 2), (">=", 1.3), ("<=", 0.7)],
    "turn_exp": [(">=", 3), (">=", 2), ("<=", 1.2)],
    "disc_lag": [(">=", 45), (">=", 40), ("<=", 30)],
    "nk_beta": [(">=", 1.0), (">=", 0.5), ("<=", 0)],
    "nk_beta120": [(">=", 1.0), (">=", 0.5)],
    "nt_dn5": [("<=", -0.01), (">=", 0.01)],
    "nt_vol60": [(">=", 0.006), (">=", 0.009), ("<=", 0.005)],     # 担当2 136周目（手元8か月は 1.0〜1.2%）
    "nk_tail20": [("<=", -0.02), ("<=", -0.05), (">=", 0.02)],
    "mkt_rate_corr_chg": [(">=", 0.2), ("<=", -0.2)],
    "mkt_fx_corr60": [(">=", 0.4), (">=", 0.2), ("<=", 0)],
    "mkt_fx_corr_chg": [(">=", 0.2), ("<=", -0.2)],
    "sec20_rank": [("<=", 0.1), ("<=", 0.25), (">=", 0.75)],
    "sec_rank_chg20": [("<=", -0.5), ("<=", -0.3), (">=", 0.3)],
    "sec_rank_pmax": [(">=", 0.9), (">=", 0.75), ("<=", 0.4)],
    "sec_vol_exp": [(">=", 1.5), (">=", 1.2), ("<=", 0.8)],
    "engulf": [(">=", 1)],
    "ll_streak": [(">=", 5), (">=", 3), ("<=", 0)],
    "rnd_up": [("<=", 0.02), ("<=", 0.05), (">=", 0.5)],
    "sec_lead5": [(">=", 0.02), (">=", 0.0), ("<=", -0.02)],
    "sec_big20": [("<=", -0.15), ("<=", -0.08), (">=", 0.0)],
    "big_gap20": [(">=", 0.15), (">=", 0.08), ("<=", 0.03)],
    "prior_crash": [(">=", 1), ("<=", 0)],
    "eff20": [(">=", 0.6), (">=", 0.5), (">=", 0.4), (">=", 0.3), ("<=", 0.15)],
    "eff60": [(">=", 0.4), (">=", 0.25), ("<=", 0.1)],
    "sec_eff20": [("<=", -0.4), ("<=", -0.3), ("<=", -0.2), (">=", 0.0)],
    "vwap_dev20": [("<=", -0.15), ("<=", -0.10), (">=", 0.05)],
    "sec_lo60_off": [("<=", -0.1), ("<=", -0.05), (">=", 0)],
    "mkt_rv_exp": [(">=", 1.5), (">=", 1.2), ("<=", 0.8)],
    "mkt_ac20": [("<=", -0.2), ("<=", 0), (">=", 0.2)],
    "mkt_ac60": [("<=", -0.1), ("<=", 0), (">=", 0.1), (">=", 0.2)],
    "mkt_vr60": [("<=", 0.7), ("<=", 0.85), (">=", 1.2), (">=", 1.5)],
    "lh_streak": [(">=", 5), (">=", 3), ("<=", 0)],
    "mkt_rv_off": [("<=", -0.3), ("<=", -0.1), (">=", 0)],
    "mkt_speed": [(">=", 0.8), (">=", 0.5), ("<=", 0.2)],
    "sales_yld": [(">=", 2.0), (">=", 1.0), ("<=", 0.3)],
    "mkt_dn_tv": [(">=", 0.8), (">=", 0.7), ("<=", 0.3)],
    "mkt_dn_tv5": [(">=", 0.65), (">=", 0.6), ("<=", 0.4)],
    "disc_season": [(">=", 0.3), (">=", 0.15), ("<=", 0.03)],
    "mkt_disc_ret": [(">=", 0.02), (">=", 0.0), ("<=", -0.02)],
    "round_up": [("<=", 0.03), ("<=", 0.08), (">=", 0.2)],
    "fx_tail20": [("<=", -0.01), ("<=", -0.005), (">=", 0.005)],
    "rate_corr60": [(">=", 0.2), ("<=", -0.2)],
    "rate_tail20": [("<=", -0.02), (">=", 0.02)],
    "fx_tail5": [("<=", -0.003), (">=", 0.0), (">=", 0.003)],
    "oil_tail20": [("<=", -0.01), (">=", 0.0), (">=", 0.01)],
    "sec_fx_tail20": [("<=", -0.003), (">=", 0.0), (">=", 0.003)],
    "fx_tail_rel": [("<=", -0.003), (">=", 0.0), (">=", 0.003)],
    "us_tail20": [("<=", -0.005), (">=", 0.0), (">=", 0.01)],
    "sec_us_tail20": [("<=", -0.003), (">=", 0.0), (">=", 0.005)],
    "sec_disc_ret": [("<=", -0.05), ("<=", -0.02), (">=", 0.02)],
    "riskoff5": [(">=", 4), (">=", 3), (">=", 2), ("<=", 0)],   # 2026-12-02 担当1 145周目：≥2 を追加
    "us_rv_ratio": [("<=", 0.7), ("<=", 0.8), (">=", 1.3), (">=", 1.6)],
    "riskoff_off": [("<=", -2), ("<=", -1), (">=", 0)],
    "mkt_share": [(">=", 0.5), (">=", 0.25), ("<=", 0.0)],
    "sec_share": [(">=", 0.7), (">=", 0.4), ("<=", 0.1)],
    "pm_ret": [("<=", -0.15), ("<=", -0.08), (">=", 0.15)],
    "mtd_ret": [("<=", -0.15), ("<=", -0.08), (">=", 0.1)],
    "lim_dn20": [(">=", 1), (">=", 2)],
    "lim_up20": [(">=", 1), (">=", 2)],
    "gold_corr60": [(">=", 0.3), ("<=", -0.1)],
    "gold_tail20": [("<=", -0.005), (">=", 0.0), (">=", 0.01)],
    "beta_up60": [(">=", 1.5), (">=", 1.0), ("<=", 0.5)],
    "beta_dn60": [(">=", 1.5), ("<=", 0.5)],
    "beta_asym": [(">=", 0.3), (">=", 0.0), ("<=", -0.3)],
    "up_day_xs20": [(">=", 0.005), (">=", 0.0), ("<=", -0.005)],
    "vix_rv_gap": [(">=", 5), ("<=", 0), ("<=", -5)],
    "dn_day_xs20": [("<=", -0.005), ("<=", 0.0), (">=", 0.005)],
    "updn_xs20": [(">=", 0.005), ("<=", 0.0), ("<=", -0.01)],
    "sec_up_xs20": [("<=", -0.002), ("<=", 0.0), (">=", 0.002)],
    "up_xs_rel": [("<=", -0.003), ("<=", 0.0), (">=", 0.003)],
    "big_dn20": [(">=", 3), (">=", 1), ("<=", 0)],
    "crash_d40": [(">=", 5), (">=", 10)],   # 担当2 181周目：≥1・≤0 は既存の prior_crash（一致率99.4%）と同じなので外し、日数の多い版だけ残す
    "mkt_crash2": [(">=", 0.5), (">=", 0.6), ("<=", 0.4)],
    "big_dn_share": [(">=", 0.7), ("<=", 0.3)],
    "nt_chg20": [(">=", 0.02), ("<=", 0.0), ("<=", -0.02)],
    "nt_chg5": [(">=", 0.01), ("<=", 0.0), ("<=", -0.01)],
    "pbr_cross1": [(">=", 1)],
    "pbr_vs1": [("<=", -0.2), ("<=", 0.0), (">=", 0.0), (">=", 0.5)],
    "mkt_pbr1_frac": [(">=", 0.4), ("<=", 0.3)],
    "mkt_pbr1_chg20": [(">=", 0.05), (">=", 0.02), ("<=", -0.02)],
    "is_def": [(">=", 1), ("<=", 0)],
    "is_fin": [(">=", 1), ("<=", 0)],
    "def_sp20": [(">=", 0.05), (">=", 0.02), ("<=", 0.0), ("<=", -0.02)],
    "def_sp5": [(">=", 0.01), ("<=", 0.0), ("<=", -0.01)],
    "split60": [(">=", 1), ("<=", 0)],
    "split120": [(">=", 1)],
    "rsplit120": [(">=", 1)],
    "dd_hist": [(">=", 0.3), ("<=", 0.05)],
    "pnl_hist": [(">=", 0.02), ("<=", -0.02)],
    "crash_hit_hist": [(">=", 0.5), ("<=", 0.0)],
    "mkt_crash_hit": [(">=", 0.6), (">=", 0.4), ("<=", 0.2)],
    "ovh10": [("<=", 0.1), ("<=", 0.25), (">=", 0.5)],
    "ovh_all": [("<=", 0.5), (">=", 0.8), (">=", 0.95)],
    "gap_fill": [("<=", 0.05), ("<=", 0.10), ("<=", 0.20), (">=", 9)],
    "gap_cnt": [(">=", 1), (">=", 2), (">=", 3)],
    "sup5": [(">=", 0.3), (">=", 0.15), ("<=", 0.05)],
    "gap_age": [("<=", 5), ("<=", 10), (">=", 20)],
    "sec_gap_frac": [(">=", 0.3), (">=", 0.15), ("<=", 0.05)],
    "mkt_ovn20": [("<=", -0.05), ("<=", -0.02), (">=", 0.02)],
    "mkt_intra20": [("<=", -0.05), ("<=", -0.02), (">=", 0.02)],
    "ovn_min20": [("<=", -0.10), ("<=", -0.06), (">=", -0.02)],
    "ovn_xs20": [("<=", -0.10), ("<=", -0.06), (">=", 0.0)],
    "sec_ovn20": [("<=", -0.06), ("<=", -0.03), (">=", 0.0)],
    "mkt_gapdn20": [(">=", 3), (">=", 1), ("<=", 0)],
    "gap_sz": [(">=", 0.05), (">=", 0.03), ("<=", 0.02)],
    "gap_xs": [("<=", -0.05), ("<=", -0.02), (">=", -0.01)],
    "poc_dist": [(">=", 0.10), (">=", 0.20), ("<=", 0.0)],
    "mkt_gap_frac": [(">=", 0.3), (">=", 0.15), ("<=", 0.05)],
    "idx_gap_fill": [("<=", 0.05), ("<=", 0.10), (">=", 9)],
    "sec_crash_hit": [(">=", 0.7), (">=", 0.5), ("<=", 0.3)],
    "grw_sp20": [("<=", -0.05), ("<=", -0.02), (">=", 0.02)],
    "grw_sp5": [("<=", -0.02), ("<=", -0.01), (">=", 0.01)],
    "bd_left": [("<=", 3), ("<=", 7), (">=", 15)],
    "op_yld_rel": [(">=", 0.3), (">=", 0.15), ("<=", 0.0)],
    "up_vol5": [(">=", 2.0), (">=", 1.5), ("<=", 0.8)],
    "mkt_cap_pk5": [(">=", 0.10), (">=", 0.05), ("<=", 0.02)],
    "mkt_cap_off": [("<=", -0.05), ("<=", -0.02)],
    "sec_cap_pk5": [(">=", 0.3), (">=", 0.15), ("<=", 0.05)],
    "sec_cap_age": [("<=", 1), ("<=", 3), (">=", 5)],
    "sec_cap_days10": [(">=", 3), (">=", 2), ("<=", 1)],
    "sec_cap3_pk5": [(">=", 0.5), (">=", 0.3), ("<=", 0.1)],
    "sec_cap8_pk5": [(">=", 0.1), (">=", 0.05), ("<=", 0.0)],
    "sec_cap_xs": [(">=", 0.1), (">=", 0.05), ("<=", 0.0)],
    "jgb_hi250": [(">=", -0.02), (">=", -0.1), ("<=", -0.3)],
    "jgb_slope_chg20": [(">=", 0.05), ("<=", -0.05), ("<=", 0.0)],
    "min1_5": [("<=", -0.08), ("<=", -0.05), (">=", -0.03)],
    "sec_cap_prev": [(">=", 0.15), (">=", 0.05), ("<=", 0.02)],
    "mkt_tv_rel": [(">=", 1.3), (">=", 1.15), ("<=", 0.9)],
    "hi_age60": [("<=", 10), ("<=", 20), (">=", 40)],
    "dn_vol_dry": [("<=", 0.6), ("<=", 0.8), (">=", 1.5)],
    "pv_corr20": [("<=", -0.4), ("<=", -0.2), (">=", 0.2)],
    "sec_pv_corr20": [("<=", -0.3), ("<=", -0.15), (">=", 0.1)],
    "pv_corr_rel": [("<=", -0.15), ("<=", -0.2), (">=", 0.2)],
    "pv_corr_chg": [("<=", -0.3), ("<=", -0.15), (">=", 0.15)],
    "cmf20": [("<=", -0.2), ("<=", -0.1), (">=", 0.0), (">=", 0.1)],
    "pv40_rel": [("<=", -0.1), ("<=", -0.05), (">=", 0.05)],
    "q_start5": [("<=", 0), (">=", 1)],
    "rnd_x5": [("<=", 0), (">=", 1), (">=", 2)],
    "cmf_rel": [("<=", -0.1), (">=", 0.05), (">=", 0.1)],
    "mkt_pv_corr20": [("<=", -0.1), ("<=", 0.0), (">=", 0.1)],
    "cu_ret20": [("<=", -0.05), ("<=", 0.0), (">=", 0.05)],
    "cu_ret5": [("<=", -0.03), ("<=", -0.02), (">=", 0.03)],
    "cu_au20": [("<=", 0.0), (">=", 0.05)],
    "cn_ret20": [("<=", -0.03), (">=", 0.03)],
    "cn_ret5": [("<=", -0.02), ("<=", -0.04), (">=", 0.02)],
    "fomc_next": [("<=", 3), ("<=", 5), (">=", 15)],
    "fomc_prev": [("<=", 3), ("<=", 5)],
    "boj_next": [("<=", 3), ("<=", 5), (">=", 15)],
    "boj_prev": [("<=", 2), ("<=", 5)],
    "turn_up": [(">=", 3), (">=", 5)],
    "dbl_bot": [("<=", -0.1), ("<=", 0), (">=", 0), ("<=", 0.05)],
    "turn_pre": [(">=", 0.005), (">=", 0.01), ("<=", 0.003)],
    "hol_after": [("<=", 0), ("<=", 2), (">=", 10)],
    "ytd_ret": [("<=", -0.3), ("<=", -0.15), (">=", 0.3)],
    "kurt60": [(">=", 10), (">=", 5), ("<=", 2)],
    "cb_next": [("<=", 3), ("<=", 5), (">=", 10)],
    "crash_days": [("<=", 2), ("<=", 5), (">=", 10)],
    "qe_days": [("<=", 10), (">=", 30), (">=", 60)],
    "pen_days": [("<=", 3), ("<=", 10), (">=", 40)],
    "bank_sp20": [(">=", 0.03), ("<=", -0.03), ("<=", -0.06)],
    "jgb10y_chg5": [(">=", 0.03), ("<=", -0.03)],
    "jgb10y_chg60": [(">=", 0.15), ("<=", -0.05)],
    "jgb2y_chg5": [(">=", 0.02), ("<=", -0.02)],
    "stress_n": [(">=", 1), (">=", 2), (">=", 3), ("<=", 0)],
    "shadow_hi": [(">=", 0.02), (">=", 0.04), ("<=", 0.003)],
    "tv_conc": [(">=", 0.3), ("<=", 0.2)],
    "nfp_days": [("<=", 3), ("<=", 7), (">=", 21)],
    "sec_pbr_rel": [("<=", -0.3), (">=", 0.3)],
    "grw_tv_rel": [(">=", 0.15), ("<=", -0.15)],
    "sec_fcm_rel": [(">=", 0.02), ("<=", -0.02)],
    "sec_opy_pre": [("<=", -0.01), (">=", 0.01)],
    "sec_sy_rel": [("<=", -0.3), (">=", 0.3)],
    "opy_rank_sec": [(">=", 0.5), (">=", 0.75), ("<=", 0.25)],
    "sy_rank_sec": [(">=", 0.5), (">=", 0.75), ("<=", 0.25)],
    "cl_vwap1": [(">=", 0.01), (">=", 0.0), ("<=", -0.01)],
    "cl_vwap5": [(">=", 0.005), ("<=", -0.005)],
    "mkt_cl_vwap": [(">=", 0.003), ("<=", -0.003)],
    "cl_up_cnt5": [(">=", 3), (">=", 4), ("<=", 1)],
    "sec_cl_vwap": [(">=", 0.0), (">=", 0.003), ("<=", -0.003)],
    "wti_jpy_ret20": [(">=", 0.10), (">=", 0.0), ("<=", 0.0), ("<=", -0.10)],
    "msci_days": [("<=", 7), ("<=", 14), (">=", 60)],
    "op_prog": [(">=", 0.05), (">=", 0.0), ("<=", -0.05), ("<=", -0.15)],
    "prog_gap": [(">=", 0.05), (">=", 0.0), ("<=", -0.05)],
    "mkt_stop_hi5": [(">=", 0.004), (">=", 0.002), ("<=", 0.001)],
    "mkt_stop_net5": [("<=", 0.0008), ("<=", 0.001), ("<=", 0.0012), (">=", 0.002)],
    "mkt_stop_hi_rel": [("<=", 0.7), ("<=", 0.85), (">=", 1.3)],
    "sec_stop_hi20": [(">=", 0.003), ("<=", 0.0005)],
    "sec_stop_rel20": [(">=", 0.001), ("<=", -0.001)],
    "sec_rot20": [("<=", -0.3), ("<=", 0.0), (">=", 0.3), (">=", 0.6)],
    "mkt_up10_5": [("<=", 0.0045), ("<=", 0.0055), (">=", 0.007)],
    "mkt_up10_rel": [("<=", 0.85), (">=", 1.3)],
    "sec_stop_lo5": [(">=", 0.002), (">=", 0.005), ("<=", 0.0)],
    "mkt_stop_cool": [("<=", 0.6), ("<=", 0.8), (">=", 0.95)],
    "stop_hi60": [(">=", 1), (">=", 2), ("<=", 0)],
    "sec_rot_chg": [("<=", -0.3), (">=", 0.3)],
    "sec_opy_chg20": [(">=", 0.01), (">=", 0.0), ("<=", 0.0)],
    "mkt_hi60_frac": [(">=", 0.15), ("<=", 0.05)],
    "mkt_hl60": [(">=", 0.05), ("<=", -0.05)],
    "mkt_shoot5": [(">=", 0.08), ("<=", 0.04)],
    "mkt_hammer5": [(">=", 0.08), ("<=", 0.04)],
    "sec_opy_rel": [(">=", 0.02), ("<=", -0.02)],
    "tv_conc_chg20": [(">=", 0.03), ("<=", -0.03)],
    "shooting5": [(">=", 3), (">=", 2), ("<=", 0)],
    "stress_off": [("<=", -1), (">=", 0)],
    "jgb_slope_chg5": [(">=", 0.02), ("<=", -0.02)],
    "re_sp20": [(">=", 0.03), ("<=", -0.03)],
    "bank_sp5": [(">=", 0.02), ("<=", -0.02)],
}

LABEL = {
    "baa_lv": "米国の社債の上乗せ金利(Baa−10年国債・%pt・前日)", "baa_chg20": "米国の社債の上乗せ金利の20日変化(%pt・前日)",
    "baa_pk60": "米国の社債の上乗せ金利−60日最大(%pt・前日。0=不安の山)", "t10y2y": "米国の長短金利差(10年−2年・%pt・前日)",
    "t10y2y_chg60": "米国の長短金利差の60日変化(%pt・前日)",
    "vix_ts": "VIXの期間構造(VIX/3か月VIX・前日。1以上=目先のパニック)", "vix_ts_pk10": "VIXの期間構造−10日最大(前日。マイナス=パニックの山越え)",
    "btc_ret20": "ビットコインの4週騰落(前日)", "btc_dd60": "ビットコインの12週高値からの下落(前日)",
    "ovx_rel60": "原油の変動率指数(OVX)の60日平均比(前日)", "gvz_rel60": "金の変動率指数(GVZ)の60日平均比(前日)",
    "ret1": "前日比", "ret5": "5日騰落", "ret20": "20日騰落", "ret60": "60日騰落",
    "nt_vol60": "日経225−TOPIX(ETF)の日次騰落差の60日標準偏差(NTの開きの大きさ)",
    "nk_tail20": "日経寄りの向かい風(日経寄りの度合い×日経225−TOPIXの20日累計の騰落差)",
    "dev25": "25日線乖離", "dev75": "75日線乖離", "dev200": "200日線乖離", "mkt_dev200": "市場全体の200日線乖離(中央値)", "dev200_rel": "200日線乖離-市場の中央値", "ma_up": "5日線>25日線",
    "from_hi": "52週高値からの位置", "from_lo60": "60日安値からの上昇", "vol20": "20日ボラ(日次)",
    "tv20": "20日平均売買代金", "vratio": "出来高倍率(20日平均比)", "rsi14": "RSI14",
    "clpos": "当日レンジ内の終値位置", "gap": "当日の窓", "body": "当日の陽線/陰線幅",
    "mkt20": "市場全体の20日騰落(中央値)", "close": "株価",
    "breadth": "値上がり銘柄の割合", "adr25": "騰落レシオ(25日)",
    "lev_z": "個人の強気度(レバETF/インバETF売買代金の偏差)", "rel_sec20": "業種平均に対する20日騰落の差",
    "boj_next": "日銀の金融政策決定会合の結果が出るまでの営業日数", "boj_prev": "日銀の金融政策決定会合の結果が出てからの営業日数(0=当日)",
    "cb_next": "次の日銀会合・FOMCのどちらか早い方の結果までの営業日数",
    "turn_pre": "急落前(t-80〜t-21日)の平常時の回転率(売買代金/時価総額)",
    "hol_after": "連休明けからの営業日数(0=連休明け初日)", "mg_short_d": "信用売り残の回転日数(売り残/20日平均出来高)", "mg_long_chg12": "信用買い残の12週変化", "sec_mg_chg4": "業種全体の信用買い残の4週変化(中央値)", "mg_rel_sec": "信用買い残の4週変化−業種の中央値", "sec_turn20": "業種の回転率の中央値(20日平均売買代金/時価総額)", "turn_rel_sec": "回転率の業種の中央値に対する倍率", "turn_exp": "回転率の膨らみ(20日の回転率/急落前の平常時の回転率)", "disc_lag": "直近の決算発表の遅れ(期末から発表日までの日数)", "ytd_ret": "年初来の騰落(前年末の終値から)", "kurt60": "日次騰落の尖度(60日)",
    "dbl_bot": "以前の安値(t-120〜t-21日の最安値)からの距離(二番底)", "crash_days": "20日騰落-15%以下が続いている日数(急落の鮮度)",
    "turn_up": "連続安の後の初めての陽線(当日上げた日の直前の連続下落日数)", "qe_days": "四半期末(3・6・9・12月末)までの暦日数", "pen_days": "年金支給日(偶数月15日)までの暦日数", "bank_sp20": "銀行株−それ以外の20日騰落の差(中央値)", "bank_sp5": "銀行株−それ以外の5日騰落の差(中央値)", "jgb10y_chg5": "日本10年国債金利の5日変化(%pt・前日)", "jgb10y_chg60": "日本10年国債金利の60日変化(%pt・前日)", "re_sp20": "不動産株−それ以外の20日騰落の差(中央値)", "jgb2y_chg5": "日本2年国債金利の5日変化(%pt・前日)", "shadow_hi": "上ヒゲの長さ/株価", "tv_conc": "売買代金の上位20銘柄への集中度(市場全体)", "nfp_days": "米雇用統計(毎月第1金曜)までの暦日数", "sec_pbr_rel": "業種のPBR中央値/市場のPBR中央値(対数)", "grw_tv_rel": "売買代金に占めるグロース市場の割合(5日平均)の60日平均比", "sec_fcm_rel": "業種の予想営業利益率の中央値−市場の中央値", "sec_opy_pre": "40営業日前の業種の予想営業利益利回り−市場(急落前の割高さ)", "sec_sy_rel": "業種の売上高利回り(売上/時価総額)の中央値/市場の中央値(対数)", "opy_rank_sec": "業種内の予想営業利益利回りの順位(1=業種で最も割安)", "cl_vwap1": "終値−当日の平均約定価格(売買代金/出来高)の比(プラス=引けにかけ買われた)", "cl_vwap5": "終値−当日の平均約定価格の比(5日平均)", "mkt_cl_vwap": "市場全体の終値−平均約定価格の比(中央値)", "cl_up_cnt5": "直近5日で終値≥当日の平均約定価格だった日数", "wti_jpy_ret20": "円建て原油(WTI×ドル円)の20日騰落(前日)", "msci_days": "MSCIの定期見直し(2・5・8・11月末)までの暦日数", "op_prog": "営業利益の進捗率-標準進捗(会社予想比)", "mkt_stop_hi5": "市場全体でストップ高で引けた銘柄の割合(5日平均)", "mkt_stop_net5": "市場全体のストップ高−ストップ安の銘柄の割合(5日平均)", "mkt_stop_hi_rel": "市場全体のストップ高の割合(5日平均)/60日平均", "sec_stop_hi20": "同業種でストップ高で引けた銘柄の割合(20日平均)", "sec_rot20": "33業種の20日騰落の順位と20日前の順位の相関(マイナス=主役の業種が入れ替わった)", "mkt_up10_5": "市場全体で前日比+10%以上の銘柄の割合(5日平均)", "sec_stop_lo5": "同業種でストップ安で引けた銘柄の割合(5日平均)", "mkt_stop_cool": "ストップ高の割合(5日平均)/直近10日の最大(小さい=投機熱が冷め始めた)", "stop_hi60": "直近60日でストップ高で引けた日数", "mkt_up10_rel": "前日比+10%以上の銘柄の割合(5日平均)/60日平均", "sec_rot_chg": "業種の順位相関−その20日平均", "sec_stop_rel20": "同業種のストップ高の割合(20日平均)−市場全体", "prog_gap": "営業利益の進捗-売上の進捗(プラス=利益率が想定より良い)", "sec_cl_vwap": "業種全体の終値−平均約定価格の比(中央値)", "sy_rank_sec": "業種内の売上高利回りの順位(1=業種で最も割安)", "sec_opy_chg20": "業種の予想営業利益利回り−市場の20日変化(プラス=業種の割高さが解消)", "mkt_hi60_frac": "市場全体で60日高値を付けた銘柄の割合", "mkt_hl60": "市場全体の60日高値の割合−60日安値の割合", "mkt_shoot5": "市場全体で上ヒゲ≥2%の銘柄の割合(5日平均)", "mkt_hammer5": "市場全体で下ヒゲ≥2%の銘柄の割合(5日平均)", "sec_opy_rel": "業種の予想営業利益利回りの中央値−市場の中央値", "tv_conc_chg20": "売買代金の上位20銘柄への集中度−20日平均", "shooting5": "直近5日で上ヒゲ≥2%の日数", "stress_n": "市場全体のストレスの同時発生数(ディフェンシブ逃避・夜間の下げ・製造業の不振・指数の下落・金利の低下の5つ)", "stress_off": "市場全体のストレス数−直近10日の最大(マイナス=和らぎ始め)", "jgb_slope_chg5": "日本国債 10年-2年金利差の5日変化(%pt・前日)",
    "fomc_next": "FOMCの結果が判明するまでの営業日数", "fomc_prev": "FOMCの結果が判明してからの営業日数",
    "cn_ret20": "中国株(上証50 ETF)の20日騰落", "cn_ret5": "中国株(上証50 ETF)の5日騰落",
    "cu_ret20": "銅(ETF)の20日騰落", "cu_corr60": "銅(ETF)との60日相関(世界景気への連動)", "cu_ret5": "銅(ETF)の5日騰落", "cu_au20": "銅/金の比の20日変化(対数)",
    "gold_ret20": "金(ETF)の20日騰落", "bond_ret20": "国債ETFの20日騰落", "reit_ret20": "REIT(ETF)の20日騰落",
    "nk_ret20": "日経225(ETF)の20日騰落", "vix": "VIX恐怖指数(前日)", "vix_chg5": "VIXの5日変化(ポイント)",
    "us10y_chg60": "米10年金利の60日変化(%pt・前日)", "us10y_hi250": "米10年金利の1年高値からの差(%pt・前日。0=高値更新中)",
    "sp_dev200": "S&P500の200日線乖離(前日)",
    "us10y_chg20": "米10年金利の20日変化(%pt)", "jgb10y_chg20": "日本10年国債金利の20日変化(%pt)",
    "jgb_slope": "日本国債 10年-2年金利差(%pt)", "usdjpy_ret20": "ドル円の20日変化",
    "wti_ret20": "原油(WTI)の20日騰落", "sp500_ret1": "前夜のS&P500", "sp500_ret20": "S&P500の20日騰落",
    "nasdaq_ret5": "NASDAQの5日騰落", "month": "月", "dow": "曜日", "since_disc": "直近の決算発表からの日数",
    "up_streak": "連続陽線の日数", "vdry": "出来高の枯れ(5日平均/前60日平均)", "new_hi": "52週高値を終値で更新",
    "rng20": "20日の値幅(高値-安値)/株価", "ma75_slope": "75日線の20日間の傾き", "dom": "日付(月の何日)",
    "shadow_lo": "下ヒゲの長さ/株価", "max1_20": "直近20日の最大の日次上昇率", "gc5": "25日線が75日線を上抜けて5日以内",
    "pbr": "PBR(株価/直近BPS)", "fc_rev": "会社予想(営業利益)の直近の修正率", "sec20": "業種全体の20日騰落(中央値)",
    "prog_ex": "営業利益の進捗率-標準進捗(会社予想比)", "mcap": "時価総額", "sec5": "業種全体の5日騰落(中央値)",
    "hol_next": "連休前(次の営業日まで休日を挟む)", "beta60": "市場に対する60日ベータ", "fx_corr60": "円安との60日相関(為替感応度)",
    "down_frac20": "直近20日の下落日の割合", "sec_disp20": "業種内の20日騰落のばらつき", "sec_turn": "業種の20日騰落の変化(20日前比)",
    "op_yield": "予想営業利益の利回り(会社予想/時価総額)", "fc_margin": "予想営業利益率(会社予想)", "dn_streak": "終値の連続下落日数",
    "sales_prog": "売上の進捗率-標準進捗(会社予想比)", "vol_exp": "ボラの急拡大(5日/前60日)", "mkt5": "市場全体の5日騰落(中央値)",
    "disc_ret": "決算発表後の株価反応(発表前日比・20日以内)", "us_dd60": "S&P500の60日高値からの下落(前日)", "turn20": "売買の回転率(20日平均売買代金/時価総額)",
    "ovn20": "夜間(前日終値→始値)の20日累計騰落", "intra20": "日中(始値→終値)の20日累計騰落", "ovn5": "夜間(前日終値→始値)の5日累計騰落",
    "xs_disp5": "市場全体の騰落のばらつき(5日平均)", "fc_growth": "今期見通しの伸び(会社予想営業利益/前期実績)",
    "usdjpy_ret5": "ドル円の5日変化(前日)", "rev_up": "上向きの反転足(前日下落・終値が前日高値超え)", "hit_hist": "過去の+10%到達率(確定済みの直近60回)",
    "xs_gap": "個別の窓(当日の窓-全銘柄の窓の中央値)", "vix_rel60": "VIXの60日平均に対する倍率(前日)", "mkt_seg": "市場区分(1=プライム 2=スタンダード 3=グロース)",
    "idio20": "市場要因を除いた20日騰落(ベータ調整)", "frac_crash": "20日騰落-20%以下の銘柄の割合(市場全体)", "spread_chg20": "日米10年金利差の20日変化(%pt)", "spread_chg5": "日米10年金利差の5日変化(%pt・前日。マイナス=日本の金利が米国より上がった)", "rate_tail5": "短期の金利の追い風(金利感応度×日本10年金利の5日変化)",
    "mkt_gap": "市場全体の窓(全銘柄の窓の中央値)", "new_lo": "52週安値を終値で割り込み", "op_yoy": "営業利益の前年同期比(直近の決算)",
    "safe2": "リスク除外（本業が黒字・債務超過でない・直近60日に1日-15%以下の急落なし）", "biz_ok": "本業が黒字（直近決算と会社予想の営業利益がプラス）", "bps_ok": "債務超過でない（1株純資産がプラス）",
    "mfg": "製造業(東証33業種)",
    "vix_chg1": "VIXの1日変化(前日・ポイント)", "sec_crash": "同業種で20日騰落-15%以下の銘柄の割合", "days_hi20": "20日高値からの経過日数",
    "sec_ret1": "業種全体の当日の騰落(中央値)", "wti_ret5": "原油(WTI)の5日騰落(前日)",
    "sec_vratio": "業種全体の出来高倍率(中央値)", "mkt_vratio": "市場全体の出来高倍率(中央値)",
    "jp_rel5": "日本株の米国株に対する5日騰落の差",
    "ret250": "250日騰落(長期の勢い)", "min1_20": "直近20日の最大の日次下落率", "ud_vol20": "上昇日/下落日の出来高比(20日)",
    "sec_crash_chg5": "同業種の急落割合の5日変化", "sec_crash_pk": "同業種の急落割合の20日最大に対する比",
    "sec_big5": "業種の大型株(時価総額上位3)の5日騰落", "big_gap5": "業種の大型株の5日騰落-その銘柄の5日騰落",
    "us10y_chg5": "米10年金利の5日変化(%pt・前日)", "vix_pk20": "VIXの20日最大に対する比(前日)", "usdjpy_ret1": "ドル円の1日変化(前日)",
    "sales_yoy": "売上高の前年同期比(直近の決算)", "sec_wide": "急落が広がった業種の割合(市場全体)",
    "bounce5": "直近5日の安値からの戻り", "sec_bounce5": "同業種の直近5日の安値からの戻り(中央値)", "bounce_sec_rel": "5日安値からの戻り−業種の中央値(業種の戻りに対する先行)", "mkt_bounce5": "市場全体の直近5日の安値からの戻り(中央値)", "sec_tv_shr": "業種の売買代金シェアの5日/60日(業種への資金の出入り)", "tv_shr_sec": "業種内での銘柄の売買代金シェアの5日/60日", "sec_tv_shr_pk10": "業種の売買代金シェア(5日/60日)の直近10日の最大(資金集中の山)", "reb_cnt20": "直近20日(前日まで)に5日安値から+5%以上戻した日数(失敗した戻り)", "absorb20": "直近20日で夜間-1%以下かつ日中プラスの日数(寄り付きの売りの買い戻し)", "ovn_dn_frac20": "直近20日で夜間がマイナスだった日の割合", "from_lo250": "1年安値からの位置", "ipo_age": "上場からの営業日数(期間中の新規上場のみ・それ以外=9999)", "ovn_share20": "20日の下げのうち夜間(寄り付き)で起きた割合(1超=日中はむしろ上げ)", "is_elec": "電気機器", "inside1": "はらみ足(当日の高値・安値が前日の範囲内)", "nr4": "当日の値幅が直近4日で最小", "td_m": "月の何営業日目か", "is_hd": "持株会社(社名にホールディングス等)", "hol_prev": "前の営業日からの暦日数(4以上=連休明け)", "hol_in5": "直近5営業日に連休明けがあった", "spring5": "直近5日で前日までの60日安値を安値で割り込み終値で戻した日数(ダマシの安値割れ)", "brk_cl5": "直近5日で終値が前日までの60日安値を割った日数", "reb_fail": "直近20日の戻りの日の終値の最高値からの下げ(戻り売りに捕まった深さ)", "sec_fc_rev": "同業種の直近の会社予想(営業利益)の修正率(中央値)", "mkt_fc_up": "市場全体で直近の予想修正のうち上方修正の割合", "crash_speed": "下げの集中度(5日騰落/20日騰落)", "crash_speed3": "下げの集中度(3日騰落/20日騰落)", "crash_speed10": "下げの集中度(10日騰落/20日騰落)",
    "vol_climax": "出来高のクライマックス(当日/前60日の最大)",
    "skew60": "日次騰落の歪度(60日)", "illiq20": "非流動性(|日次騰落|/売買代金億円, 20日平均)", "illiq_chg": "流動性の急変(Amihud非流動性の5日平均/60日平均)", "dn_tv_share20": "下げ日の売買代金の割合(20日)", "mkt_illiq_chg": "市場全体の流動性の急変(銘柄のAmihud5日/60日の中央値)", "illiq_chg_rel": "市場に対する流動性の急変(銘柄/市場の中央値)", "illiq1_chg": "判定日当日の値の飛び方(当日のAmihud/60日平均)", "illiq10_chg": "流動性の急変(Amihud非流動性の10日平均/60日平均)", "hit10_rate": "跳ねやすさの実績(過去の日から20日以内に高値+10%に届いた割合・確定分のみ)", "vix_corr60": "VIXの1日変化との相関(60日)", "vix_tail5": "恐怖の向かい風(VIX相関×VIX5日変化)", "fye_months": "決算期末までの月数", "sec_illiq_chg": "業種ぐるみの流動性の急変(業種内のAmihud5日/60日の中央値)", "illiq_asym20": "下げ日と上げ日の値の飛びやすさの比(Amihud、20日)",
    "xs_skew5": "市場全体の5日騰落の歪度(全銘柄)",
    "z_drop20": "ボラで割った20日騰落(20日騰落/(60日ボラ×√20))", "gap_rec": "窓を開けて下げた日の日中の戻り(窓≤-2%)",
    "lo_days60": "60日安値からの経過日数",
    "mkt_dn_streak": "市場全体の連続下落日数(前日比の中央値)", "mkt_lo60_frac": "60日安値をつけた銘柄の割合(市場全体)",
    "sec_rel5": "業種の5日騰落-市場全体の5日騰落",
    "mkt_dd60": "日本の市場全体の60日高値からの下落(中央値指数)", "mkt_hi_days": "市場全体の120日高値からの経過日数(下げ相場の長さ)", "mkt_dd120": "市場全体の120日高値からの下落(中央値指数)", "sec_rank20": "業種内の20日騰落の順位(0=最も下げた)", "mkt_eyg": "市場全体の益回り(予想営業利益/時価総額の中央値)−日本10年金利", "mkt_eyg_chg20": "市場全体の益回り−金利の20日変化", "fx_eq_gap20": "ドル円の20日変化−市場全体の20日騰落(円安なのに株安)", "sec_bot_days20": "直近20日で騰落が業種内の下位10%だった日数", "sec_bot5_days20": "直近20日で騰落が業種内の下位5%だった日数", "sec_bot_days10": "直近10日で騰落が業種内の下位10%だった日数", "sec_z20": "業種の20日騰落の、その業種の過去250日での異例さ(z値)", "wk_dn_streak": "週足(5営業日ごと)の連続下落の週数", "sec_sudden": "同業種で突然急落した銘柄の割合(前の週は上げ・今週-8%以下)", "mkt_wk_dn": "市場全体の週足(5日騰落の中央値)の連続下落の週数",
    "hammer5": "直近5日で下ヒゲ≥2%の日数",
    "ac20": "日次リターンの20日自己相関", "px_lvl": "株価の水準(円)", "clpos5": "直近5日の引け位置の平均", "mkt_clpos": "市場全体の当日の引け位置(中央値、0=安値引け)", "sec_clpos": "業種の当日の引け位置(中央値)",
    "opm_chg": "営業利益率の前年同期比の変化(直近の決算)", "fx_vol20": "ドル円の20日ボラ(日次・前日)", "wti_vol20": "原油(WTI)の20日ボラ(日次・前日)", "rate_vol20": "米10年金利の日次変化の20日ボラ(%pt・前日)",
    "jgb2y_chg20": "日本2年金利の20日変化(%pt・前日)",
    "pre_trend": "急落前の騰落(60日前→20日前)", "sec_pre": "業種の急落前の騰落(60日前→20日前・中央値)",
    "sec_corr60": "業種との60日相関(日次騰落)",
    "bounce_rel": "60日安値からの戻り−業種の中央値", "sec_tv_rank": "業種内の売買代金の順位(1=最大)",
    "sec_up_frac": "当日に上げた業種内の銘柄の割合",
    "min1_days": "直近20日の最大の日次下落からの経過日数", "tv5_60": "売買代金の5日平均/60日平均",
    "rng5_20": "直近5日の値幅/直近20日の値幅", "dev5": "5日線乖離",
    "us_corr60": "前夜の米国株(S&P500)との60日相関", "cn_corr60": "中国株(上証50 ETF)との60日相関", "sec_cn_corr": "業種の中国株との60日相関(中央値)", "us_corr_chg": "前夜の米国株との20日相関−60日相関(プラス=最近つられ始めた)", "sec_us_corr": "業種の米国株との60日相関(中央値)", "us_corr_rel": "米国株との60日相関−業種の中央値", "sec_above25": "業種内で25日線より上の銘柄の割合",
    "mkt_above25": "市場全体で25日線より上の銘柄の割合",
    "rel_sec1": "当日の騰落−業種の当日の騰落(中央値)", "lo_cnt20": "直近20日で60日安値(終値)を更新した日数",
    "sec_mcap_rank": "業種内の時価総額の順位(1=最大)",
    "sh_chg": "発行済株式数の前回決算からの変化", "vol_rel_sec": "20日ボラ/業種の20日ボラ(中央値)",
    "sec60_rank": "業種の60日騰落の業種間の順位(0=最も下げた)",
    "sec_pbr_rank": "業種内のPBRの順位(0=最も割安)", "mkt_ab25_chg5": "市場全体で25日線より上の割合の5日変化",
    "gap_dn_cnt20": "直近20日で窓≤-2%を開けて下げた日数",
    "oil_corr60": "前日の原油(WTI)との60日相関", "sec_ab25_chg5": "業種内で25日線より上の割合の5日変化",
    "jp_us_dd": "日本株と米国株の60日高値からの下落の差",
    "vmax_ret": "直近20日で出来高最大の日の騰落", "vmax_days": "直近20日で出来高最大の日からの経過日数",
    "ret10": "10日騰落",
    "size_sp5": "小型株-大型株の5日騰落の差(時価総額の下位3割-上位3割)", "val_sp20": "低PBR株-高PBR株の20日騰落の差(下位3割-上位3割)",
    "ret20_xr": "20日騰落の全銘柄内の順位(0=最も下げた)", "sq_days": "次のSQ(第2金曜)までの暦日数", "div_days": "3月・9月末(配当の権利)までの暦日数", "div_after": "直近の3月・9月の権利落ち日からの暦日数(0〜小さい=権利落ち直後)",
    "sec_from_hi": "業種の52週高値からの位置(中央値)", "from_hi_rel": "52週高値からの位置-業種の中央値",
    "rsi2": "2日RSI", "rsi_div": "20日安値圏でのRSI14の20日最低からの戻り(強気ダイバージェンス)", "mkt_ret1": "市場全体のその日の騰落(中央値)", "mkt_corr20": "市場全体(中央値)との20日相関", "mkt_corr_chg": "市場との20日相関−60日相関(連れ安の強まり)", "mkt_corr_avg": "全銘柄の市場との20日相関の平均(一斉に動く度合い)",
    "ndx_spx5": "ナスダック-S&P500の5日騰落の差(前日)", "usdjpy_dev60": "ドル円の60日平均からの乖離(前日)", "sec_rsi2": "業種内の2日RSIの中央値",
    "sec_dn_streak": "業種の連続下落日数(業種の前日比の中央値)", "ret1_z": "当日の騰落/20日ボラ", "sec_lo60_frac": "業種内で60日安値をつけた銘柄の割合",
    "rate_sp": "日米10年金利差の水準(%pt・前日)", "sec_crash_days": "業種の急落状態(急落割合≥15%)の連続日数", "sec_rank5": "業種内の5日騰落の順位(0=最も下げた)",
    "bps_chg": "BPSの前回決算からの変化", "mkt_lo60_chg5": "市場全体の60日安値割合の5日変化", "sec_op_yoy": "業種内の営業利益の前年同期比(中央値)",
    "sec5_rank": "業種の5日騰落の業種間の順位(0=最も下げた)", "dd20": "20日高値(終値)からの下落率",
    "mfg_sp20": "製造業-非製造業の20日騰落の差(中央値)", "mom_sp5": "モメンタムの崩れ(60日騰落の上位3割-下位3割の直近5日騰落の差)", "xsec_disp20": "業種の20日騰落の業種間のばらつき(標準偏差)", "mkt_us_corr20": "日本市場全体と前夜の米国株の20日相関", "mkt_us_corr_chg": "日本市場と米国株の20日相関−60日相関", "disc_share": "20日の下げのうち決算発表後の反応の割合(発表なし=0)", "stop_lo5": "直近5日のストップ安(制限値幅いっぱいで安値引け)の日数", "stop_hi20": "直近20日のストップ高の日数", "mkt_stop_lo": "当日ストップ安の銘柄の割合(市場全体)", "xsec_disp_chg5": "業種間のばらつきの5日変化", "xsec_disp_rel60": "業種間のばらつきの60日平均に対する倍率", "xsec_disp_pk10": "業種間のばらつきの直近10日の最大に対する位置(1=今日が山)", "xsec_disp_d4": "直近10日で業種間のばらつき≥4%の日数", "crash_sec_n": "同業種急落≥15%の業種の数(33業種中)", "crash_sec_chg5": "同業種急落≥15%の業種の数の5日変化", "mkt_rate_corr60": "市場全体と日本10年金利の変化の60日相関", "mkt_rate_corr_chg": "市場全体と金利の20日相関−60日相関", "mkt_fx_corr60": "市場全体とドル円の60日相関", "mkt_fx_corr_chg": "市場全体とドル円の20日相関−60日相関", "mg_ratio": "信用倍率(信用買い残/売り残・前週末)", "mg_long_chg4": "信用買い残の4週変化率", "mg_short_chg4": "信用売り残の4週変化率", "mg_long_d": "信用買い残が20日平均出来高の何日分か", "mg_cost_gap": "信用買い方の推定含み損率(終値/買い残が増えた週の加重平均終値(26週)−1)", "mg_cost_gap13": "信用買い方の推定含み損率(13週で推定)", "sec_short5": "業種の空売り比率(5日平均・前日まで)", "ss_pos": "大口の空売り残高の合計(発行済株式数比・0.5%以上の報告・前日まで)", "ss_n": "大口の空売りを報告している機関の数", "ss_chg20": "大口の空売り残高の20日変化", "sec_short_chg": "業種の空売り比率の5日平均/60日平均−1(空売りの急増)", "sec_short_rel": "業種の空売り比率−市場全体(5日平均)", "mkt_short5": "市場全体の空売り比率(5日平均・前日まで)", "mg_due": "6か月期日が迫る買い残の割合(22〜26週前の買い残の増加/いまの買い残)", "mg_due_past": "6か月期日を過ぎた買い残の割合(27〜30週前の増加/いまの買い残)", "mkt_mg_gap": "市場全体の信用買い方の推定含み損率(中央値)", "mg_long_sh": "信用買い残の発行済株式数に対する割合(回転日数×回転率で近似)", "mg_short_sh": "信用売り残の発行済株式数に対する割合(近似)", "mg_long_sh_rel": "信用買い残の株数割合/業種の中央値", "sec_mg_gap": "業種全体の信用買い方の推定含み損率(中央値)", "mg_gap_rel": "信用買い方の推定含み損率−業種の中央値", "mg_short_gap": "信用売り方の推定損益(終値/売り残が増えた週の加重平均終値(26週)−1。マイナス=売り方が利益)", "mkt_mg_chg4": "市場全体の信用買い残の4週変化(売買代金5億円以上の銘柄の中央値)", "frgn_net1": "海外投資家の買い越し(直近1週・売買代金比)", "frgn_net4": "海外投資家の買い越し(4週・売買代金比)", "ind_net4": "個人の買い越し(4週・売買代金比)", "trst_net4": "信託銀行(年金など)の買い越し(4週・売買代金比)", "busco_net4": "事業法人(自社株買いなど)の買い越し(4週・売買代金比)", "flow_div4": "個人−海外投資家の買い越しの差(4週・売買代金比。プラス=個人が買い海外が売る)", "frgn_turn": "海外投資家の直近1週−4週の週平均の買い越し(プラス=売りの和らぎ)", "dip_age": "20日騰落-15%以下が続いている営業日数(1=今日はじめて)", "nk_beta": "日経225寄りの度合い(TOPIXを除いた日経225−TOPIXの差への60日感応度)", "nt_dn5": "日経225−TOPIX(ETF)の5日累計の騰落差", "nk_beta120": "日経225寄りの度合い(120日)","sec20_rank": "業種の20日騰落の業種間の順位(0=最も下げた)", "sec_rank_chg20": "業種の20日騰落の順位の20日変化(マイナス=上位から下位へ)", "sec_rank_pmax": "業種の20〜80日前の順位の最大(1=少し前まで最上位)",
    "sec_vol_exp": "業種内のボラ拡大(5日/60日)の中央値",
    "engulf": "陽の包み足(前日陰線を当日陽線が包む)", "ll_streak": "安値の連続切り下げ日数", "rnd_up": "直下の価格の節目(100円・1000円など)からの距離",
    "sec_big20": "業種の大型株(時価総額上位3割)の20日騰落(中央値)", "big_gap20": "業種の大型株の20日騰落-その銘柄の20日騰落(その銘柄だけの下げ)", "sec_lead5": "業種内の大型株(時価総額上位3割)の5日騰落-業種全体(中央値)", "prior_crash": "2度目の急落(t-60〜t-21に20日騰落-15%以下の日あり=1)",
    "eff60": "60日の値動きの効率(|60日騰落|/日次騰落の絶対値の合計)", "sec_eff20": "業種全体の20日の下げのまっすぐさ(符号つき効率の中央値。マイナス=業種ごと一方向に下げた)", "eff20": "20日の値動きの効率(|20日騰落|/日次騰落の絶対値の合計)", "vwap_dev20": "20日の出来高加重平均価格(VWAP)からの乖離", "sec_lo60_off": "業種内の60日安値割合-直近5日の最大値(投げ売りのピーク越え)", "mkt_ac20": "市場全体の日次騰落の20日自己相関(マイナス=反転しやすい相場)", "mkt_ac60": "市場全体の日次騰落の60日自己相関", "mkt_vr60": "市場全体の60日分散比(5日騰落の分散/5×1日騰落の分散。1未満=戻りやすい)", "mkt_rv_exp": "市場全体のボラ拡大(前日比の中央値の5日/60日標準偏差)", "lh_streak": "高値の連続切り下げ日数", "mkt_rv_off": "市場全体のボラ拡大-直近5日の最大値(乱高下の峠越え)", "mkt_speed": "市場全体の下げの速さ(5日騰落/20日騰落の中央値)", "sales_yld": "予想売上高/時価総額(PSRの逆数)", "mkt_dn_tv": "市場全体の売買代金のうち下落銘柄の割合", "mkt_dn_tv5": "市場全体の売買代金のうち下落銘柄の割合(5日平均)", "disc_season": "直近10日以内に決算発表した銘柄の割合(決算シーズン)", "mkt_disc_ret": "直近10日の決算発表銘柄の株価反応(中央値)", "round_up": "上の切りのよい株価(桁の半分単位)までの距離", "fx_tail20": "為替の追い風(為替感応度×ドル円の20日変化)", "rate_corr60": "日本10年金利の上昇との60日相関(金利感応度)", "rate_tail20": "金利の追い風(金利感応度×10年金利の20日変化)", "fx_tail5": "為替の短期の追い風(為替感応度×ドル円の5日変化)", "oil_tail20": "原油の追い風(原油との相関×WTIの20日騰落)", "sec_fx_tail20": "業種全体の為替の追い風(中央値)", "fx_tail_rel": "為替の追い風-業種の中央値", "us_tail20": "米国株の追い風(米国株との相関×S&P500の20日騰落)", "sec_us_tail20": "業種全体の米国株の追い風(中央値)", "sec_disc_ret": "同業種で直近10日に決算発表した銘柄の株価反応(中央値)", "riskoff5": "リスクオフの総合点(5日で円高・VIX上昇・米金利低下・米株安の数)", "us_rv_ratio": "米国株(S&P500)の5日/60日の実現ボラ比(前日。小さい=米国が異常に静か)", "riskoff_off": "リスクオフの和らぎ(総合点-直近5日の最大)", "mkt_share": "20日の下げのうち市場全体で説明できる割合(ベータ×市場の騰落)", "sec_share": "20日の下げのうち業種全体で説明できる割合", "pm_ret": "前月の月間騰落", "mtd_ret": "月初来の騰落(前月末から)", "lim_dn20": "直近20日でストップ安付近で引けた日数", "lim_up20": "直近20日でストップ高付近で引けた日数", "gold_corr60": "金(ETF)との60日相関", "gold_tail20": "金の追い風(金との相関×金の20日騰落)", "beta_up60": "市場が上げた日だけの60日ベータ", "beta_dn60": "市場が下げた日だけの60日ベータ", "beta_asym": "上げの日のベータ−下げの日のベータ", "up_day_xs20": "直近20日の市場が上げた日の超過騰落(平均)", "vix_rv_gap": "VIX(前日)−日経225の20日実現ボラ", "dn_day_xs20": "直近20日の市場が下げた日の超過騰落(平均)", "updn_xs20": "上げた日の超過騰落−下げた日の超過騰落", "sec_up_xs20": "業種内の市場が上げた日の超過騰落(中央値)", "up_xs_rel": "市場が上げた日の超過騰落−業種の中央値", "pbr_cross1": "急落でPBR1倍を新たに割った(20日前は1倍超)", "pbr_vs1": "PBR−1", "mkt_pbr1_frac": "市場全体でPBR1倍割れの銘柄の割合", "mkt_pbr1_chg20": "PBR1倍割れの銘柄の割合の20日変化", "is_def": "ディフェンシブ業種(食料品・医薬品・電気ガス・陸運)", "is_fin": "金融業(銀行・証券・保険・その他金融)", "def_sp20": "ディフェンシブ業種−それ以外の20日騰落の差(中央値)", "def_sp5": "ディフェンシブ業種−それ以外の5日騰落の差(中央値)", "split60": "直近60日以内に株式分割", "split120": "直近120日以内に株式分割", "rsplit120": "直近120日以内に株式併合", "dd_hist": "過去の-10%下落の起きやすさ(確定済みの直近60回)", "mkt_crash2": "市場全体で急落中(20日騰落≤-15%)の銘柄のうち2度目の急落の割合", "crash_d40": "21〜60営業日前に20日騰落-15%以下だった日数(2度目の急落)", "big_dn20": "直近20日の大陰線(前日比-5%以下)の日数", "big_dn_share": "20日の下げのうち大陰線の日の下げの割合", "nt_chg20": "NT倍率(日経225/TOPIXのETF)の20日変化", "nt_chg5": "NT倍率の5日変化", "pnl_hist": "過去の平均損益(確定済みの直近60回)", "crash_hit_hist": "その銘柄の急落時(20日騰落≤-15%)の過去の勝率(確定済み・120日)", "mkt_crash_hit": "市場全体の最近の急落買いの勝率(確定済み・20営業日)",
    "ovh10": "上値の売り圧力(60日の売買代金のうち終値〜+10%で売買された割合)", "ovh_all": "上に捕まった買い手(60日の売買代金のうち終値より上の割合)", "gap_fill": "埋まっていない上の下窓までの距離(40日・窓なし=9.9)", "gap_cnt": "埋まっていない上の下窓の数(40日)", "sup5": "下値の支え(60日の売買代金のうち終値〜-5%で売買された割合)", "poc_dist": "60日で最も売買が多かった価格帯の終値からの距離", "gap_age": "最も近い埋まっていない下窓を開けてからの日数", "sec_gap_frac": "同業種で+10%以内に埋まっていない下窓がある銘柄の割合", "mkt_ovn20": "市場全体の夜間の20日累計騰落(中央値)", "mkt_intra20": "市場全体の日中の20日累計騰落(中央値)", "ovn_min20": "20日で最も大きい夜間の下げ(1日の窓)", "ovn_xs20": "夜間の20日累計騰落-市場全体の中央値(個別要因の夜間の下げ)", "sec_ovn20": "業種全体の夜間の20日累計騰落(中央値)", "mkt_gapdn20": "直近20日で市場全体の窓が-1%以下の日数", "gap_sz": "最も近い埋まっていない下窓の大きさ", "gap_xs": "最も近い埋まっていない下窓の日の個別の窓(全銘柄の中央値との差)", "mkt_gap_frac": "市場全体で+10%以内に埋まっていない下窓がある銘柄の割合", "idx_gap_fill": "TOPIX(ETF)の埋まっていない上の下窓までの距離(窓なし=9.9)", "sec_crash_hit": "同業種の急落買いの過去の勝率(確定済み・60営業日)", "grw_sp20": "グロース市場−プライム市場の20日騰落の差(中央値)", "grw_sp5": "グロース市場−プライム市場の5日騰落の差(中央値)", "bd_left": "月末までの残り平日数", "op_yld_rel": "利益利回りの自社の過去120日中央値に対する上昇率(割安化)", "up_vol5": "直近5日の陽線の日の出来高/20日平均の最大", "mkt_cap_pk5": "前日比-5%以下の銘柄の割合(市場全体)の直近5日の最大(投げ売りの日)", "mkt_cap_off": "前日比-5%以下の銘柄の割合-直近5日の最大(投げ売りの峠越え)", "sec_cap_pk5": "同業種で前日比-5%以下の銘柄の割合の直近5日の最大", "sec_cap_age": "同業種の投げ売りの日(10日で-5%以下の割合が最大・10%以上)からの日数", "sec_cap_days10": "直近10日で同業種の-5%以下の割合が10%以上だった日数", "sec_cap3_pk5": "同業種で前日比-3%以下の銘柄の割合の直近5日の最大", "sec_cap8_pk5": "同業種で前日比-8%以下の銘柄の割合の直近5日の最大", "sec_cap_xs": "業種の投げ売り-市場全体の投げ売り(-5%以下の割合の5日最大の差)", "jgb_hi250": "日本10年金利の1年高値からの差(%pt)", "jgb_slope_chg20": "日本の長短金利差(10年-2年)の20日変化(%pt)", "min1_5": "直近5日で最も大きい前日比の下げ", "mkt_tv_rel": "市場全体の売買代金の5日平均/60日平均(商いの膨らみ)", "hi_age60": "60日高値(終値)からの経過日数(下げの古さ)", "dn_vol_dry": "下げた日の出来高の枯れ(直近5日/6〜20日前の平均)", "pv_corr20": "価格と出来高の20日相関(マイナス=下げの日ほど商いが膨らむ)", "sec_pv_corr20": "業種の価格と出来高の20日相関(中央値)", "pv_corr_rel": "価格と出来高の20日相関-業種の中央値", "pv_corr_chg": "価格と出来高の相関の20日版-60日版(投げの商いが最近始まった)", "mkt_pv_corr20": "市場全体の価格と出来高の20日相関(中央値)", "pv40_rel": "価格と出来高の40日相関-業種の中央値(長く続く投げの癖)", "q_start5": "四半期の初め(1・4・7・10月の5営業日目まで)", "rnd_x5": "直近5日で割り込んだ切りのよい株価(桁の半分単位)の段数", "cmf20": "チャイキン・マネーフロー20日(商いの多い日の引け位置。プラス=買い集め)", "cmf_rel": "チャイキン・マネーフロー20日-業種の中央値","sec_cap_prev": "同業種の20〜60日前の投げ売り(前日比-5%以下の割合の最大)",
}
POINT_FEATS = {"vix_ts", "vix_ts_pk10", "ovx_rel60", "gvz_rel60", "baa_lv", "baa_chg20", "baa_pk60", "t10y2y", "t10y2y_chg60", "spread_chg5", "us10y_chg60", "us10y_hi250", "jgb2y_chg5", "jgb_slope_chg5", "jgb10y_chg5", "jgb10y_chg60", "jgb_hi250", "jgb_slope_chg20", "rate_sp", "jgb2y_chg20", "us10y_chg5", "vix_chg1", "spread_chg20", "vix", "vix_chg5", "us10y_chg20", "jgb10y_chg20", "jgb_slope", "adr25", "lev_z"}
DOW = "月火水木金"


def fmt_cond(f, op, th):
    lab = LABEL.get(f, f)
    if f in ("ma_up", "new_hi", "gc5", "hol_next", "engulf", "safe2", "biz_ok", "bps_ok"):
        return lab
    if f in ("wk_dn_streak", "mkt_wk_dn"):
        return f"{lab} {op} {th:g}週"
    if f in ("up_streak", "dn_streak"):
        return f"{lab} {op} {th:g}日"
    if f in ("tv20", "mcap"):
        return f"{lab} {op} {th/1e8:g}億円"
    if f in ("close",):
        return f"{lab} {op} {th:g}円"
    if f == "month":
        return f"{int(th)}月"
    if f == "dow":
        return f"{DOW[int(th)]}曜日"
    if f == "dom":
        return f"{lab} {op} {th:g}日"
    if f in ("days_hi20", "sec_bot_days20", "sec_bot5_days20", "sec_bot_days10", "crash_d40", "lo_days60", "mkt_dn_streak", "min1_days", "gap_dn_cnt20", "vmax_days", "sq_days", "div_days", "div_after", "sec_dn_streak", "sec_crash_days", "ll_streak", "lh_streak", "stop_lo5", "stop_hi20", "mkt_hi_days", "gap_age", "mkt_gapdn20", "hi_age60", "turn_up", "qe_days", "pen_days", "crash_days", "cb_next", "hol_after", "disc_lag", "nfp_days", "msci_days", "stop_hi60", "dip_age"):
        return f"{lab} {op} {th:g}日"
    if f in ("stress_n", "stress_off"):
        return f"{lab} {op} {th:g}個"
    if f == "shooting5":
        return f"{lab} {op} {th:g}日"
    if f == "since_disc":
        return f"{lab} {op} {th:g}日"
    if f == "ss_n":
        return f"{lab} {op} {th:g}社"
    if f == "breadth":
        return f"{lab} {op} {th*100:g}%"
    if f in POINT_FEATS:
        return f"{lab} {op} {th:g}"
    if f == "mkt_seg":
        if op == "<=" and th == 2:
            return "グロース以外(プライム・スタンダード)"
        return {1: "プライム", 2: "スタンダード", 3: "グロース"}.get(int(th), lab) if op == "==" else f"{lab} {op} {th:g}"
    if f == "mfg":
        return "製造業" if op == ">=" else "非製造業"
    if f == "is_elec":
        return "電気機器" if op == ">=" else "電気機器以外"
    if f == "is_def":
        return "ディフェンシブ業種" if op == ">=" else "ディフェンシブ業種以外"
    if f == "is_fin":
        return "金融業" if op == ">=" else "金融業以外"
    if f in ("cn_corr60", "sec_cn_corr", "us_corr_chg", "sec_us_corr", "us_corr_rel", "rate_tail5", "mg_long_sh_rel", "sec_vratio", "mkt_vratio", "vratio", "rsi14", "clpos", "vdry", "pbr", "vol_exp", "vix_rel60", "sec_crash_pk", "vix_pk20", "sec_wide", "hammer5", "ac20", "px_lvl", "clpos5", "sec_corr60", "sec_tv_rank", "sec_up_frac", "tv5_60", "rng5_20", "us_corr60", "sec_above25", "mkt_above25", "lo_cnt20", "sec_mcap_rank", "oil_corr60", "ret20_xr", "rsi2", "rsi_div", "sec_rsi2", "ret1_z", "sec_lo60_frac", "sec_rank5", "prior_crash", "eff20", "sec_lo60_off", "mkt_rv_exp", "mkt_rv_off", "mkt_ac20", "mkt_ac60", "mkt_vr60", "opy_rank_sec", "sy_rank_sec", "cl_up_cnt5", "mkt_stop_hi_rel", "sec_rot20", "sec_rot_chg", "mkt_up10_rel", "mkt_stop_cool", "mkt_speed", "sales_yld", "mkt_dn_tv", "mkt_dn_tv5", "disc_season", "fx_tail20", "rate_corr60", "cu_corr60", "rate_tail20", "fx_tail5", "oil_tail20", "sec_fx_tail20", "fx_tail_rel", "us_tail20", "sec_us_tail20", "riskoff5", "riskoff_off", "us_rv_ratio", "lim_dn20", "lim_up20", "vix_corr60", "vix_tail5", "fye_months", "gold_corr60", "gold_tail20", "beta_up60", "beta_dn60", "beta_asym", "vix_rv_gap", "pbr_cross1", "pbr_vs1", "split60", "split120", "rsplit120", "big_dn20", "big_dn_share", "ovh10", "ovh_all", "gap_cnt", "mkt_gap_frac", "sup5", "sec_gap_frac", "sec_crash_hit", "bd_left", "up_vol5", "sec_cap_age", "sec_cap_days10", "mg_ratio", "mg_long_d", "nk_beta", "nk_beta120", "fomc_next", "fomc_prev", "boj_next", "boj_prev", "mkt_tv_rel", "dn_vol_dry", "pv_corr20", "sec_pv_corr20", "pv_corr_rel", "pv_corr_chg", "mkt_pv_corr20", "pv40_rel", "q_start5", "cmf20", "cmf_rel", "sec_tv_shr", "tv_shr_sec", "mkt_fc_up", "sec_tv_shr_pk10", "reb_cnt20", "inside1", "nr4", "ovn_share20"):
        return f"{lab} {op} {th:g}"
    return f"{lab} {op} {th*100:+g}%"


def rule_key(conds):
    s = json.dumps(sorted([list(map(str, c)) for c in conds]))
    return hashlib.md5(s.encode()).hexdigest()[:12]


def apply(q, conds):
    m = pd.Series(True, index=q.index)
    m &= ~q["etf"]
    for f, op, th in BASE + conds:
        if f not in q.columns:
            return m & False
        if op == ">=":
            m &= q[f] >= th
        elif op == "<=":
            m &= q[f] <= th
        else:
            m &= q[f] == th
    return m


def dedup_trades(q, mask):
    """同一銘柄は保有期間(HOLD日)中に重ねて買わない"""
    sel = q.loc[mask & q["win"].notna(), ["code", "date", "win", "pnl", "dd10"]]
    if sel.empty:
        return sel
    sel = sel.copy()
    sel["idx"] = sel.index  # 行番号は銘柄内で日付順に連続
    keep = []
    last_code, last_idx = None, -10**9
    for code, idx in zip(sel["code"].values, sel["idx"].values):
        if code != last_code:
            last_code, last_idx = code, -10**9
        if idx - last_idx > HOLD:
            keep.append(True)
            last_idx = idx
        else:
            keep.append(False)
    return sel[np.array(keep)]


def evaluate(q, conds, edges):
    t = dedup_trades(q, apply(q, conds))
    res = {"n": int(len(t))}
    if len(t) == 0:
        return res
    res.update(win=float(t["win"].mean()), pnl=float(t["pnl"].mean()), dd10=float(t["dd10"].mean()))
    splits = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = t[(t["date"] >= a) & (t["date"] < b)]
        splits.append({"n": int(len(s)),
                       "win": float(s["win"].mean()) if len(s) else None,
                       "pnl": float(s["pnl"].mean()) if len(s) else None})
    res["splits"] = splits
    return res


def passes(res, champ):
    if res.get("n", 0) < MIN_N:
        return False
    sp = res["splits"]
    if any(s["n"] < MIN_N_SPLIT for s in sp):
        return False
    if any(s["pnl"] is None or s["pnl"] <= 0 for s in sp):
        return False
    if PROFILE == "momo":   # 研究③（利用者「なるべく早く勝てる」）：勝率ではなく1回あたりの平均損益で比べる（保有日数は短く固定）
        if res["pnl"] < (champ.get("pnl") or -1) + 0.002:
            return False
        csp = [x.get("pnl") for x in champ.get("splits", []) if x.get("pnl") is not None]
        return min(x["pnl"] for x in sp) > (min(csp) if csp else -1)
    if res["win"] < champ["win"] + 0.01:
        return False
    if min(s["win"] for s in sp) <= min(s["win"] for s in champ["splits"]):
        return False
    return True


def candidates(champ_conds, tested):
    """チャンピオン + 条件1つ追加 / 条件1つ差し替え / 条件1つ削除 / 単独・2条件の新規"""
    singles = [[f, op, th] for f, lst in GRID.items() for op, th in lst]
    out = []
    # 研究担当が手元データの速報で有望と見た組み合わせ（rules/seeds.json）を最優先で検証
    try:
        for s in json.load(open(os.path.join(RDIR, "seeds.json"), encoding="utf-8")).get("seeds", []):
            cs = [list(c) for c in s.get("conds", [])]
            out.append(cs)
            if champ_conds:
                out.append(champ_conds + [c for c in cs if c[0] not in {x[0] for x in champ_conds}])
    except Exception:
        pass
    used = {c[0] for c in champ_conds}
    for s in singles:                      # 1つ追加
        if s[0] not in used:
            out.append(champ_conds + [s])
    for i, c in enumerate(champ_conds):    # 1つ差し替え・削除
        for s in singles:
            if s[0] == c[0] and s != c:
                out.append(champ_conds[:i] + [s] + champ_conds[i + 1:])
        out.append(champ_conds[:i] + champ_conds[i + 1:])
    for s in singles:                      # 単独
        out.append([s])
    rng = np.random.default_rng(len(tested) + int(dt.datetime.now().strftime("%Y%m%d%H")))
    for _ in range(3000):                  # ランダム2〜3条件（探索の幅）
        k = rng.integers(2, 4)
        pick = rng.choice(len(singles), size=k, replace=False)
        cs = [singles[i] for i in pick]
        if len({c[0] for c in cs}) == k:
            out.append(cs)
    seen, uniq = set(), []
    for cs in out:
        key = rule_key(cs)
        if key not in seen and key not in tested:
            seen.add(key)
            uniq.append(cs)
    return uniq


# --------------------------------------------------------------------------
# 出力
# --------------------------------------------------------------------------

def pct(x, d=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{d}f}%"


def today_signals(q, conds, last_date, limit=30):
    m = apply(q, conds) & (q["date"] == last_date)
    s = q.loc[m, ["code", "sector", "close", "ret1", "ret20", "vratio", "tv20"]].copy()
    s = s.sort_values("tv20", ascending=False)
    return s.head(limit) if limit else s


# トップページ（docs/index.html）に載せる「勝率がいちばん高いルールに当てはまる銘柄」の欄
SIG_HTML = os.path.join("docs", {"short": "_short_signals.html", "momo": "_momo_signals.html"}.get(PROFILE, "_rule_signals.html"))   # 欄だけのHTML（web_report.py もこれを読み込む）
INDEX_HTML = os.path.join("docs", "index.html")
_MK = {"short": "SHORT", "momo": "MOMO"}.get(PROFILE, "RULE")
SIG_START, SIG_END = ((f"<!--{_MK}_SIGNALS_START-->", f"<!--{_MK}_SIGNALS_END-->") if PROFILE != "main"
                      else ("<!--RULE_SIGNALS_START-->", "<!--RULE_SIGNALS_END-->"))
# 2026-12-01 担当1：トップの欄の下書き。毎時のルール探索が作っておき、朝8時・16時の top_page.yml はこれを貼るだけにする
# （top_page.yml で5年分の特徴量を作り直すと、メモリ16GBの限界近く（山 約12GB）で runner が止まるため）
TOP_STAGE = os.path.join(RDIR, "top_block.html")


def _code4(c):
    c = str(c)
    return c[:4] if len(c) == 5 and c.endswith("0") else c


def overseas_panel(compact=False):
    """海外市場（FRED・財務省。PCで取った保存版 macro_snapshot.csv でも補う）の直近の値と前日比。情報として出すだけ"""
    from html import escape
    try:
        import macro
        m = macro.load()
    except Exception as e:
        return f"<div class='stat'>海外市場のデータを読めませんでした（{escape(str(e))[:80]}）。</div>", []
    if m is None or len(m) == 0:
        return "<div class='stat'>海外市場のデータがありません。</div>", []
    items = [("sp500", "S&P500", "pct"), ("nasdaq", "NASDAQ", "pct"), ("vix", "VIX（米国株の不安指数）", "lvl"),
             ("usdjpy", "ドル円", "pct"), ("us10y", "米10年金利", "bp"), ("wti", "原油(WTI)", "pct")]
    cells, warn = [], []
    for col, name, kind in items:
        if col not in m.columns:
            continue
        s = m[col].dropna()
        if len(s) < 2:
            continue
        v, p, d = float(s.iloc[-1]), float(s.iloc[-2]), s.index[-1]
        if kind == "pct":
            ch = v / p - 1
            chs = f"{ch*100:+.1f}%"
        elif kind == "bp":
            ch = v - p
            chs = f"{ch*100:+.0f}bp"
        else:
            ch = v - p
            chs = f"{ch:+.1f}"
        cls = "up" if ch > 0 else ("dn" if ch < 0 else "")
        cells.append((f"<div class='mk-row' style='grid-template-columns:1fr auto 4.6em'><span>{escape(name)}"
                       f"<span class='mk-note' style='margin:0'> {pd.Timestamp(d).strftime('%m/%d')}</span></span>"
                       f"<span>{v:,.2f}</span><span class='r {cls}'>{chs}</span></div>") if compact else
                     f"<td>{escape(name)}</td><td>{v:,.2f}</td><td class='{cls}'>{chs}</td><td>{pd.Timestamp(d).date()}</td>")
        if col in ("sp500", "nasdaq") and ch <= -0.02:
            warn.append(f"{name}が前日比{chs}と大きく下げています")
        if col == "vix" and (v >= 25 or ch >= 3):
            warn.append(f"VIXが{v:.1f}（前日比{chs}）と高く、海外の不安が強い状態です")
        if col == "usdjpy" and abs(ch) >= 0.01:
            warn.append(f"ドル円が前日比{chs}と大きく動いています")
    if compact:
        return "".join(cells), warn
    html = ("<div class='tablewrap'><table><thead><tr><th>海外市場</th><th>直近の値</th><th>前日比</th><th>日付(現地)</th></tr></thead>"
            f"<tbody>{''.join('<tr>'+c+'</tr>' for c in cells)}</tbody></table></div>")
    return html, warn


def _chart(q, code, close):
    try:
        from web_report import _candles_svg
        d = q.loc[q["code"] == code, ["date", "open", "high", "low", "close"] +
                  (["volume"] if "volume" in q.columns else [])]
        return _candles_svg(d, buy=close, tp=close * (1 + TP), sl=None, months=6)
    except Exception as e:
        return f"<div class='chart-none'>チャートを作れませんでした（{e}）</div>"


PICKS_START, PICKS_END = ((f"<!--{_MK}_PICKS_START-->", f"<!--{_MK}_PICKS_END-->") if PROFILE != "main"
                          else ("<!--RULE_PICKS_START-->", "<!--RULE_PICKS_END-->"))
MARKET_START, MARKET_END = "<!--MARKET_START-->", "<!--MARKET_END-->"
LAB_COLOR = {"short": "#7C3AED", "momo": "#0F766E"}.get(PROFILE, "#2563EB")   # 白文字とのコントラスト 5:1 以上
GOAL = (f"{HOLD}営業日（約{PERIOD}）以内に{TPT}を狙う・-{SL * 100:g}%で損切り" if SL
        else f"{HOLD}営業日（約{PERIOD}）以内に{TPT}を狙う・届かなければ{HOLD}営業日目に売る")

# 2026-12-15 利用者「今日の候補の見せ方を UI/UX Pro Max の観点で刷新。まず今日のおすすめ＋チャートを1つずつセットで、そのあと市場の状況」
TOP_CSS = """<style>
.pk-sec{margin:14px 0 26px}
.pk-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin:6px 0 10px}
.pk-lab{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border-radius:999px;font-weight:800;font-size:.9rem;color:#fff;background:var(--lab)}
.pk-goal{color:var(--muted);font-size:.9rem}
.pk-live{background:var(--surface-2);border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:.88rem;margin:0 0 12px;font-variant-numeric:tabular-nums}
.pk-live b.neg{color:var(--neg)} .pk-live b.pos{color:var(--pos)}
.pk-grid{display:grid;gap:14px;grid-template-columns:1fr}
@media (min-width:980px){.pk-grid{grid-template-columns:repeat(3,minmax(0,1fr))}}
.pk-card{background:var(--surface);border:1px solid var(--border);border-top:4px solid var(--lab);border-radius:var(--radius);box-shadow:var(--shadow);padding:14px 14px 12px;min-width:0}
.pk-top{display:flex;gap:10px;align-items:flex-start}
.pk-rank{flex:none;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:800;background:var(--lab);color:#fff;font-size:.95rem}
.pk-name{font-size:1.12rem;font-weight:800;line-height:1.3;word-break:break-word}
.pk-meta{color:var(--muted);font-size:.84rem}
.pk-kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:12px 0 10px}
.pk-kpi{background:var(--surface-2);border-radius:10px;padding:7px 9px;min-width:0}
.pk-kpi .l{display:block;font-size:.72rem;color:var(--muted);line-height:1.3}
.pk-kpi .v{display:block;font-size:1.02rem;font-weight:800;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pk-kpi.tp .v{color:var(--pos)} .pk-kpi.sl .v{color:var(--neg)} .pk-kpi.hl{background:var(--primary-soft)}
.pk-chart{border-radius:10px;overflow:hidden;background:var(--chart-bg)}
.pk-chart svg{width:100%;height:auto;display:block}
.pk-why{margin-top:10px;font-size:.88rem;line-height:1.6}
.pk-chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.pk-chip{background:var(--surface-2);border:1px solid var(--border);border-radius:999px;padding:2px 10px;font-size:.78rem;color:var(--text)}
.pk-risk{margin-top:8px;font-size:.8rem;color:var(--muted)}
.pk-empty{background:var(--surface);border:1px dashed var(--border);border-radius:var(--radius);padding:16px;color:var(--text)}
.mk-grid{display:grid;gap:14px;grid-template-columns:1fr}
@media (min-width:900px){.mk-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.mk-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:14px;box-shadow:var(--shadow);min-width:0}
.mk-card h3{margin:0 0 8px;font-size:1rem}
.mk-big{font-size:1.6rem;font-weight:800;font-variant-numeric:tabular-nums}
.mk-tag{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.8rem;font-weight:700;margin-left:6px;vertical-align:middle}
.mk-tag.bad{background:var(--neg-soft);color:var(--neg)} .mk-tag.mid{background:var(--warn-soft);color:var(--warn)} .mk-tag.good{background:var(--pos-soft);color:var(--pos)}
.mk-row{display:grid;grid-template-columns:7.5em 1fr 4.2em;gap:8px;align-items:center;font-size:.86rem;margin:3px 0;font-variant-numeric:tabular-nums}
.mk-bar{height:10px;border-radius:5px;background:var(--surface-2);position:relative;overflow:hidden}
.mk-bar i{position:absolute;top:0;bottom:0;border-radius:5px}
.mk-row .r{text-align:right}
.mk-note{font-size:.8rem;color:var(--muted);margin-top:8px}
.mk-wide{grid-column:1/-1}.mk-sc{margin:4px 0 2px;padding-left:1.1em}.mk-sc li{font-size:.86rem;margin:3px 0}.mk-view{background:var(--surface-2);border-radius:8px;padding:8px 10px;margin:8px 0;font-size:.9rem;line-height:1.7}.mk-sum h4{margin:14px 0 4px;font-size:.95rem}.mk-sum ul{margin:0;padding-left:1.2em}.mk-sum li{margin:5px 0;line-height:1.7;font-size:.92rem}.mk-src{font-size:.78rem;white-space:nowrap}.mk-mid{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--border)}.mk-sub{color:var(--muted);font-size:.78rem}
details.more{margin:10px 0 0} details.more>summary{cursor:pointer;min-height:44px;display:flex;align-items:center;font-weight:700;color:var(--primary)}
@media (prefers-reduced-motion:no-preference){.pk-card{transition:border-color .2s}.pk-card:hover{border-color:var(--lab)}}
</style>"""


def _live_line(live):
    """実戦成績の1行（サイト・メール共通の文）"""
    if not live or not live.get("rows"):
        return ""
    s = f"実戦の成績（{live['since']}〜の推奨）："
    if live.get("closed"):
        s += f"結果が出た {live['closed']}件のうち勝ち {live['wins']}件（{pct(live['win'])}）・1回あたり平均 {live['pnl'] * 100:+.1f}%"
    else:
        s += "まだ結果の出た推奨はありません"
    if live.get("open"):
        s += f"／保有期間中 {live['open']}件（いまの平均 {live['open_pnl'] * 100:+.1f}%）"
    return s


def picks_html(picks, live, q, last_date):
    """今日のおすすめ（この研究の最大3銘柄）。1銘柄ずつ「数字＋チャート＋理由」をセットで見せる"""
    from html import escape
    names = _listed_names()
    cards = []
    for i, (r, row) in enumerate(picks, 1):
        code = str(row["code"]); close = float(row["close"])
        name = names.get(code, "") or _code4(code)
        conds = [fmt_cond(*c) for c in r["conds"]]
        vol = row.get("vol20")
        kp = [("終値", f"{close:,.0f}円", ""),
              (f"利確 {TPT}", f"{close * (1 + TP):,.0f}円", "tp"),
              ((f"損切り -{SL * 100:g}%", f"{close * (1 - SL):,.0f}円", "sl") if SL else (f"期限", f"{HOLD}営業日", "")),
              ("過去の平均損益", f"{r['pnl'] * 100:+.1f}%", "hl"),
              ("過去の勝率", f"{pct(r['win'])}", ""),
              ("取引数（5年）", f"{int(r['n'])}回", "")]
        kpis = "".join(f"<div class='pk-kpi {c}'><span class='l'>{escape(l)}</span><span class='v'>{escape(v)}</span></div>" for l, v, c in kp)
        d = q.loc[q["code"] == row["code"], ["date", "open", "high", "low", "close"] + (["volume"] if "volume" in q.columns else [])]
        try:
            from web_report import _candles_svg
            chart = _candles_svg(d, buy=close, tp=close * (1 + TP), sl=(close * (1 - SL) if SL else None), months=3)
        except Exception as e:
            chart = f"<div class='chart-none'>チャートを作れませんでした（{escape(str(e))[:60]}）</div>"
        chips = "".join(f"<span class='pk-chip'>{escape(c)}</span>" for c in conds[:4])
        more = (f"<details class='more'><summary>ほかの条件 {len(conds) - 4}個</summary><div class='pk-chips'>" +
                "".join(f"<span class='pk-chip'>{escape(c)}</span>" for c in conds[4:]) + "</div></details>") if len(conds) > 4 else ""
        risk = (f"値動きの大きさ（20日ボラ）{vol * 100:.1f}%/日" if vol == vol and vol is not None else "") + \
               f"・前日比 {pct(row.get('ret1'))}・20日間 {pct(row.get('ret20'))}"
        cards.append(
            "<article class='pk-card'>"
            f"<div class='pk-top'><div class='pk-rank' aria-label='{i}位'>{i}</div><div>"
            f"<div class='pk-name'>{escape(name)}</div>"
            f"<div class='pk-meta'>{escape(_code4(code))}・{escape(str(row['sector']))}</div></div></div>"
            f"<div class='pk-kpis'>{kpis}</div>"
            f"<div class='pk-chart'>{chart}</div>"
            f"<div class='pk-why'><b>選んだ理由</b>：過去5年、同じ条件の日に翌朝の始値で買うと {int(r['n'])}回中 {pct(r['win'])} が{TPT}に届き、"
            f"1回あたりの平均損益は {r['pnl'] * 100:+.1f}%。<div class='pk-chips'>{chips}</div>{more}</div>"
            f"<div class='pk-risk'>{escape(risk)}</div></article>")
    body = (f"<div class='pk-grid'>{''.join(cards)}</div>" if cards else
            "<div class='pk-empty'><b>今日は見送り</b>：過去の平均損益が十分で、値動きが荒すぎない銘柄がありませんでした。"
            "無理に買わないのも作戦です。</div>")
    ll = _live_line(live)
    return (f"{PICKS_START}\n" + (TOP_CSS if PROFILE == "main" else "") +
            f"<section class='pk-sec' style='--lab:{LAB_COLOR}'>"
            + (f"<h2>今日のおすすめ（データ日 {last_date.date()}）</h2>" if PROFILE == "main" else "") +
            f"<div class='pk-head'><span class='pk-lab'>{escape(LAB)}</span><span class='pk-goal'>{escape(GOAL)}</span></div>"
            + (f"<div class='pk-live'>{escape(ll)}</div>" if ll else "") + body +
            "<div class='note'>過去の平均損益の高い順に最大3銘柄（研究①②を合わせて同じ業種は2銘柄まで）。値動きが荒すぎる銘柄・保有期間中に推奨済みの銘柄は除いています。"
            "過去の統計で、実際の成績は表示より下がることがあります。投資助言ではありません。</div>"
            f"</section>\n{PICKS_END}")


MARKET_NOTE = os.path.join("rules", "market_note.json")   # ニュースの背景（研究担当がニュースを調べて書く。7日を過ぎたら出さない）
_ASSETS = [("stock", "日本株（TOPIX）", ["1306", "13060"]), ("gold", "金", ["1540", "15400"]),
           ("jbond", "日本の債券", ["2510", "25100"]), ("fbond", "海外の債券", ["2511", "25110"]),
           ("reit", "不動産（J-REIT）", ["1343", "13430"]), ("oil", "原油", ["1671", "16710"]),
           ("copper", "銅（景気の目安）", ["1693", "16930"])]
_DEF_SEC = ("医薬品", "食料品", "電気・ガス", "情報・通信", "陸運", "小売", "サービス")
_CYC_SEC = ("銀行", "証券", "保険", "鉱業", "非鉄", "鉄鋼", "石油", "海運", "電気機器", "機械", "輸送用", "化学", "卸売", "その他金融")


def _mk_metrics(q, last_date):
    """市場の状況の数字（カードとまとめの両方で使う）。取れないものは入れない"""
    mx = {}
    try:
        s = q.groupby("date")["mkt_above25"].first().sort_index().dropna()
        mx["br"] = float(s.iloc[-1])
        mx["br5"] = float(s.iloc[-6]) if len(s) > 5 else None
    except Exception:
        pass
    try:
        tt = q[q["date"] == last_date].dropna(subset=["ret20", "tv20"])
        tt = tt[tt["sector"] != "不明"]
        tt = tt.assign(sector=tt["sector"].astype(str).str.replace("･", "・"))   # 業種名に半角の中黒が混ざる（電気･ガス業など）
        mx["sec"] = tt.groupby("sector").apply(lambda x: np.average(x["ret20"], weights=x["tv20"]), include_groups=False).sort_values()
    except Exception as e:
        print("業種の流れの計算に失敗:", e)
    try:
        if "mkt_mg_chg4" in q.columns:
            mx["mg"] = float(q.groupby("date")["mkt_mg_chg4"].first().sort_index().dropna().iloc[-1])
    except Exception:
        pass
    try:
        w = investor_weekly()
        if w is not None and len(w) > 10:
            mx["inv"] = w
    except Exception as e:
        print("投資家の売買の読み込みに失敗:", e)
    try:
        mx["sens"] = _event_sens(q)
    except Exception as e:
        print("金利・円と業種の関係の計算に失敗:", e)
    for k, nm, codes in _ASSETS:
        try:
            e = _etf(q, codes)
            c = e["close"].dropna().sort_index()
            c = c[c.index <= last_date]
            if len(c) >= 22:
                mx["a_" + k] = (nm, float(c.iloc[-1] / c.iloc[-21] - 1), float(c.iloc[-1] / c.iloc[-6] - 1))
        except Exception:
            pass
    try:
        import macro
        m = macro.load()
        m = m[m.index <= last_date]
        for k in ("jgb10y", "jgb2y", "us10y", "usdjpy", "vix"):
            if k in m.columns:
                s = m[k].dropna()
                if len(s) >= 21:
                    mx[k] = (float(s.iloc[-1]), float(s.iloc[-21]), s.index[-1])
    except Exception as e:
        print("金利・為替の読み込みに失敗:", e)
    return mx


def _mk_story(mx):
    """数字から『いま起きていること・研究のルールにとっての意味・これからの注目点』を作る（決まった規則で機械的に）"""
    now, mean, watch = [], [], []
    a = lambda k: mx.get("a_" + k)
    st, gd, jb, rt, cu, oil = a("stock"), a("gold"), a("jbond"), a("reit"), a("copper"), a("oil")
    p = lambda v: f"{v * 100:+.1f}%"
    # 1) 株と安全資産（金・債券）
    if st:
        safe = [f"{x[0]}（{p(x[1])}）" for x in (gd, jb) if x and x[1] > 0.005]
        if st[1] <= -0.02 and safe:
            now.append(f"<b>リスク回避</b>：日本株が20日で{p(st[1])}下がる一方、{'・'.join(safe)}が上がっています。株から『値下がりしにくい資産』へお金が移る動きです。"
                       + (f"ただし金も{p(gd[1])}と下がっており、安全な資産の中でも債券が選ばれています。" if gd and gd[1] <= -0.02 else ""))
        elif st[1] <= -0.02:
            now.append(f"<b>株が売られている</b>：日本株は20日で{p(st[1])}。金や債券にもお金は向かっておらず、現金に戻している動きです。")
        elif st[1] >= 0.02 and gd and gd[1] < 0:
            now.append(f"<b>リスクを取る動き</b>：日本株が20日で{p(st[1])}上がり、金は{p(gd[1])}。安全資産から株へお金が移っています。")
        elif st[1] >= 0.02 and gd and gd[1] > 0.02:
            now.append(f"<b>お金がだぶついている</b>：日本株（{p(st[1])}）も金（{p(gd[1])}）も上昇。物価高やお金の価値の目減りに備えて、モノや株にお金が向かう動きです。")
        else:
            now.append(f"<b>株は方向感が乏しい</b>：日本株は20日で{p(st[1])}（5日で{p(st[2])}）。")
    # 2) 金利と業種（銀行・不動産）
    sec = mx.get("sec")
    bank = None
    if sec is not None:
        b_ = [v for k, v in sec.items() if "銀行" in k]
        bank = b_[0] if b_ else None
    j10 = mx.get("jgb10y")
    if j10:
        d = (j10[0] - j10[1]) * 100
        if d <= -5:
            now.append(f"<b>日本の長期金利が低下</b>：10年国債の利回りが{j10[1]:.2f}%→{j10[0]:.2f}%（{d:+.0f}bp）。金利が下がると銀行の貸出のもうけ（利ざや）が減ると見られ、"
                       + (f"銀行業は20日で{p(bank)}と売られています。" if bank is not None else "銀行株が売られやすくなります。")
                       + (f"金利の低下は不動産（J-REIT {p(rt[1])}）には追い風です。" if rt else ""))
        elif d >= 5:
            now.append(f"<b>日本の長期金利が上昇</b>：10年国債の利回りが{j10[1]:.2f}%→{j10[0]:.2f}%（{d:+.0f}bp）。日銀の利上げを見込む動きで、銀行には追い風"
                       + (f"（銀行業 {p(bank)}）" if bank is not None else "") + "、借入の多い不動産"
                       + (f"（J-REIT {p(rt[1])}）" if rt else "") + "や成長株には逆風です。")
        else:
            now.append(f"<b>日本の長期金利は横ばい</b>：10年国債の利回りは{j10[0]:.2f}%（20日で{d:+.0f}bp）。")
    # 3) 業種の入れ替わり
    if sec is not None and len(sec) >= 10:
        top, bot = list(sec.tail(5)[::-1].index), list(sec.head(5).index)
        tdef = [k for k in top if any(x in k for x in _DEF_SEC)]
        tcyc = [k for k in top if any(x in k for x in _CYC_SEC)]
        bcyc = [k for k in bot if any(x in k for x in _CYC_SEC)]
        bdef = [k for k in bot if any(x in k for x in _DEF_SEC)]
        if len(tdef) >= 2 and len(bcyc) >= 2:
            now.append(f"<b>守りの業種へ</b>：景気に左右されにくい業種（{'・'.join(tdef[:3])}）が買われ、景気や金利に敏感な業種（{'・'.join(bcyc[:3])}）が売られています。先行きの不安に備える動きです。")
        elif len(tcyc) >= 2 and len(bdef) >= 2:
            now.append(f"<b>攻めの業種へ</b>：景気に敏感な業種（{'・'.join(tcyc[:3])}）が買われ、守りの業種（{'・'.join(bdef[:3])}）が売られています。景気回復を見込む動きです。")
        else:
            now.append(f"<b>業種</b>：買われているのは{'・'.join(top[:3])}、売られているのは{'・'.join(bot[:3])}です。")
    if cu and abs(cu[1]) >= 0.03:
        now.append(f"<b>銅</b>（世界の工場や建設で使われ、景気の先行きを映す）が20日で{p(cu[1])}。" +
                   ("世界景気への不安と同じ向きです。" if cu[1] < 0 else "世界景気に強気の見方です。"))
    if oil and abs(oil[1]) >= 0.08:
        now.append(f"<b>原油</b>が20日で{p(oil[1])}。" + ("石油・資源株やインフレには上向きの力です。" if oil[1] > 0 else "石油・資源株には逆風、物価の落ち着きには追い風です。"))
    # 4) 為替・海外
    fx = mx.get("usdjpy")
    if fx:
        c = fx[0] / fx[1] - 1
        if c >= 0.02:
            now.append(f"<b>円安が進む</b>：ドル円 {fx[1]:.0f}円→{fx[0]:.0f}円（{p(c)}）。輸出企業の利益に追い風、輸入する企業にはコスト高です。")
        elif c <= -0.02:
            now.append(f"<b>円高が進む</b>：ドル円 {fx[1]:.0f}円→{fx[0]:.0f}円（{p(c)}）。輸出企業（自動車・電機など）には逆風です。")
        else:
            now.append(f"<b>為替</b>：ドル円は{fx[0]:.0f}円前後（20日で{p(c)}）で大きな変化はありません。")
    vx, us = mx.get("vix"), mx.get("us10y")
    if vx:
        lv = "高く、米国株の先行きへの不安が強い" if vx[0] >= 25 else ("やや高い" if vx[0] >= 20 else "落ち着いている")
        now.append(f"<b>米国の不安指数VIX</b>は{vx[0]:.1f}（20日前 {vx[1]:.1f}）で{lv}状態です。"
                   + (f"米10年金利は{us[0]:.2f}%（20日で{(us[0] - us[1]) * 100:+.0f}bp）。" if us else ""))
    # 5) 需給（投資家・信用）
    w = mx.get("inv")
    if w is not None:
        last = w.iloc[-1]
        def rk(k):
            v = float(last[f"{k}_net4"]); return v, float((w[f"{k}_net4"].dropna() < v).mean())
        fv, fr = rk("frgn"); tv_, tr = rk("trst"); iv, ir = rk("ind")
        txt = (f"<b>投資家</b>：海外投資家は4週で{'買い越し' if fv > 0 else '売り越し'}（{fv * 100:+.2f}%"
               + ("・過去で下位1割の売り" if fr <= 0.1 else ("・過去で上位1割の買い" if fr >= 0.9 else "")) + "）。")
        if fv < 0:
            txt += "日本株の売買の大半を占める海外勢が売っている間は、大型株が上がりにくくなります。"
        if tv_ > 0 and tr >= 0.8:
            txt += f"一方、信託銀行（年金など）は買い越し（{tv_ * 100:+.2f}%）で、下がったところを買い支えています。"
        if iv > 0 and fv < 0:
            txt += "個人は買い越しで、海外勢の売りを個人が受け止める形です。"
        now.append(txt)
    mg = mx.get("mg")
    if mg is not None and mg >= 0.05:
        now.append(f"<b>信用買い残</b>が4週で{p(mg)}と急増。借りたお金で買った人が多く、下げたときに売りが重なりやすい状態です。")
    # 研究のルールにとっての意味
    br, br5 = mx.get("br"), mx.get("br5")
    weak = (br is not None and br < 0.35) or (vx and vx[0] >= 25) or (st and st[1] <= -0.05)
    strong = br is not None and br > 0.65 and st and st[1] > 0.02
    if br is not None:
        trend = "" if br5 is None else ("（5日前より改善）" if br > br5 + 0.03 else ("（5日前より悪化）" if br < br5 - 0.03 else "（5日前とほぼ同じ）"))
        mean.append(f"上昇トレンドにある銘柄は全体の{br * 100:.0f}%{trend}。")
    if weak:
        mean.append("<b>押し目買い（研究①②）</b>の条件に当てはまる銘柄が増えやすい局面です。過去5年は急落のあとに戻る形で勝ってきましたが、下げが続くと損切りが重なるので、同じ業種に偏らないことが大事です（今日のおすすめは研究①②③を合わせて同じ業種2銘柄まで）。"
                    "<b>上昇の勢い（研究③）</b>は、高値を更新した銘柄が崩れやすい局面です。")
    elif strong:
        mean.append("<b>上昇の勢い（研究③）</b>が効きやすい局面です。押し目買い（研究①②）は当てはまる銘柄が少なくなります。")
    else:
        mean.append("方向感がない局面です。研究①②③とも、過去の平均損益が高く、値動きが荒すぎない銘柄だけに絞っています（今日のおすすめはこの条件で選んでいます）。")
    if sec is not None and len(sec) >= 10:
        bot = list(sec.head(3).index)
        mean.append(f"売られている業種（{'・'.join(bot)}）の銘柄は押し目買いの候補に出やすい一方、売られた理由（上の金利・景気の動き）が続く間は戻りが遅いことがあります。おすすめの銘柄の業種と、上の『いま起きていること』を見比べてください。")
    # これからの注目点
    if w is not None:
        watch.append("海外投資家の売買（JPXが毎週木曜ごろ公表）：売り越しが止まって買い越しに変われば、大型株が戻りやすくなる合図です。")
    if vx and vx[0] >= 20:
        watch.append(f"VIX（いま{vx[0]:.1f}）が20を下回るか：海外の不安が和らぐ合図です。")
    if j10:
        watch.append(f"日本の長期金利（いま{j10[0]:.2f}%）の向き：上がれば銀行に追い風・不動産に逆風、下がればその逆です。")
    if fx:
        watch.append(f"ドル円（いま{fx[0]:.0f}円）：大きく円高に振れると輸出株が売られやすくなります。")
    return now, mean, watch


def _market_note(last_date):
    """研究担当がニュースを調べて書いた背景（rules/market_note.json）。7日を過ぎた古いものは出さない"""
    from html import escape
    n = _read_part(MARKET_NOTE)
    if not n:
        return ""
    try:
        if (pd.Timestamp(last_date) - pd.Timestamp(n["date"])).days > 7:
            return ""
    except Exception:
        return ""
    def src(item):
        return "".join(f" <a class='mk-src' href='{escape(u, quote=True)}' target='_blank' rel='noopener'>{escape(t)}</a>"
                       for t, u in item.get("src", []) if str(u).startswith("https://"))
    items = "".join(f"<li>{escape(i['text'])}{src(i)}</li>" for i in n.get("items", []))
    watch = "".join(f"<li>{escape(x)}</li>" for x in n.get("watch", []))
    return (f"<h4>ニュースの背景（{escape(str(n['date']))}・研究担当がニュースを調べてまとめたもの）</h4><ul>{items}</ul>"
            + (f"<h4>予定されている出来事</h4><ul>{watch}</ul>" if watch and not n.get("events") else ""))


_SENS_SEC = ("銀行業", "保険業", "証券・商品先物取引業", "不動産業", "電気・ガス業", "輸送用機器", "電気機器", "精密機器", "情報・通信業", "医薬品", "小売業")


def _event_sens(q):
    """長期金利・円が動いた週に、業種がどう動いたか（過去データの平均）。今後のイベントで金利・為替が動いたときの目安"""
    import macro
    m = macro.load()
    d = q.dropna(subset=["ret1", "tv20"])
    d = d.assign(sector=d["sector"].astype(str).str.replace("･", "・"))
    d = d[(d["tv20"] >= 5e8) & d["ret1"].between(-0.5, 0.5)]
    d = d.assign(_w=d["tv20"], _x=d["ret1"] * d["tv20"])
    allr = d.groupby("date")[["_x", "_w"]].sum()
    allr = (allr["_x"] / allr["_w"]).rename("市場全体")
    g = d[d["sector"].isin(_SENS_SEC)].groupby(["date", "sector"])[["_x", "_w"]].sum()
    sec = (g["_x"] / g["_w"]).unstack()
    daily = pd.concat([allr, sec], axis=1).sort_index()
    wk = np.log1p(daily).resample("W-FRI").sum(min_count=3)
    wk = np.expm1(wk)
    out = {}
    for k, thr, kind in (("jgb10y", 0.05, "lvl"), ("usdjpy", 0.01, "pct")):
        if m is None or k not in m.columns:
            continue
        s = m[k].dropna()
        s = s.resample("W-FRI").last()
        ch = (s.diff() if kind == "lvl" else s.pct_change())
        if k == "usdjpy":   # 米国の値は現地日付。東京の週とずれる分は小さいので同じ週として扱う
            pass
        j = wk.join(ch.rename("_c"), how="inner").dropna(subset=["_c"])
        up, dn = j[j["_c"] >= thr], j[j["_c"] <= -thr]
        out[k] = {"up": up.drop(columns="_c").mean(), "dn": dn.drop(columns="_c").mean(),
                  "nu": len(up), "nd": len(dn), "since": j.index.min()}
    return out


def _sens_table(sv):
    """金利・円が動いた週の業種の動き（市場全体との差）の表"""
    from html import escape
    r, f = sv.get("jgb10y"), sv.get("usdjpy")
    if not r and not f:
        return ""
    cols = [(x, k) for x, k in ((r, "up"), (r, "dn"), (f, "up"), (f, "dn")) if x]
    hd = [h for x, h in ((r, "金利↑"), (r, "金利↓"), (f, "円安"), (f, "円高")) if x]
    def cell(v):
        if v is None or not np.isfinite(v):
            return "<span class='r mk-sub'>-</span>"
        return f"<span class='r {('up' if v > 0 else 'dn')}'>{v * 100:+.1f}</span>"
    gt = "grid-template-columns:7.2em" + " 1fr" * len(hd)
    rows = [f"<div class='mk-row mk-sub' style='{gt}'><span></span>" + "".join(f"<span class='r'>{h}</span>" for h in hd) + "</div>"]
    names = ["市場全体"] + [s for s in _SENS_SEC if any(s in x["up"].index for x, _ in cols)]
    for nm in names:
        vals = []
        for x, k in cols:
            v = x[k].get(nm, np.nan)
            vals.append(v if nm == "市場全体" else v - x[k].get("市場全体", np.nan))
        rows.append(f"<div class='mk-row' style='{gt}'><span>{escape(nm if nm == '市場全体' else nm.replace('、商品先物取引業', ''))}</span>" + "".join(cell(v) for v in vals) + "</div>")
    n = []
    if r:
        n.append(f"長期金利が1週間で0.05%以上上がった週 {r['nu']}回・下がった週 {r['nd']}回")
    if f:
        n.append(f"ドル円が1%以上円安になった週 {f['nu']}回・円高になった週 {f['nd']}回")
    since = min(x["since"] for x in (r, f) if x)
    return ("".join(rows) + f"<div class='mk-note'>単位は%。市場全体はその週の平均の騰落率、各業種は市場全体との差（＋なら市場より強い）。"
            f"{pd.Timestamp(since).date()}以降の、{'・'.join(n)}の平均。売買代金5億円以上の銘柄。</div>")


def _sens_line(sv, k, side):
    """その動きが起きた週に強かった・弱かった業種（市場全体との差）"""
    x = sv.get(k)
    if not x or not (x["nu"] if side == "up" else x["nd"]):
        return ""
    s = x[side]
    base = s.get("市場全体", np.nan)
    ex = (s.drop("市場全体", errors="ignore") - base).dropna().sort_values()
    if not len(ex):
        return ""
    nm = lambda i: i.replace("・商品先物取引業", "")
    cnt = x["nu"] if side == "up" else x["nd"]
    best = "・".join(f"{nm(i)}（{v * 100:+.1f}%）" for i, v in ex[ex > 0].tail(2)[::-1].items())
    worst = "・".join(f"{nm(i)}（{v * 100:+.1f}%）" for i, v in ex[ex < 0].head(2).items())
    return (f"<span class='mk-sub'>〔過去データ：同じような週（{cnt}回）の平均は市場全体{base * 100:+.1f}%"
            + (f"、市場より強かったのは{best}" if best else "") + (f"、弱かったのは{worst}" if worst else "")
            + ("。回数が少ないので目安程度" if cnt < 15 else "") + "〕</span>")


def _outlook_html(mx, last_date):
    """今後1週間の予定と予想：研究担当が調べた予定（rules/market_note.json の events）＋過去データでの動きの目安"""
    from html import escape
    n = _read_part(MARKET_NOTE) or {}
    try:
        fresh = (pd.Timestamp(last_date) - pd.Timestamp(n.get("date"))).days <= 7
    except Exception:
        fresh = False
    sv = mx.get("sens") or {}
    ev = []
    if fresh:
        for e in n.get("events", []):
            try:
                if pd.Timestamp(e["date"]) < pd.Timestamp(last_date) or pd.Timestamp(e["date"]) > pd.Timestamp(last_date) + pd.Timedelta(days=9):
                    continue
            except Exception:
                continue
            src = "".join(f" <a class='mk-src' href='{escape(u, quote=True)}' target='_blank' rel='noopener'>{escape(t)}</a>"
                          for t, u in e.get("src", []) if str(u).startswith("https://"))
            sc = []
            for s_ in e.get("scenarios", []):
                k, side = s_.get("data", ["", ""])
                sc.append(f"<li><b>{escape(s_.get('if', ''))}</b>：{escape(s_.get('then', ''))}{_sens_line(sv, k, side) if k else ''}</li>")
            wd = "月火水木金土日"[pd.Timestamp(e["date"]).weekday()]
            ev.append(f"<li><b>{pd.Timestamp(e['date']):%m/%d}（{wd}）{escape(e.get('time', ''))} {escape(e['name'])}</b>"
                      f"<div>{escape(e.get('expect', ''))}{src}</div>" + (f"<ul class='mk-sc'>{''.join(sc)}</ul>" if sc else "") + "</li>")
    out = ""
    if ev:
        out += (f"<h4>今後1週間の予定と予想</h4><ul>{''.join(ev)}</ul>"
                + (f"<div class='mk-view'><b>1週間の見立て</b>：{escape(n['view'])}</div>" if n.get("view") else ""))
    tb = _sens_table(sv) if sv else ""
    if tb:
        out += ("<details class='more'><summary>金利・円が動いた週に、業種はどう動いたか（過去データ）</summary>" + tb + "</details>")
    return out


def market_html(q, last_date):
    """市場の状況（研究①の欄だけが作る）：読み方のまとめ・地合い・業種の資金の流れ・株以外の資産・信用買い残・投資家・海外市場"""
    from html import escape
    mx = _mk_metrics(q, last_date)
    cards = []
    try:   # 読み方のまとめ（数字から決まった規則で作る＋研究担当のニュースの背景）
        now, mean, watch = _mk_story(mx)
        cards.append("<div class='mk-card mk-wide mk-sum'><h3>いまの市場の読み方（まとめ）</h3>"
                     "<div class='mk-note' style='margin:0'>下のカードの数字を合わせて読むと、いまの市場はこうなっています（データから自動で作成）。</div>"
                     f"<h4>いま起きていること</h4><ul>{''.join(f'<li>{x}</li>' for x in now)}</ul>"
                     + _market_note(last_date) + _outlook_html(mx, last_date) +
                     f"<h4>研究のルールにとっての意味</h4><ul>{''.join(f'<li>{x}</li>' for x in mean)}</ul>"
                     + (f"<h4>これからの注目点</h4><ul>{''.join(f'<li>{x}</li>' for x in watch)}</ul>" if watch else "") +
                     "<div class='mk-note'>過去のデータから機械的にまとめたもので、先行きを約束するものではありません。投資助言ではありません。</div></div>")
    except Exception as e:
        print("市場のまとめの作成に失敗:", e)
    if mx.get("br") is not None:   # 地合い：25日線より上の銘柄の割合
        v, v5 = mx["br"], mx.get("br5")
        tag = ("bad", "弱い") if v < 0.35 else (("good", "強い") if v > 0.65 else ("mid", "ふつう"))
        cards.append("<div class='mk-card'><h3>地合い（相場全体の強さ）</h3>"
                     f"<div><span class='mk-big'>{v * 100:.0f}%</span><span class='mk-tag {tag[0]}'>{tag[1]}</span></div>"
                     f"<div class='mk-note'>25日移動平均より上にある銘柄の割合"
                     + (f"（5営業日前 {v5 * 100:.0f}%）" if v5 is not None else "") +
                     "。35%未満は売られている銘柄が多い状態、65%超は買われている状態。</div></div>")
    g = mx.get("sec")
    if g is not None and len(g):   # 業種の資金の流れ：売買代金で重みをつけた20日騰落
        top, bot = g.tail(5)[::-1], g.head(5)
        m = max(abs(g.max()), abs(g.min()), 0.01)
        def rows(ser, col):
            return "".join(f"<div class='mk-row'><span>{escape(k)}</span><span class='mk-bar'><i style='left:0;width:{abs(v) / m * 100:.0f}%;background:{col}'></i></span>"
                           f"<span class='r'>{v * 100:+.1f}%</span></div>" for k, v in ser.items())
        cards.append("<div class='mk-card'><h3>業種の資金の流れ（20日間）</h3>"
                     "<div class='mk-note' style='margin:0 0 4px'>買われている業種</div>" + rows(top, "var(--pos)") +
                     "<div class='mk-note' style='margin:8px 0 4px'>売られている業種</div>" + rows(bot, "var(--neg)") +
                     "<div class='mk-note'>売買代金の大きい銘柄ほど重く数えた騰落率。</div></div>")
    av = [mx["a_" + k] for k, _, _ in _ASSETS if ("a_" + k) in mx]
    if av:   # 株以外の資産の流れ（東証のETFの値動き＝その資産にお金が入っているか出ているか）
        m = max(max(abs(x[1]) for x in av), 0.01)
        def arow(nm, v20, v5):
            w_ = max(3, min(50, abs(v20) / m * 50))
            col = "var(--pos)" if v20 > 0 else "var(--neg)"
            left = 50 if v20 >= 0 else 50 - w_
            return (f"<div class='mk-row' style='grid-template-columns:8.6em 1fr 4.2em 3.9em'><span>{escape(nm)}</span>"
                    f"<span class='mk-bar'><i style='left:{left:.0f}%;width:{w_:.0f}%;background:{col}'></i><b class='mk-mid'></b></span>"
                    f"<span class='r'>{v20 * 100:+.1f}%</span><span class='r mk-sub'>{v5 * 100:+.1f}%</span></div>")
        rates = []
        for k, nm in (("jgb10y", "日本10年金利"), ("jgb2y", "日本2年金利"), ("us10y", "米国10年金利")):
            if mx.get(k):
                v, v0, _ = mx[k]
                rates.append(f"<div class='mk-row' style='grid-template-columns:8.6em 1fr 4.2em'><span>{nm}</span><span>{v:.2f}%</span>"
                             f"<span class='r {('up' if v > v0 else 'dn')}'>{(v - v0) * 100:+.0f}bp</span></div>")
        if mx.get("usdjpy"):
            v, v0, _ = mx["usdjpy"]
            rates.append(f"<div class='mk-row' style='grid-template-columns:8.6em 1fr 4.2em'><span>ドル円</span><span>{v:.1f}円</span>"
                         f"<span class='r'>{(v / v0 - 1) * 100:+.1f}%</span></div>")
        cards.append("<div class='mk-card'><h3>株以外の資産の流れ</h3>"
                     "<div class='mk-row mk-sub' style='grid-template-columns:8.6em 1fr 4.2em 3.9em;margin-bottom:2px'><span></span><span></span><span class='r'>20日</span><span class='r'>5日</span></div>"
                     + "".join(arow(*x) for x in av) +
                     ("<div class='mk-note' style='margin:10px 0 4px'>金利・為替（20日間の変化）</div>" + "".join(rates) if rates else "") +
                     "<div class='mk-note'>東証に上場している各資産のETFの値動き（上がっている＝お金が入っている）。"
                     "株が下がって金・債券が上がると『安全な資産へ逃げる』動き、その逆は『リスクを取る』動き。"
                     "債券の値段は金利と逆に動きます（金利が下がると債券は値上がり）。金利は財務省・米FRB公表、1bp＝0.01%。</div></div>")
    if mx.get("mg") is not None:   # 信用買い残（個人投資家の買いの勢い）
        v = mx["mg"]
        cards.append("<div class='mk-card'><h3>信用買い残（個人の買い越しの勢い）</h3>"
                     f"<div><span class='mk-big'>{v * 100:+.1f}%</span><span class='mk-tag {('bad' if v > 0.05 else ('good' if v < 0 else 'mid'))}'>{('急増' if v > 0.05 else ('減少' if v < 0 else '横ばい'))}・4週間</span></div>"
                     "<div class='mk-note'>信用取引で買っている残高の変化（売買代金5億円以上の銘柄の中央値）。"
                     "大きく増えたあとは、下げたときに売りが出やすくなります。</div></div>")
    w = mx.get("inv")
    if w is not None:   # 投資家の売買（投資部門別売買状況・週次）
        try:
            last = w.iloc[-1]
            m = max(abs(float(w[f"{k}_net4"].dropna().quantile(q_))) for k, _, _ in INV_COLS for q_ in (0.05, 0.95)) or 0.01
            rows = []
            for k, _, nm in INV_COLS:
                v = float(last[f"{k}_net4"]); hist = w[f"{k}_net4"].dropna()
                rk = float((hist < v).mean())
                note = "（過去で上位1割の買い）" if rk >= 0.9 else ("（過去で下位1割の売り）" if rk <= 0.1 else "")
                col = "var(--pos)" if v > 0 else "var(--neg)"
                rows.append(f"<div class='mk-row' style='grid-template-columns:9.5em 1fr 4.6em'><span>{escape(nm)}</span>"
                            f"<span class='mk-bar'><i style='left:0;width:{min(100, abs(v) / m * 100):.0f}%;background:{col}'></i></span>"
                            f"<span class='r'>{v * 100:+.2f}%</span></div>"
                            + (f"<div class='mk-note' style='margin:0 0 4px'>{note}</div>" if note else ""))
            cards.append("<div class='mk-card'><h3>投資家の売買（直近4週の買い越し）</h3>" + "".join(rows) +
                         f"<div class='mk-note'>東証プライムの投資部門別売買状況（JPX・週次、{pd.Timestamp(last['EnDate']).date()}までの週、"
                         f"{pd.Timestamp(last['PubDate']).date()}公表）。買い越し額÷売買代金合計。プラス＝買い越し。</div></div>")
        except Exception as e:
            print("投資家の売買の欄の作成に失敗:", e)
    panel, warn = overseas_panel(compact=True)
    cards.append("<div class='mk-card'><h3>海外市場（日本の朝の時点の直近終値）</h3>" + panel +
                 ("<div class='mk-note' style='color:var(--warn)'><b>注意</b>：" + "。".join(escape(w) for w in warn) + "。</div>" if warn else "") +
                 "</div>")
    return (f"{MARKET_START}\n<section class='pk-sec'><h2>市場の状況</h2><div class='mk-grid'>{''.join(cards)}</div></section>\n{MARKET_END}")


def top_signals_html(state, q, last_date, picks=None):
    """トップページの欄：今日のおすすめ（＋研究①は市場の状況）＋詳しい一覧。情報として出すだけ"""
    if picks is None:
        picks = select_picks(state, q, last_date)
    try:
        live = live_record(q)
    except Exception as e:
        print("実戦成績の計算に失敗:", e)
        live = None
    out = [picks_html(picks, live, q, last_date)]
    if PROFILE == "main":
        try:
            out.append(market_html(q, last_date))
        except Exception as e:
            print("市場の状況の作成に失敗:", e)
    out.append(details_html(state, q, last_date))
    return "\n".join(out)


def select_picks(state, q, last_date):
    """今日のおすすめ（メールと同じ）：平均損益の高い順に最大3銘柄・同じ業種は2銘柄まで・保有期間中に推奨済みの銘柄は除く"""
    picks, per = [], {}
    # 2026-12-15：研究①②を合わせても同じ業種は2銘柄まで・同じ銘柄は片方だけ（12/3〜 は両方でフジクラ・ＪＸ金属を重ねて推奨し、集中した）
    ex = set(recent_picks(q, last_date))
    for other in _other_parts():
        if other.get("data_date") != str(last_date.date()):
            continue
        for sec in other.get("sectors", []):
            per[sec] = per.get(sec, 0) + 1
        ex |= {str(c) for c in other.get("codes5", [])}
    for r, row in top_ranked(state, q, last_date, k=30, exclude=ex):
        sec = str(row["sector"])
        if per.get(sec, 0) >= 2:
            continue
        per[sec] = per.get(sec, 0) + 1
        picks.append((r, row))
        if len(picks) >= 3:
            break
    return picks


def details_html(state, q, last_date):
    """採用ルールに直近データ日で当てはまる銘柄・上位10銘柄の詳しい欄（トップページの下の方）"""
    from html import escape
    champ = state["champion"]
    allsig = today_signals(q, champ["conds"], last_date, limit=None)
    names = {}
    try:
        import cache
        lst = cache.load("listed")
        if lst is not None and "company_name" in lst.columns:
            names = dict(zip(lst["code"].astype(str), lst["company_name"].astype(str)))
    except Exception:
        pass
    basewin = state.get("baseline", {}).get("win")
    head = (f"<h2>{LAB} の候補 上位10銘柄（過去の平均損益の高い順・データ日 {last_date.date()}）</h2>"
            f"<div class='card strong'><div class='stat'>研究で調べたルール（5年分で取引数{MIN_N}以上・3期間とも平均損益プラスのもの）の中から、"
            f"各銘柄が当てはまるルールのうち<b>過去の平均損益が最も高いもの</b>を選び、その順に並べています"
            f"（平均損益{pct(PICK_PNL_MIN, 0)}未満のルールと、20日ボラ{PICK_VOL_MAX * 100:g}%超・{PICK_VOL_MIN * 100:g}%未満の銘柄は除外）。"
            f"勝ち＝<b>翌営業日の始値</b>で買い、{HOLD}営業日以内に<b>{TPT}</b>に届くこと（届かなければ{HOLD}営業日目の終値で売る）。"
            + (f"保有中に買値の<b>-{SL * 100:g}%</b>まで下がったら損切り。" if SL else "") +
            f"条件なしの勝率は {pct(basewin)}。海外市場（米国株・VIX・金利・為替・原油）の状態を条件に含むルールも対象です。"
            f"<br>更新 {dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M')}"
            f"（平日の朝8時・16時に自動更新）</div>")
    ranked = []
    try:
        ranked = top_ranked(state, q, last_date)
    except Exception as e:
        print("上位10銘柄の計算に失敗:", e)
    if ranked:
        rows = "".join(
            f"<tr><td>{i}</td><td>{escape(names.get(str(row['code']), ''))}</td><td>{escape(_code4(row['code']))}</td>"
            f"<td>{escape(str(row['sector']))}</td><td data-v='{row['close']}'>{row['close']:,.0f}</td>"
            f"<td data-v='{row['ret1']}'>{pct(row['ret1'])}</td>"
            f"<td data-v='{r['win']}'><b>{pct(r['win'])}</b></td><td data-v='{r['n']}'>{r['n']}</td>"
            f"<td data-v='{r['pnl']}'>{pct(r['pnl'],2)}</td>"
            f"<td style='font-size:0.85em;text-align:left'>{escape('／'.join(fmt_cond(*c) for c in r['conds']))}</td></tr>"
            for i, (r, row) in enumerate(ranked, 1))
        head += "<details class='more'><summary>上位10銘柄の一覧とチャートを見る</summary>"
        head += ("<div class='tablewrap'><table><thead><tr><th>順位</th><th>銘柄名</th><th>コード</th><th>業種</th><th>終値</th>"
                 "<th>前日比</th><th>過去の勝率</th><th>取引数</th><th>平均損益</th><th>当てはまったルール</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table></div>")
        head += ("<p class='legend'><span class='up'>■</span> 陽線　<span class='dn'>■</span> 陰線　／ 点線："
                 "<span style='color:#5f6368'>直近の終値（買値の目安。実際は翌営業日の始値）</span>・"
                 f"<span style='color:#137333'>{TPT}（勝ちの水準）</span>　／ 下段＝出来高・直近6か月</p>")
        cards = "".join(
            "<div class='chart-card'>"
            f"<div class='ttl'>{i}位 {escape(names.get(str(row['code']), ''))} <span style='color:#999'>({escape(_code4(row['code']))})</span>"
            f"<span class='res'><span class='badge-main'>過去の勝率 {pct(r['win'])}</span></span></div>"
            f"<div class='sub'>{escape(str(row['sector']))}｜取引数 {r['n']}・平均損益 {pct(r['pnl'],2)}｜前日比 {pct(row['ret1'])}・20日騰落 {pct(row['ret20'])}</div>"
            f"<div class='px'><b>終値 {row['close']:,.0f}円</b>　<span class='tp'>{TPT} {row['close']*(1+TP):,.0f}円</span></div>"
            f"{_chart(q, row['code'], float(row['close']))}</div>"
            for i, (r, row) in enumerate(ranked, 1))
        head += f"<div class='pick-list'>{cards}</div></details>"
    else:
        head += "<div class='stat'>今日は条件なしより勝率の高いルールに当てはまる銘柄がありませんでした。</div>"
    head += (f"<h3>🎯 勝率がいちばん高いルール（過去5年の勝率 {pct(champ['win'])}・取引数 {champ['n']}）に当てはまる銘柄</h3>"
             f"<div class='stat'>条件と点検結果は <a href='{os.path.basename(RULES_HTML)}'>🎯 {LAB}のルール</a> へ。</div>")
    if len(allsig):
        rows = "".join(
            f"<tr><td>{escape(names.get(str(r.code), ''))}</td><td>{escape(_code4(r.code))}</td><td>{escape(str(r.sector))}</td>"
            f"<td data-v='{r.close}'>{r.close:,.0f}</td><td data-v='{r.ret1}'>{pct(r.ret1)}</td>"
            f"<td data-v='{r.ret20}'>{pct(r.ret20)}</td></tr>"
            for r in allsig.head(50).itertuples())
        more = (f"<div class='stat'>ほか {len(allsig) - 50} 銘柄は売買代金の小さい順に省略しています。</div>"
                if len(allsig) > 50 else "")
        body = (f"<div class='stat'><b>{len(allsig)}銘柄</b>が当てはまりました（売買代金の大きい順）。</div>"
                "<div class='tablewrap'><table><thead><tr><th data-sortable>銘柄名</th><th data-sortable>コード</th>"
                "<th data-sortable>業種</th><th data-sortable>終値</th><th data-sortable>前日比</th>"
                f"<th data-sortable>20日騰落</th></tr></thead><tbody>{rows}</tbody></table></div>{more}")
    else:
        prev = ""
        try:
            m = apply(q, champ["conds"])
            d = q.loc[m, "date"]
            if len(d):
                ld = d.max()
                prev = f"直近で当てはまった日は {ld.date()}（{int((d == ld).sum())}銘柄）です。"
        except Exception:
            pass
        body = (("<div class='stat'><b>該当なし</b>。このルールは相場全体が急落した日にだけ銘柄が出ます"
                 f"（過去5年で約20日）。{prev}</div>") if PROFILE == "main" else
                f"<div class='stat'><b>該当なし</b>。{prev}</div>")
    note = ("<div class='note'>過去データの統計で、多数のルールを試した中から選んでいるため、実際の勝率は表示より下がる可能性があります。"
            "手数料・税は未考慮。投資助言ではありません。売買の判断と結果責任は利用者にあります。</div></div>")
    return f"{SIG_START}\n{head}{body}{note}\n{SIG_END}"


def write_top_signals(state, q, last_date):
    """欄を docs/_rule_signals.html に保存し、docs/index.html の該当部分を差し替える（無ければ見出しの下に入れる）"""
    splice_top_block(top_signals_html(state, q, last_date))


def splice_top_block(block):
    """欄の HTML を docs/_rule_signals.html に保存し、docs/index.html の該当部分を差し替える"""
    try:   # サイト共通のデザインに揃える（見出しの絵文字を外し、色はクラスで指定）
        from web_report import _clean
        block = _clean(block)
    except Exception:
        pass
    open(SIG_HTML, "w", encoding="utf-8").write(block)
    if not os.path.exists(INDEX_HTML):
        return
    t = open(INDEX_HTML, encoding="utf-8").read()
    # 2026-12-15：欄は「今日のおすすめ（①・②）→ 市場の状況 → 詳しい一覧（①・②）」の順。
    # 下書きに入っている区切りごとに、ページにあれば差し替え、無ければ決まった場所の後ろに入れる
    anchors = {"RULE_PICKS": [], "SHORT_PICKS": ["RULE_PICKS"], "MOMO_PICKS": ["SHORT_PICKS", "RULE_PICKS"],
               "MARKET": ["MOMO_PICKS", "SHORT_PICKS", "RULE_PICKS"],
               "RULE_SIGNALS": ["MARKET", "MOMO_PICKS", "SHORT_PICKS", "RULE_PICKS"], "SHORT_SIGNALS": ["RULE_SIGNALS", "MARKET"],
               "MOMO_SIGNALS": ["SHORT_SIGNALS", "RULE_SIGNALS", "MARKET"]}
    secs = re.findall(r"(<!--([A-Z_]+)_START-->.*?<!--\2_END-->)", block, flags=re.S) or [(block, SIG_START[4:-8])]
    for html, name in secs:
        S, E = f"<!--{name}_START-->", f"<!--{name}_END-->"
        if S in t and E in t:
            a = t.index(S); b = t.index(E) + len(E)
            t = t[:a] + html + t[b:]
            continue
        pos = None
        for an in anchors.get(name, []):
            e = f"<!--{an}_END-->"
            if e in t:
                pos = t.index(e) + len(e)
                break
        if pos is None:
            m = re.search(r'<div class="date-badge">.*?</div>', t, flags=re.S) or re.search(r"</h1>", t)
            if not m:
                continue
            pos = m.end()
        t = t[:pos] + "\n" + html + t[pos:]
    # メニューに「勝率改善ルール」が無い古いトップページなら足す
    if 'href="rules.html"' not in t:
        t = re.sub(r'(<div class="nav">.*?)(</div>)', r'\1<a href="rules.html">🎯 勝率改善ルール</a>\2', t, count=1, flags=re.S)
    open(INDEX_HTML, "w", encoding="utf-8").write(t)


def _reliable(r):
    """上位10銘柄の欄に使ってよいルールか（採用基準のうち、現ルールとの比較を除いた部分と同じ：
    取引数150以上・3分割の各期間30以上・3期間すべてで平均損益プラス）。情報用で、採用判定 passes() は変えない"""
    sp = r.get("splits") or []
    return bool(r.get("n", 0) >= MIN_N and sp and all(s["n"] >= MIN_N_SPLIT and (s["pnl"] or 0) > 0 for s in sp))


POOL_MAX = int(os.environ.get("RULE_LAB_POOL_MAX", "60"))


def update_pool(state, q, edges, last_date):
    """上位10銘柄の欄に使う複数条件のルール（採用履歴・現ルール・seeds）を5年分で評価して保存。データ日が変わったときだけ計算"""
    if (state.get("pool") or {}).get("date") == str(last_date.date()):
        return
    pool, seen = [], set()
    rules = [state["champion"]["conds"]] + [h["conds"] for h in state.get("history", [])]
    try:
        rules += [[list(c) for c in s.get("conds", [])] for s in
                  json.load(open(os.path.join(RDIR, "seeds.json"), encoding="utf-8")).get("seeds", [])]
    except Exception:
        pass
    today = q[q["date"] == last_date]
    tested = state.get("tested") or {}
    hits = []
    for cs in rules:
        k = rule_key(cs)
        if not cs or k in seen:
            continue
        seen.add(k)
        if apply(today, cs).any():   # 直近データ日に当てはまる銘柄が無いルールは並べ替えに使わないので計算を省く
            hits.append(cs)
    # 計算時間を抑えるため、重複除去前の取引数が基準以上のものを、重複除去前の勝率が高い順に最大 POOL_MAX 個だけ評価する
    valid = q["win"].notna()
    pre = []
    for cs in hits:
        m = apply(q, cs) & valid
        n0 = int(m.sum())
        if n0 >= MIN_N:
            pre.append((float(q.loc[m, "win"].mean()), cs))
    pre.sort(key=lambda x: -x[0])
    for _, cs in pre[:POOL_MAX]:
        r = evaluate(q, cs, edges)
        if r.get("n"):
            pool.append({"conds": cs, "n": r["n"], "win": r["win"], "pnl": r["pnl"], "ok": _reliable(r)})
    state["pool"] = {"date": str(last_date.date()), "rules": pool}


def top_ranked(state, q, last_date, k=10, exclude=()):
    """直近データ日の銘柄ごとに、当てはまる「信頼できるルール」のうち過去の平均損益が最も高いものを選び、平均損益の高い順に k 銘柄。
    2026-12-15 から：勝率ではなく平均損益で並べる・ルールの平均損益が PICK_PNL_MIN 未満は使わない・
    20日ボラが PICK_VOL_MIN〜PICK_VOL_MAX の外の銘柄と exclude（保有期間中の推奨済み）は外す"""
    today = q[q["date"] == last_date]
    if today.empty:
        return []
    if "vol20" in today.columns:
        v = today["vol20"]
        today = today[(v >= PICK_VOL_MIN) & (v <= PICK_VOL_MAX)]
    if exclude:
        today = today[~today["code"].astype(str).isin({str(c) for c in exclude})]
    basewin = (state.get("baseline") or {}).get("win") or 0
    rules = [r for r in (state.get("pool") or {}).get("rules", []) if r.get("ok")]
    rules += [{"conds": [s["cond"]], "n": s["n"], "win": s["win"], "pnl": s["pnl"]}
              for s in (state.get("singles") or []) if s.get("ok")]
    rules = [r for r in rules if (r.get("win") or 0) > basewin and (r.get("pnl") or 0) >= PICK_PNL_MIN]
    rules.sort(key=lambda r: (-r["pnl"], -r["win"], -r["n"]))
    best = {}
    for r in rules:
        codes = today.loc[apply(today, r["conds"]), "code"]
        for c in codes:
            if c not in best:
                best[c] = r
        if len(best) >= 300:
            break
    out = []
    for c, r in best.items():
        row = today[today["code"] == c].iloc[0]
        out.append((r, row))
    out.sort(key=lambda x: (-x[0]["pnl"], -x[0]["win"], -(x[1]["tv20"] if x[1]["tv20"] == x[1]["tv20"] else 0)))
    return out[:k]


def _read_live():
    try:
        d = pd.read_csv(LIVE_CSV, dtype={"code": str})
        d["date"] = pd.to_datetime(d["date"])
        return d
    except Exception:
        return pd.DataFrame(columns=["date", "code", "name", "sector", "close", "win", "pnl"])


def recent_picks(q, last_date):
    """保有期間（HOLD 営業日）がまだ終わっていない過去の推奨銘柄（同じ銘柄を毎日重ねて推奨しないため）"""
    d = _read_live()
    if d.empty:
        return set()
    days = sorted(q.loc[q["date"] <= last_date, "date"].unique())
    if len(days) <= HOLD:
        return set(d["code"].astype(str))
    since = pd.Timestamp(days[-HOLD])
    return set(d.loc[(d["date"] >= since) & (d["date"] < last_date), "code"].astype(str))


def log_picks(picks, names, last_date):
    """その日の推奨を LIVE_CSV に記録（同じデータ日の分は置き換え）"""
    d = _read_live()
    d = d[d["date"] != pd.Timestamp(last_date)]
    rows = [{"date": pd.Timestamp(last_date), "code": str(row["code"]), "name": names.get(str(row["code"]), ""),
             "sector": str(row["sector"]), "close": float(row["close"]), "win": r["win"], "pnl": r["pnl"]}
            for r, row in picks]
    d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True) if rows else d
    d = d.sort_values(["date", "code"])
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    os.makedirs(RDIR, exist_ok=True)
    d.to_csv(LIVE_CSV, index=False)


def live_record(q):
    """実戦成績：記録した推奨を、翌営業日の始値で買って勝ちの定義どおりに売った場合の結果（保有中は直近終値で評価）"""
    d = _read_live()
    if d.empty:
        return {"rows": [], "closed": 0}
    px = {c: g.sort_values("date") for c, g in q[q["code"].astype(str).isin(set(d["code"].astype(str)))].groupby(q["code"].astype(str))}
    rows = []
    for r in d.itertuples():
        g = px.get(str(r.code))
        if g is None:
            continue
        g = g[g["date"] > r.date].head(HOLD)
        if g.empty:
            rows.append({"date": r.date, "code": str(r.code), "name": r.name, "res": "買い待ち", "pnl": None, "days": 0})
            continue
        buy = float(g["open"].iloc[0]); res = None; pnl = None
        for k_, (o, h, l) in enumerate(zip(g["open"], g["high"], g["low"])):
            if SL and l <= buy * (1 - SL):
                res = "損切り"; pnl = (o / buy - 1) if (k_ > 0 and o < buy * (1 - SL)) else -SL
                break
            if h >= buy * (1 + TP):
                res = "勝ち"; pnl = TP
                break
        if res is None:
            pnl = float(g["close"].iloc[-1]) / buy - 1
            res = "時間切れ" if len(g) >= HOLD else "保有中"
        rows.append({"date": r.date, "code": str(r.code), "name": r.name, "res": res, "pnl": pnl, "days": len(g)})
    closed = [x for x in rows if x["res"] in ("勝ち", "損切り", "時間切れ")]
    wins = sum(1 for x in closed if x["res"] == "勝ち")
    return {"rows": rows, "closed": len(closed), "wins": wins,
            "win": (wins / len(closed)) if closed else None,
            "pnl": (sum(x["pnl"] for x in closed) / len(closed)) if closed else None,
            "open": sum(1 for x in rows if x["res"] == "保有中"),
            "open_pnl": (sum(x["pnl"] for x in rows if x["res"] == "保有中") /
                         max(1, sum(1 for x in rows if x["res"] == "保有中"))),
            "since": str(pd.Timestamp(d["date"].min()).date())}


def single_report(q, edges, base):
    """要因1つずつの成績（研究用）。基準（条件なし）との差を記録"""
    out = []
    for f, lst in GRID.items():
        for op, th in lst:
            r = evaluate(q, [[f, op, th]], edges)
            if not r.get("n"):
                continue
            sp = [x["win"] for x in r["splits"] if x["win"] is not None]
            out.append({"cond": [f, op, th], "label": fmt_cond(f, op, th), "n": r["n"],
                        "win": r["win"], "pnl": r["pnl"], "lift": r["win"] - base["win"],
                        "min_split_win": min(sp) if sp else None, "ok": _reliable(r)})
    out.sort(key=lambda x: -x["lift"])
    return out


def write_feature_report(state):
    rows = state.get("singles") or []
    md = [f"# 要因別の成績（{PERIOD}以内{TPT}到達）", "",
          f"更新 {state['updated']} ／ 基準（流動性条件のみ）勝率 {pct(state['baseline'].get('win'))}", "",
          "| 条件 | 取引数 | 勝率 | 基準との差 | 最悪期間の勝率 | 平均損益 |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['n']} | {pct(r['win'])} | {r['lift']*100:+.1f}pt | "
                  f"{pct(r['min_split_win'])} | {pct(r['pnl'],2)} |")
    open(os.path.join(RDIR, "feature_report.md"), "w", encoding="utf-8").write("\n".join(md))


def html_escape(v):
    from html import escape
    return escape(str(v))


def _listed_names():
    try:
        import cache
        lst = cache.load("listed")
        if lst is not None and "company_name" in lst.columns:
            return dict(zip(lst["code"].astype(str), lst["company_name"].astype(str)))
    except Exception:
        pass
    return {}


# 2026-12-03 利用者の依頼：平日朝8:15に「今日の注目株TOP3」をメールで送る（本文はここで作り、送信はクラウドの定期実行）
MAIL_HTML = os.path.join("rules", "mail_top3.html")    # 送るメール（研究①と②の欄を合わせたもの）
MAIL_TXT = os.path.join("rules", "mail_top3.txt")
MAIL_JSON = os.path.join("rules", "mail_top3.json")
MAIL_PART = os.path.join(RDIR, "mail_part.json")       # この研究の欄（もう一方の研究の欄と合わせてメールにする）


PART_FILES = [os.path.join("rules", "mail_part.json"), os.path.join("rules", "short", "mail_part.json"),
              os.path.join("rules", "momo", "mail_part.json")]


def _read_part(f):
    """研究の欄（GitHub の最新を優先。無ければ手元のファイル）"""
    try:
        r_ = subprocess.run(["git", "show", "origin/main:" + f.replace(os.sep, "/")], capture_output=True, timeout=60)
        if r_.returncode == 0:
            return json.loads(r_.stdout.decode("utf-8"))
    except Exception:
        pass
    try:
        return json.load(open(f, encoding="utf-8"))
    except Exception:
        return None


def _other_parts():
    """ほかの研究の今日の欄"""
    return [p_ for p_ in (_read_part(f) for f in PART_FILES if os.path.normpath(f) != os.path.normpath(MAIL_PART)) if p_]


def write_mail(state, q, last_date, picks=None):
    """この研究の欄（最大3銘柄）を MAIL_PART に保存し、研究①・②の欄を合わせた1通を rules/mail_top3.* に書く"""
    import mail_report
    # 利用者指定（2026-12-03）：各研究とも1日最大3銘柄、同じ業種は最大2銘柄まで（勝率の高い順に選び、3つ目の同業種は飛ばす）
    names = _listed_names()
    if picks is None:
        picks = select_picks(state, q, last_date)
    desc = (f"上昇中の銘柄が{HOLD}営業日（約{PERIOD}）以内に{TPT}跳ねるのを狙う（-{SL * 100:g}%で損切り）" if PROFILE == "momo" else
            f"{HOLD}営業日（約{PERIOD}）以内に{TPT}を狙う短期売買（-{SL * 100:g}%で損切り）" if PROFILE == "short"
            else f"{HOLD}営業日（約{PERIOD}）以内に{TPT}を狙う")
    log_picks(picks, names, last_date)
    try:
        live = _live_line(live_record(q))
    except Exception:
        live = ""
    part = mail_report.build_part(LAB, desc, picks, names, last_date,
                                  (state.get("baseline") or {}).get("win"), q, fmt_cond, _code4, pct, HOLD, TP, live=live)
    _, warn = overseas_panel()
    part["warn"] = warn
    part["sectors"] = [str(row["sector"]) for _, row in picks]
    part["codes5"] = [str(row["code"]) for _, row in picks]
    os.makedirs(RDIR, exist_ok=True)
    json.dump(part, open(MAIL_PART, "w", encoding="utf-8"), ensure_ascii=False)
    # もう一方の研究の欄は、GitHub の最新（実行中にもう一方が push した分）を優先して読む（研究①②が同時に終わると古い欄になるため）
    try:
        subprocess.run(["git", "fetch", "-q", "origin", "main"], capture_output=True, timeout=60)
    except Exception:
        pass
    parts = []
    for f in PART_FILES:
        p_ = None
        if os.path.normpath(f) != os.path.normpath(MAIL_PART):
            r_ = subprocess.run(["git", "show", "origin/main:" + f.replace(os.sep, "/")], capture_output=True)
            if r_.returncode == 0:
                try:
                    p_ = json.loads(r_.stdout.decode("utf-8"))
                except Exception:
                    p_ = None
        if p_ is None and os.path.exists(f):
            p_ = json.load(open(f, encoding="utf-8"))
        if p_:
            parts.append(p_)
    html, text, meta = mail_report.assemble(parts, warn)
    open(MAIL_HTML, "w", encoding="utf-8").write(html)
    open(MAIL_TXT, "w", encoding="utf-8").write(text)
    json.dump(meta, open(MAIL_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def _split_bars(champ, base):
    """現ルールの3分割の勝率を横棒で（点線＝条件なしの勝率）"""
    try:
        from web_report import bars_svg
    except Exception:
        return ""
    items = [(f"期間{i+1}", s.get("win"), f"取引{s.get('n')}") for i, s in enumerate(champ.get("splits", []))]
    items.append(("全体", champ.get("win"), f"取引{champ.get('n')}"))
    return bars_svg(items, ref=base.get("win"), ref_label="条件なし", title="現在のルールの期間ごとの勝率")


def write_outputs(state, q, last_date, top=True):
    os.makedirs(RDIR, exist_ok=True)
    champ = state["champion"]
    hist = state["history"]
    # Markdown
    md = [f"# {LAB}の売買ルール（{PERIOD}以内に {TPT} 到達の確率を上げる）", "",
          "自動探索 `rule_lab.py` が採用したルールの記録です。投資助言ではありません。",
          "手数料・スリッページ・税は未考慮。", "",
          "## 勝ちの定義", f"- シグナル日の終値で判定 → 翌営業日の始値で買う",
          f"- {HOLD}営業日以内に高値が買値{TPT}に届けば勝ち（{TPT}で利確）",
          *([f"- 保有中に安値が買値-{SL * 100:g}%に届いたら損切り（同じ日に両方届いたら損切りが先）"] if SL else []),
          f"- 届かなければ{HOLD}営業日目の終値で売る", "",
          "## 現在のルール", ""]
    md += [f"- {fmt_cond(*c)}" for c in BASE + champ["conds"]]
    md += ["", f"勝率 {pct(champ['win'])} / 平均損益 {pct(champ['pnl'],2)} / 取引数 {champ['n']} / "
           f"期間中に-10%まで下がった割合 {pct(champ.get('dd10'))}", "", "## 採用履歴", ""]
    for h in reversed(hist):
        md.append(f"### {h['date']}  勝率 {pct(h['win'])}（前 {pct(h['prev_win'])}）")
        md += [f"- {fmt_cond(*c)}" for c in h["conds"]]
        md += [f"- 説明: {h['explain']}", ""]
    open(RULES_MD, "w", encoding="utf-8").write("\n".join(md))

    # HTML（既存サイトのナビ・デザインを流用）
    try:
        from web_report import _page
    except Exception:
        _page = None
    sig = today_signals(q, champ["conds"], last_date)
    def rows_split(sp):
        return "".join(f"<tr><td>期間{i+1}</td><td>{s['n']}</td><td>{pct(s['win'])}</td><td>{pct(s['pnl'],2)}</td></tr>"
                       for i, s in enumerate(sp))
    hist_html = ""
    for h in reversed(hist):
        hist_html += (f"<div class='card'><div class='name'>{h['date']} 採用 "
                      f"<span class='pill up'>勝率 {pct(h['win'])}</span></div>"
                      f"<div class='stat'>前のルール: 勝率 {pct(h['prev_win'])} → {pct(h['win'])}"
                      f"（取引数 {h['n']}、平均損益 {pct(h['pnl'],2)}）</div>"
                      f"<ul>{''.join('<li>'+fmt_cond(*c)+'</li>' for c in h['conds'])}</ul>"
                      f"<div class='stat'>{h['explain']}</div></div>")
    sig_rows = "".join(
        f"<tr><td>{r.code}</td><td>{r.sector}</td><td>{r.close:,.0f}</td><td>{pct(r.ret1)}</td>"
        f"<td>{pct(r.ret20)}</td><td>{r.vratio:.1f}</td></tr>" for r in sig.itertuples())
    base = state.get("baseline", {})
    split_bars = _split_bars(champ, base)
    sig_charts = ""
    try:
        from web_report import chart_card, CANDLE_LEGEND
        names = _listed_names()
        cards = "".join(
            chart_card(html_escape(names.get(str(r.code), "")) or html_escape(_code4(r.code)), _code4(r.code),
                       sub=f"{html_escape(str(r.sector))}｜前日比 {pct(r.ret1)}・20日騰落 {pct(r.ret20)}・出来高倍率 {r.vratio:.1f}",
                       px=f"<b>終値 {r.close:,.0f}円</b><span class='tp'>{TPT} {r.close*(1+TP):,.0f}円</span>",
                       svg=_chart(q, r.code, float(r.close)))
            for r in sig.head(12).itertuples())
        if cards:
            sig_charts = (CANDLE_LEGEND.replace("買い", "終値（買値の目安）").replace("利確", f"{TPT}（勝ちの水準）")
                          + f"<div class='chart-grid'>{cards}</div>"
                          + (f"<div class='note'>チャートは売買代金の大きい順に上位12銘柄。</div>" if len(sig) > 12 else ""))
    except Exception as e:
        print("ルールページのチャート作成に失敗:", e)
    body = f"""
<h1>🎯 {LAB} 勝率改善ルール（{PERIOD}で{TPT}）</h1>
<div class="meta">最終更新 {state['updated']} ／ データ最終日 {last_date.date()} ／ 検証ルール数 累計 {len(state['tested'])}</div>
<div class="card strong">
  <div class="name">現在のルール <span class="pill up">勝率 {pct(champ['win'])}</span></div>
  <ul>{''.join('<li>'+fmt_cond(*c)+'</li>' for c in BASE + champ['conds'])}</ul>
  <div class="stat">取引数 {champ['n']} ／ 平均損益 {pct(champ['pnl'],2)} ／ 保有中に一時-10%まで下落した割合 {pct(champ.get('dd10'))}<br>
  比較：条件なし（流動性のみ）の勝率 {pct(base.get('win'))}、平均損益 {pct(base.get('pnl'),2)}</div>
  <div class="tablewrap"><table><thead><tr><th>期間(3分割)</th><th>取引数</th><th>勝率</th><th>平均損益</th></tr></thead>
  <tbody>{rows_split(champ['splits'])}</tbody></table></div>
</div>
<h2>期間ごとの勝率（条件なしとの比較）</h2>
<div class="chart-card bars-card">{split_bars}</div>
<h2>勝ちの定義と売買方法</h2>
<div class="card"><ul>
<li>シグナル日の<b>終値</b>で条件を判定し、<b>翌営業日の始値</b>で買う</li>
<li>買値の <b>{TPT} に指値</b>（売り）を置く。{HOLD}営業日（約{PERIOD}）以内に届けば勝ち</li>
{('<li>保有中に買値の <b>-' + format(SL * 100, 'g') + '%</b> まで下がったら損切り（その日の始値がすでに下なら始値で売る。同じ日に利確と損切りの両方に届いたら損切りが先と数える）</li>') if SL else ''}
<li>届かなければ <b>{HOLD}営業日目の終値で売却</b>（必ず{PERIOD}以内に手仕舞い）</li>
<li>同じ銘柄は保有中に買い増ししない</li>
</ul></div>
<h2>直近データ日（{last_date.date()}）にルールを満たした銘柄</h2>
<div class="tablewrap"><table><thead><tr><th>コード</th><th>業種</th><th>終値</th><th>前日比</th><th>20日騰落</th><th>出来高倍率</th></tr></thead>
<tbody>{sig_rows or '<tr><td colspan=6>該当なし</td></tr>'}</tbody></table></div>
{sig_charts}
<div class="card"><div class="name">このルールは偶然の当たりではないか？</div>
<div class="stat">年別・局面ごとの成績、閾値や勝ちの定義をずらしたとき、条件を外したときの変化などの点検結果：
<a href="{os.path.basename(ROBUST_HTML)}">採用ルールの点検</a></div></div>
<h2>採用履歴（新しい順）</h2>
{hist_html or '<div class="none">まだ初期ルールから更新されていません。</div>'}
<div class="note">採用基準：取引数{MIN_N}以上・3分割の各期間{MIN_N_SPLIT}以上、全体勝率が現ルール+1pt以上、
最悪期間の勝率も現ルールより上、3期間すべてで平均損益プラス。多数のルールを試すため、偶然の当たりが
混ざる可能性は残ります。手数料・スリッページ・税は未考慮。データの遅延（J-Quantsのプラン）にご注意ください。
本ページは過去データの統計であり、投資助言ではありません。売買の判断と結果責任は利用者にあります。</div>
"""
    html = _page(f"{LAB} 勝率改善ルール", {"short": "short", "momo": "momo"}.get(PROFILE, "rules"), body) if _page else f"<!doctype html><meta charset=utf-8><body>{body}"
    open(RULES_HTML, "w", encoding="utf-8").write(html)
    try:
        if top:
            write_top_signals(state, q, last_date)
    except Exception as e:
        print("トップページの欄の更新に失敗（ルールページは更新済み）:", e)


ROBUST_MD = os.path.join(RDIR, "robustness.md")
QUICK_FROM = pd.Timestamp("2026-04-01")   # 手元の速報データ（quick_lab.py）の開始日。seeds はこの期間で見つけている


def _shift_variants(f, op, th):
    """閾値を少しずらした版（情報用）。整数っぽい条件は±1、それ以外は|th|の±10%・±20%"""
    if op == "==" or f in {"mfg", "mkt_seg"}:
        return []
    if float(th).is_integer() and abs(th) <= 10:
        vals = [th - 1, th + 1]
    else:
        d = abs(th) if th != 0 else 0.01
        vals = [th - 0.2 * d, th - 0.1 * d, th + 0.1 * d, th + 0.2 * d]
    return [round(v, 6) for v in vals if v != th]


def robustness_report(q, conds, edges, base, path=None, singles=None):
    """担当2の点検：採用ルールが偶然の当たりでないか（情報として出すだけ。採用判定には使わない）"""
    path = path or ROBUST_MD
    t = dedup_trades(q, apply(q, conds))
    md = ["# 採用ルールの点検（偶然の当たりでないか）", "",
          "情報として出すだけの点検結果です（採用基準 passes() には使っていません）。投資助言ではありません。", "",
          f"更新 {dt.datetime.now():%Y-%m-%d %H:%M} ／ 基準（流動性のみ）勝率 {pct(base.get('win'))} n={base.get('n')}", "",
          "## 対象のルール", ""] + [f"- {fmt_cond(*c)}" for c in BASE + conds]
    if len(t) == 0:
        md += ["", "取引0件"]
        _write_keep_manual(path, md)
        return
    t = t.copy()
    t["date"] = pd.to_datetime(t["date"])
    md += ["", f"取引数 {len(t)} ／ 勝率 {pct(t['win'].mean())} ／ 平均損益 {pct(t['pnl'].mean(), 2)}", "",
           "## 年別", "", "| 年 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
    for y, g in t.groupby(t["date"].dt.year):
        md.append(f"| {y} | {len(g)} | {pct(g['win'].mean())} | {pct(g['pnl'].mean(), 2)} |")
    # 担当2 146周目：決算発表からの日数別（決算直後の下げ・次の決算またぎに偏っていないか。情報用）
    try:
        if "since_disc" in q.columns:
            _bins = [(-1, 20, "≤20日（決算直後）"), (20, 45, "21〜45日"), (45, 62, "46〜62日"),
                     (62, 80, "63〜80日"), (80, 10**6, "≥81日（次の決算をまたぎやすい）")]
            _ref = [("ret20", "<=", -0.15), ("mkt_seg", "<=", 2), ("sec_crash", ">=", 0.15)]
            _tr = dedup_trades(q, apply(q, _ref))
            md += ["", "## 決算発表からの日数別（判定日 t の直近の発表から。情報用）", "",
                   "| 日数 | 採用ルール 取引数 | 勝率 | 平均損益 | 土台(≤-15%×グロース以外×同業種急落) 取引数 | 勝率 | 平均損益 |",
                   "|---|---|---|---|---|---|---|"]
            _sd_t = q.loc[t.index, "since_disc"]
            _sd_r = q.loc[_tr.index, "since_disc"] if len(_tr) else pd.Series(dtype=float)
            for lo, hi, lab in _bins + [(None, None, "不明")]:
                if lo is None:
                    a, b = t[_sd_t.isna().values], _tr[_sd_r.isna().values] if len(_tr) else _tr
                else:
                    a = t[((_sd_t > lo) & (_sd_t <= hi)).values]
                    b = _tr[((_sd_r > lo) & (_sd_r <= hi)).values] if len(_tr) else _tr
                md.append(f"| {lab} | {len(a)} | {pct(a['win'].mean() if len(a) else None)} | "
                          f"{pct(a['pnl'].mean() if len(a) else None, 2)} | {len(b)} | "
                          f"{pct(b['win'].mean() if len(b) else None)} | {pct(b['pnl'].mean() if len(b) else None, 2)} |")
    except Exception as e:
        md += ["", f"（決算発表からの日数別の集計に失敗: {e}）"]
    # 担当2 2026-12-15：下げの理由別（決算で下げたか・決算は悪くないのに急落したか。手元8か月では後者が 20日-20%以下 n=57 平均-3.15%。情報用）
    try:
        if "since_disc" in q.columns and "disc_ret" in q.columns:
            def _why(idx):
                sd, dr = q.loc[idx, "since_disc"], q.loc[idx, "disc_ret"]
                return [("決算で下げた（発表後20日以内・反応≤-10%）", ((sd <= 20) & (dr <= -0.10)).values),
                        ("決算は悪くないのに急落（発表後20日以内・反応≥-3%）", ((sd <= 20) & (dr >= -0.03)).values),
                        ("発表後20日以内のその他（反応-10%〜-3%・不明）", ((sd <= 20) & ~(dr <= -0.10) & ~(dr >= -0.03)).values),
                        ("決算から21日以上（決算と無関係の下げ）", (sd > 20).values),
                        ("決算日不明", sd.isna().values)]
            _refs = [("採用ルール", t),
                     ("20日騰落≤-20%", dedup_trades(q, apply(q, [("ret20", "<=", -0.20)]))),
                     ("20日騰落≤-20%×20日ボラ≤4%", dedup_trades(q, apply(q, [("ret20", "<=", -0.20), ("vol20", "<=", 0.04)])))]
            md += ["", "## 下げの理由別（決算で下げたか・決算は悪くないのに急落したか。情報用）", "",
                   "| ルール | 下げの理由 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|---|"]
            for nm, tt in _refs:
                if not len(tt):
                    continue
                for lab, m in _why(tt.index):
                    a = tt[m]
                    md.append(f"| {nm} | {lab} | {len(a)} | {pct(a['win'].mean() if len(a) else None)} | "
                              f"{pct(a['pnl'].mean() if len(a) else None, 2)} |")
    except Exception as e:
        md += ["", f"（下げの理由別の集計に失敗: {e}）"]
    # 担当2 152周目：配当の権利日（3月・9月末）まで30日以内かどうか別（手元8か月の3期目は9月の権利前の取引に偏っていたため。情報用）
    try:
        if "div_days" in q.columns:
            _rows = [("採用ルール", t),
                     ("土台(≤-15%×グロース以外×同業種急落)", dedup_trades(q, apply(q, [("ret20", "<=", -0.15), ("mkt_seg", "<=", 2), ("sec_crash", ">=", 0.15)]))),
                     ("土台×決算後21〜45日", dedup_trades(q, apply(q, [("ret20", "<=", -0.15), ("mkt_seg", "<=", 2), ("sec_crash", ">=", 0.15), ("since_disc", ">=", 21), ("since_disc", "<=", 45)]))),
                     ("≤-10%×同業種急落×急落業種数≥5×大陰線≥3", dedup_trades(q, apply(q, [("ret20", "<=", -0.1), ("sec_crash", ">=", 0.15), ("crash_sec_n", ">=", 5), ("big_dn20", ">=", 3)])))]
            md += ["", "## 配当の権利日（3月・9月末）まで30日以内かどうか別（判定日 t の div_days。情報用）", "",
                   "| ルール | ≤30日 取引数 | 勝率 | 平均損益 | ≥31日 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|---|---|---|"]
            for lab, tt in _rows:
                if len(tt) == 0:
                    md.append(f"| {lab} | 0 | - | - | 0 | - | - |")
                    continue
                _dd = q.loc[tt.index, "div_days"]
                a, b = tt[(_dd <= 30).values], tt[(_dd > 30).values]
                md.append(f"| {lab} | {len(a)} | {pct(a['win'].mean() if len(a) else None)} | {pct(a['pnl'].mean() if len(a) else None, 2)} | "
                          f"{len(b)} | {pct(b['win'].mean() if len(b) else None)} | {pct(b['pnl'].mean() if len(b) else None, 2)} |")
    except Exception as e:
        md += ["", f"（配当の権利日までの日数別の集計に失敗: {e}）"]
    # 時期の集中
    per = t["date"].dt.to_period("M")
    mon = t.groupby(per).agg(n=("win", "size"), win=("win", "mean"), pnl=("pnl", "mean"))
    mon = mon.sort_values("n", ascending=False)
    wk = t.groupby(t["date"].dt.to_period("W"))["win"].size().sort_values(ascending=False)
    md += ["", "## 時期の集中", "",
           f"- 取引のあった日数 {t['date'].nunique()} ／ 月数 {len(mon)} ／ 週数 {len(wk)}",
           f"- 最多の1か月に {mon['n'].iloc[0]/len(t)*100:.0f}% ／ 上位3か月に {mon['n'].iloc[:3].sum()/len(t)*100:.0f}% ／ "
           f"上位3週に {wk.iloc[:3].sum()/len(t)*100:.0f}%", "",
           "| 月 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
    for p, r in mon.head(10).iterrows():
        md.append(f"| {p} | {int(r['n'])} | {pct(r['win'])} | {pct(r['pnl'], 2)} |")
    md.append("")
    for k in (1, 3):
        rest = t[~per.isin(set(mon.index[:k]))]
        md.append(f"- 上位{k}か月を除くと：取引数 {len(rest)} 勝率 {pct(rest['win'].mean() if len(rest) else None)} "
                  f"平均損益 {pct(rest['pnl'].mean() if len(rest) else None, 2)}")
    # 買うのが遅れたら：d 営業日後の始値で買い、そこから HOLD 日（d=1 が本来のルール）。反発の1日に依存していないか
    md += ["", "## 買う日をずらしたとき（d=1 が本来のルール：翌営業日の始値）", "",
           "| 買う日 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
    # 行番号（index）で先の値段を追う。keep_rows で行を除外していれば除外前の値段を使う（担当2 113周目）
    if _FULL_PX is not None and len(q) and int(q.index.max()) < len(_FULL_PX["open"]):
        o, h, c, cd = (_FULL_PX[k] for k in ("open", "high", "close", "code"))
    else:
        o, h, c, cd = (q[k].to_numpy() for k in ("open", "high", "close", "code"))
    NPX = len(o)

    def sim(tt, d=1, hold=HOLD, tp=TP):
        w_, p_ = [], []
        for i, code in zip(tt.index.to_numpy(), tt["code"].to_numpy()):
            a, b = i + d, i + d + hold - 1
            if b >= NPX or cd[b] != cd[i] or not np.isfinite(o[a]) or o[a] <= 0:
                continue
            win_ = np.nanmax(h[a:b + 1]) >= o[a] * (1 + tp)
            w_.append(win_)
            p_.append(tp if win_ else c[b] / o[a] - 1)
        return len(w_), (float(np.mean(w_)) if w_ else None), (float(np.mean(p_)) if p_ else None)
    for d in (1, 2, 3, 5):
        n_, w_, p_ = sim(t, d=d)
        md.append(f"| {d}営業日後 | {n_} | {pct(w_)} | {pct(p_, 2)} |")
    # 担当2 166周目：急落買いの系統でも同じ点検（手元8か月では芯が1日遅れで 78.9%→68.4%・損益 +5.15%→+1.67%。情報用）
    try:
        _core = [("ret20", "<=", -0.1), ("sec_crash", ">=", 0.15), ("crash_sec_n", ">=", 5), ("big_dn20", ">=", 3)]
        _lag_rows = [("芯(≤-10%×同業種急落×急落業種数≥5×大陰線≥3)", _core),
                     ("芯×回転率≥1%", _core + [("turn20", ">=", 0.01)]),
                     ("土台(≤-15%×グロース以外×同業種急落)", [("ret20", "<=", -0.15), ("mkt_seg", "<=", 2), ("sec_crash", ">=", 0.15)])]
        md += ["", "### 急落買いの系統で買う日をずらしたとき（情報用。各セルは 取引数・勝率・平均損益）", "",
               "| ルール | 1営業日後 | 2営業日後 | 3営業日後 | 5営業日後 |", "|---|---|---|---|---|"]
        for lab, cs in _lag_rows:
            if any(cc[0] not in q.columns for cc in cs):
                continue
            tt = dedup_trades(q, apply(q, cs))
            cells = []
            for d in (1, 2, 3, 5):
                n_, w_, p_ = sim(tt, d=d)
                cells.append(f"{n_}・{pct(w_)}・{pct(p_, 2)}")
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
    except Exception as e:
        md += ["", f"（急落買いの系統の買う日ずらしの集計に失敗: {e}）"]
    # 担当2(50周目)：勝ちは「高値が+10%に届いた」で数えるので、場中の一瞬の高値（データの誤りを含む）だけの勝ちに頼っていないか。
    # 初めて届いた日の終値で分類し、届いた日（買った日=1日目）の分布も出す（情報用。勝ちの定義は変えない）
    try:
        _cat, _day = [], []
        for i, code in zip(t.index.to_numpy(), t["code"].to_numpy()):
            a, b = i + 1, i + HOLD
            if b >= NPX or cd[b] != cd[i] or not np.isfinite(o[a]) or o[a] <= 0:
                continue
            tg_ = o[a] * (1 + TP)
            hit_ = np.flatnonzero(h[a:b + 1] >= tg_)
            if not len(hit_):
                _cat.append("負け")
                continue
            j_ = a + hit_[0]
            _day.append(int(hit_[0]) + 1)
            _cat.append("届いた日の終値も+10%以上" if c[j_] >= tg_ else
                        ("届いた日の終値は+5%〜+10%" if c[j_] >= o[a] * 1.05 else "届いた日の終値は+5%未満（高値だけ突出）"))
        _vc = pd.Series(_cat).value_counts()
        _dv = pd.Series(_day).value_counts().sort_index()
        md += ["", "## +10%に届いた日の中身（場中の高値だけの勝ちに頼っていないか。情報用）", "",
               "| 区分 | 取引数 | 割合 |", "|---|---|---|"]
        md += [f"| {k_} | {int(v_)} | {v_ / len(_cat) * 100:.0f}% |" for k_, v_ in _vc.items()]
        if len(_dv):
            md += ["", "- 初めて届いた日（買った日=1日目）：" + "、".join(f"{int(d_)}日目 {int(n_)}件" for d_, n_ in _dv.head(10).items())
                   + f"（中央値 {int(np.median(_day))}日目）"]
    except Exception as e:
        md += ["", f"（+10%に届いた日の集計は失敗：{e}）"]
    # 担当2(35周目)：翌朝の寄り付きの窓（信号日の終値→翌日の始値）別の成績。翌朝の値は判定日 t には分からないので
    # 条件には使えない（情報用）。「大きく上に寄ったら見送る」ような実際の買い方の目安になるかを見る
    try:
        _gp = []
        for i, code in zip(t.index.to_numpy(), t["code"].to_numpy()):
            _gp.append(o[i + 1] / c[i] - 1 if i + 1 < NPX and cd[i + 1] == cd[i] and c[i] > 0 else np.nan)
        _gp = pd.Series(_gp, index=t.index)
        md += ["", "## 翌朝の寄り付きの窓別（信号日の終値→翌日の始値。情報用：判定日には分からない値）", "",
               "| 翌朝の窓 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
        for lbl_, lo_, hi_ in (("-3%以下", -9, -0.03), ("-3%〜-1%", -0.03, -0.01), ("-1%〜+1%", -0.01, 0.01),
                               ("+1%〜+3%", 0.01, 0.03), ("+3%〜+5%", 0.03, 0.05), ("+5%以上", 0.05, 9)):
            g_ = t[(_gp > lo_) & (_gp <= hi_)]
            if len(g_):
                md.append(f"| {lbl_} | {len(g_)} | {pct(g_['win'].mean())} | {pct(g_['pnl'].mean(), 2)} |")
    except Exception as e:
        md += ["", f"（翌朝の窓別の集計は失敗：{e}）"]
    # 勝ちの定義を少し変えたとき（情報用。採用に使う定義は +10%・20営業日のまま）。基準（流動性のみ）も同じ定義で比べる
    bt = dedup_trades(q, apply(q, []))
    md += ["", "## 勝ちの定義を少し変えたとき（情報用。本来は +10%・20営業日）", "",
           "| 利確 | 保有日数 | 取引数 | 勝率 | 平均損益 | 基準の勝率 | 基準との差 |", "|---|---|---|---|---|---|---|"]
    for tp_, hold_ in ((0.10, 20), (0.08, 20), (0.12, 20), (0.15, 20), (0.10, 10), (0.10, 15), (0.10, 25)):
        n_, w_, p_ = sim(t, hold=hold_, tp=tp_)
        _, bw, _ = sim(bt, hold=hold_, tp=tp_)
        md.append(f"| +{tp_*100:.0f}% | {hold_}日 | {n_} | {pct(w_)} | {pct(p_, 2)} | {pct(bw)} | "
                  f"{(w_ - bw) * 100:+.1f}pt |" if w_ is not None and bw is not None else f"| +{tp_*100:.0f}% | {hold_}日 | {n_} | - | - | - | - |")
    # 担当2(2026-12-19)：研究③の宿題「利確×損切り×日数を5年分で比べる」。採用ルール・基準（上昇中の全銘柄）・
    # 局面の多い Amihud急変×窓 系統を、利確+5〜+20%・損切り-5〜-10%/なし・3〜20日で並べる（情報用。研究③の定義と採用基準は変えない）。
    # 同じ日に利確と損切りの両方に届いたら損切りが先（本番の定義と同じ）。1日あたり＝平均損益/平均保有日数
    if PROFILE == "momo":
        try:
            if _FULL_PX is not None and "low" in _FULL_PX and len(q) and int(q.index.max()) < len(_FULL_PX["open"]):
                lo = _FULL_PX["low"]
            else:
                lo = q["low"].to_numpy(float)
            MAXH = 20

            def _paths(tt):
                ii = tt.index.to_numpy()
                ii = ii[(ii + MAXH < NPX)]
                ii = ii[(cd[np.minimum(ii + MAXH, NPX - 1)] == cd[ii])]
                a_ = ii + 1
                ok = np.isfinite(o[a_]) & (o[a_] > 0)
                ii, a_ = ii[ok], a_[ok]
                off = a_[:, None] + np.arange(MAXH)[None, :]
                return o[a_], h[off], lo[off], c[off], o[off]

            def _exit(px, tp, sl, hold):
                op, hh, ll, cc, oo = px
                if len(op) == 0:
                    return None
                hh, ll, cc = hh[:, :hold], ll[:, :hold], cc[:, :hold]
                n = len(op)
                hit_tp = hh >= op[:, None] * (1 + tp)
                hit_sl = (ll <= op[:, None] * (1 - sl)) if sl else np.zeros_like(hit_tp)
                big = hold + 1
                d_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), big)
                d_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), big)
                last = cc[:, -1] / op - 1
                # 損切りの日に始値がすでに損切りラインより下なら始値で売る（本番の定義と同じ）
                _ds = np.minimum(d_sl, hold - 1)
                _osl = oo[np.arange(n), _ds] / op - 1
                _slp = np.minimum(-sl, np.where(np.isfinite(_osl), _osl, -sl)) if sl else 0.0
                pnl = np.where((d_sl <= d_tp) & (d_sl < big), _slp,
                               np.where(d_tp < big, tp, last))
                pnl = np.where(np.isfinite(pnl), pnl, np.nan)
                days = np.minimum(np.minimum(d_tp, d_sl), hold - 1) + 1
                m = np.isfinite(pnl)
                if m.sum() == 0:
                    return None
                return (int(m.sum()), float(np.nanmean(pnl)), float(np.nanmean(pnl) / np.mean(days[m])),
                        float(np.nanquantile(pnl, 0.1)), float(np.mean(d_tp[m] < np.minimum(d_sl[m], big))))

            _bt = bt if len(bt) <= 150000 else bt.sample(150000, random_state=0)
            _rows = [("採用ルール", _paths(t)), ("基準（上昇中の全銘柄）", _paths(_bt))]
            _am = [("illiq_chg", ">=", 2.0), ("gap", ">=", 0.02), ("vol20", ">=", 0.04)]
            if all(cc[0] in q.columns for cc in _am):
                _rows.append(("Amihud急変≥200%×窓≥2%×ボラ≥4%", _paths(dedup_trades(q, apply(q, _am)))))
            # 担当2 12/19 03:25：反発型（決算で売られた上昇株の押し目・5年分 局面20）も並べ、「反発型は損切りなしが良い」が採用ルール以外でも出るかを見る
            _dp = [("disc_ret", "<=", -0.05), ("dd20", "<=", -0.12)]
            if all(cc[0] in q.columns for cc in _dp):
                _rows.append(("決算で売られた上昇株の押し目（決算反応≤-5%×20日高値から≤-12%）", _paths(dedup_trades(q, apply(q, _dp)))))
            md += ["", f"## 利確×損切り×日数の比較（研究③の宿題。情報用：本来は +{TP*100:g}%・-{SL*100:g}%・{HOLD}日）", "",
                   "各セルは 平均損益／1日あたり／下位10%の損。同じ日に両方届いたら損切りが先、損切りの日に始値が損切りラインより下なら始値で売る。", ""]
            for lab_, px_ in _rows:
                if px_ is None or len(px_[0]) == 0:
                    continue
                res = []
                for tp_ in (0.05, 0.10, 0.15, 0.20):
                    for sl_ in (0.05, 0.07, 0.10, None):
                        for hold_ in (3, 5, 10, 20):
                            r_ = _exit(px_, tp_, sl_, hold_)
                            if r_:
                                res.append((tp_, sl_, hold_) + r_)
                if not res:
                    continue
                md += [f"### {lab_}（取引 {res[0][3]} 件）", "",
                       "| 利確 | 損切り | 3日 | 5日 | 10日 | 20日 |", "|---|---|---|---|---|---|"]
                for tp_ in (0.05, 0.10, 0.15, 0.20):
                    for sl_ in (0.05, 0.07, 0.10, None):
                        cells = []
                        for hold_ in (3, 5, 10, 20):
                            rr = [x for x in res if x[0] == tp_ and x[1] == sl_ and x[2] == hold_]
                            cells.append(f"{pct(rr[0][4], 2)}／{pct(rr[0][5], 2)}／{pct(rr[0][6], 1)}" if rr else "-")
                        md.append(f"| +{tp_*100:.0f}% | {('-%g%%' % (sl_*100)) if sl_ else 'なし'} | " + " | ".join(cells) + " |")
                best = sorted(res, key=lambda x: -x[5])[:3]
                md += ["", "- 1日あたりの上位：" + "、".join(
                    f"+{x[0]*100:.0f}%/{('-%g%%' % (x[1]*100)) if x[1] else '損切りなし'}/{x[2]}日 {pct(x[5], 2)}（平均 {pct(x[4], 2)}・下位10% {pct(x[6], 1)}）"
                    for x in best), ""]
        except Exception as e:
            md += ["", f"（利確×損切り×日数の比較に失敗：{e}）"]
    # 日付の効果と銘柄選びの効果：信号が出た日と同じ日に、条件を減らして買った場合（その日に買うこと自体の勝率）
    sd_ = set(pd.to_datetime(t["date"]).dt.normalize())
    md += ["", "## 信号が出た日と同じ日に買った場合（日付の効果と銘柄選びの効果の分離）", "",
           "| 同じ日に買う対象 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
    for lbl_, cs_ in (("流動性条件のみ（全銘柄）", []), ("20日騰落 <= -12% のみ", [["ret20", "<=", -0.12]]),
                      ("製造業のみ", [["mfg", ">=", 1]]), ("採用ルール", conds)):
        tt_ = dedup_trades(q, apply(q, cs_) & pd.to_datetime(q["date"]).dt.normalize().isin(sd_))
        if len(tt_):
            md.append(f"| {lbl_} | {len(tt_)} | {pct(tt_['win'].mean())} | {pct(tt_['pnl'].mean(), 2)} |")
    # 仮説(担当2 27周目)：同じ日の取引はまとめて勝ち負けする（独立ではない）。信号日を単位にしたブートストラップと
    # 1日ずつ外したとき（ジャックナイフ）で、取引数から見た見かけより不確かさが大きくないかを見る（情報用）
    dd_ = t["date"].dt.normalize()
    gd_ = t.groupby(dd_).agg(n=("win", "size"), w=("win", "sum"), p=("pnl", "sum"))
    md += ["", "## 信号日を単位にした不確かさ（同じ日の取引はまとめて当たり外れする）", ""]
    if len(gd_) >= 3:
        rng_ = np.random.default_rng(0)
        nn_, ww_, pp_ = gd_["n"].to_numpy(float), gd_["w"].to_numpy(float), gd_["p"].to_numpy(float)
        bs_w, bs_p = [], []
        for _ in range(2000):
            ix_ = rng_.integers(0, len(gd_), len(gd_))
            bs_w.append(ww_[ix_].sum() / nn_[ix_].sum())
            bs_p.append(pp_[ix_].sum() / nn_[ix_].sum())
        jk_ = [(ww_.sum() - ww_[k]) / (nn_.sum() - nn_[k]) for k in range(len(gd_)) if nn_.sum() > nn_[k]]
        wr_ = float(t["win"].mean())
        se_iid = (wr_ * (1 - wr_) / len(t)) ** 0.5
        md += [f"- 信号日 {len(gd_)} 日・取引 {len(t)} 件。1日あたり最大 {int(nn_.max())} 件（全体の {nn_.max()/nn_.sum()*100:.0f}%）",
               f"- 取引を独立とみなした場合の勝率の95%範囲：{pct(max(0.0, wr_ - 1.96 * se_iid))}〜{pct(min(1.0, wr_ + 1.96 * se_iid))}",
               f"- **信号日を単位にしたブートストラップ（2000回）の勝率**：5%点 {pct(float(np.percentile(bs_w, 5)))}・"
               f"2.5%点 {pct(float(np.percentile(bs_w, 2.5)))}・中央 {pct(float(np.median(bs_w)))}",
               f"- 同 平均損益：5%点 {pct(float(np.percentile(bs_p, 5)), 2)}・中央 {pct(float(np.median(bs_p)), 2)}",
               f"- 1日ずつ外したとき（ジャックナイフ）の勝率：最低 {pct(min(jk_)) if jk_ else '-'}・最高 {pct(max(jk_)) if jk_ else '-'}",
               f"- 信号日を等しく数えた勝率 {pct(float((ww_ / nn_).mean()))}・勝率が8割未満の日 {int(((ww_ / nn_) < 0.8).sum())} 日"]
        ep_ = (pd.Series(gd_.index).diff().dt.days > 30).cumsum().to_numpy()   # 信号日の間が30日より空いたら別の局面
        if ep_.max() >= 2:
            ge_ = pd.DataFrame({"e": ep_, "n": nn_, "w": ww_}).groupby("e").sum()
            en_, ew_ = ge_["n"].to_numpy(float), ge_["w"].to_numpy(float)
            bs_e = []
            for _ in range(2000):
                ix_ = rng_.integers(0, len(ge_), len(ge_))
                bs_e.append(ew_[ix_].sum() / en_[ix_].sum())
            md.append(f"- **局面（{len(ge_)}回）を単位にしたブートストラップの勝率**：5%点 {pct(float(np.percentile(bs_e, 5)))}・"
                      f"中央 {pct(float(np.median(bs_e)))}（局面が少ないほど幅は広い）")
        md += ["",
               "| 信号日 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
        for d_, r_ in gd_.sort_values("n", ascending=False).head(25).iterrows():
            md.append(f"| {d_:%Y-%m-%d} | {int(r_['n'])} | {pct(r_['w'] / r_['n'])} | {pct(r_['p'] / r_['n'], 2)} |")
    else:
        md.append("- 信号日が3日未満のため計算しない")
    # 担当2(38周目)：1日に数十件まとめて信号が出るため、1日あたり上位N件だけ買った場合（資金を1日に集中させない買い方の目安）。
    # 並べ方はすべて判定日 t の終値で確定する値。情報用（採用判定には使わない）
    try:
        _tt = t.copy()
        for col_ in ("ret20", "turn20", "mcap"):
            if col_ not in _tt.columns and col_ in q.columns:
                _tt[col_] = q.loc[t.index, col_].to_numpy()
        md += ["", "## 1日あたり上位N件だけ買った場合（情報用：同じ日に全部買わない場合の目安）", "",
               "| 並べ方 | 1日の上限 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|---|"]
        for lbl_, col_, asc_ in (("20日騰落が大きく下げた順", "ret20", True), ("回転率が高い順", "turn20", False),
                                 ("時価総額が大きい順", "mcap", False)):
            if col_ not in _tt.columns:
                continue
            for n_top in (3, 5, 10):
                s_ = _tt.sort_values(["date", col_], ascending=[True, asc_]).groupby("date").head(n_top)
                if len(s_):
                    md.append(f"| {lbl_} | {n_top}件 | {len(s_)} | {pct(s_['win'].mean())} | {pct(s_['pnl'].mean(), 2)} |")
    except Exception as e:
        md += ["", f"（1日あたり上位N件の集計は失敗：{e}）"]
    # 担当2(44周目)：業種・市場区分は「現在の」上場一覧から付けるため、その後に上場廃止になった銘柄は業種「不明」・区分なしとなり、
    # 製造業・グロース以外・同業種の条件で必ず外れる（生存者の偏り）。業種・区分を使わない条件だけにして、
    # 一覧に無い銘柄の成績が一覧にある銘柄と比べて悪くないかを見る（情報用。採用判定には使わない）
    try:
        _sec_f = {"mkt_seg", "mfg", "is_def"}
        _rc = [c_ for c_ in conds if c_[0] not in _sec_f and not str(c_[0]).startswith("sec")]
        _unk = (q["sector"] == "不明") if "sector" in q.columns else pd.Series(False, index=q.index)
        _ncode_all = q["code"].nunique()
        _ncode_unk = q.loc[_unk, "code"].nunique()
        md += ["", "## 上場一覧に無い銘柄（上場廃止など）の点検（情報用：業種・市場区分は現在の一覧から付けるため）", "",
               f"- 期間中の銘柄 {_ncode_all} のうち、現在の上場一覧に無く業種「不明」となる銘柄 {_ncode_unk}（ETF等を含む）。"
               "これらは採用ルールの製造業・グロース以外・同業種の条件で必ず外れる",
               "- 下の表は採用ルールから業種・市場区分を使う条件を外した版：" + (" かつ ".join(fmt_cond(*c_) for c_ in _rc) or "（なし）"), "",
               "| 対象 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
        _m_rc = apply(q, _rc)
        _on_sd = pd.to_datetime(q["date"]).dt.normalize().isin(sd_)
        for lbl_, mk_ in (("全期間・上場一覧にある銘柄", _m_rc & ~_unk), ("全期間・上場一覧に無い銘柄", _m_rc & _unk),
                          ("採用ルールの信号日・上場一覧にある銘柄", _m_rc & ~_unk & _on_sd),
                          ("採用ルールの信号日・上場一覧に無い銘柄", _m_rc & _unk & _on_sd)):
            tt_ = dedup_trades(q, mk_)
            md.append(f"| {lbl_} | {len(tt_)} | {pct(tt_['win'].mean()) if len(tt_) else '-'} | "
                      f"{pct(tt_['pnl'].mean(), 2) if len(tt_) else '-'} |")
        # 保有中に値が途切れた取引（勝ち負けが付かず集計から落ちる）：業種・区分を外した版の条件で
        _nowin = int((_m_rc & q["win"].isna() & (pd.to_datetime(q["date"]) < pd.to_datetime(q["date"]).max() - pd.Timedelta(days=40))).sum())
        md.append(f"- 同じ条件で、最終日より40日以上前なのに勝ち負けが付かない（保有中に値が途切れた）行：{_nowin}")
    except Exception as e:
        md += ["", f"（上場一覧に無い銘柄の点検は失敗：{e}）"]
    # 相場の状態別：市場全体の下げの長さ・深さで分けた成績（長い下げ相場でも効くか）
    md += ["", "## 相場の状態別（市場全体の下げの長さ・深さ）", "", "| 区分 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|"]
    for f_, cuts, unit in (("mkt_hi_days", [-1, 10, 30, 60, 1e9], "日"), ("mkt_dd120", [-1, -0.2, -0.1, -0.05, 1], ""),
                           ("mkt_dd60", [-1, -0.15, -0.10, -0.05, 1], "")):
        if f_ not in q.columns:
            continue
        v_ = q.loc[t.index, f_]
        for lo_, hi_ in zip(cuts[:-1], cuts[1:]):
            g_ = t[(v_ > lo_) & (v_ <= hi_)]
            if len(g_):
                rng_ = (f"{lo_ + 1:g}〜{hi_:g}{unit}" if unit else f"{lo_*100:+.0f}%〜{hi_*100:+.0f}%").replace("1e+09", "")
                md.append(f"| {LABEL.get(f_, f_)} {rng_} | {len(g_)} | {pct(g_['win'].mean())} | {pct(g_['pnl'].mean(), 2)} |")
    # 独立した局面ごと：信号日の間が30暦日より空いたら別の局面とみなす（同じ局面の取引は独立な試行ではない）
    ds = t.sort_values("date")
    ep = (ds["date"].diff().dt.days.fillna(0) > 30).cumsum()
    eps = ds.groupby(ep).agg(start=("date", "min"), end=("date", "max"), n=("win", "size"), win=("win", "mean"), pnl=("pnl", "mean"))
    md += ["", "## 独立した局面ごと（信号日の間が30日より空いたら別の局面）", "",
           f"- 局面の数 {len(eps)} ／ 局面を等しく数えた勝率 {pct(eps['win'].mean())} ／ 平均損益 {pct(eps['pnl'].mean(), 2)} ／ "
           f"勝率50%未満の局面 {int((eps['win'] < 0.5).sum())}", "",
           "| 開始 | 終了 | 取引数 | 勝率 | 平均損益 |", "|---|---|---|---|---|"]
    for r in eps.itertuples():
        md.append(f"| {r.start.date()} | {r.end.date()} | {r.n} | {pct(r.win)} | {pct(r.pnl, 2)} |")
    # 銘柄の集中
    cc = t["code"].value_counts()
    md += ["", "## 銘柄の集中", "",
           f"- 銘柄数 {len(cc)} ／ 最多銘柄 {cc.index[0]} が {cc.iloc[0]} 回（{cc.iloc[0]/len(t)*100:.0f}%）／ "
           f"上位10銘柄で {cc.iloc[:10].sum()/len(t)*100:.0f}%"]
    if "sector" in q.columns:
        sec = q.loc[t.index, "sector"].value_counts()
        md.append("- 業種の上位：" + "、".join(f"{s} {n}回" for s, n in sec.head(5).items()))
        # 担当2(46周目)：「製造業」が業種のつまみ食いでないか。製造業の条件を外した版で業種ごとの成績を出す
        # （製造業の中で勝率がそろい、製造業以外が一様に低ければ意味のある条件。製造業の中でばらつけば偶然の疑い）。情報用
        try:
            _nm = [c_ for c_ in conds if c_[0] != "mfg"]
            if len(_nm) < len(conds):
                _tm = dedup_trades(q, apply(q, _nm))
                _tm = _tm.assign(sector=q.loc[_tm.index, "sector"].to_numpy(), mfg=q.loc[_tm.index, "mfg"].to_numpy(),
                                 dd_=pd.to_datetime(_tm["date"]).dt.normalize())
                _g = _tm.groupby("sector").agg(n=("win", "size"), w=("win", "mean"), p=("pnl", "mean"),
                                               m=("mfg", "max"), d=("dd_", "nunique")).sort_values("n", ascending=False)
                md += ["", "## 業種別の成績（製造業の条件を外した版。情報用）", "",
                       f"- 製造業の条件を外した版：{len(_tm)}件 {pct(_tm['win'].mean())}。うち製造業 {int((_tm['mfg'] == 1).sum())}件 "
                       f"{pct(_tm.loc[_tm['mfg'] == 1, 'win'].mean())}・製造業以外 {int((_tm['mfg'] != 1).sum())}件 "
                       f"{pct(_tm.loc[_tm['mfg'] != 1, 'win'].mean())}", "",
                       "| 業種 | 製造業 | 取引数 | 信号日数 | 勝率 | 平均損益 |", "|---|---|---|---|---|---|"]
                md += [f"| {s_} | {'○' if r_['m'] == 1 else ''} | {int(r_['n'])} | {int(r_['d'])} | {pct(r_['w'])} | {pct(r_['p'], 2)} |"
                       for s_, r_ in _g[_g["n"] >= 3].head(25).iterrows()]
        except Exception as e:
            md += ["", f"（業種別の成績の集計は失敗：{e}）"]
        # 担当2(170周目)：急落買いの系統の業種の偏りは「業種そのものの強さ」か「どの日にどの業種が崩れたか」か。
        # 業種ごとの勝率と、同じ信号日の中でのその業種と他業種の勝率の差（日数で均等）を並べる。情報用
        try:
            _fam = [("採用ルール", conds),
                    ("芯（≤-10%×同業種急落×急落業種数≥5×大陰線≥3）",
                     [["ret20", "<=", -0.1], ["sec_crash", ">=", 0.15], ["crash_sec_n", ">=", 5], ["big_dn20", ">=", 3]]),
                    ("土台（≤-15%×グロース以外×同業種急落）",
                     [["ret20", "<=", -0.15], ["mkt_seg", "<=", 2], ["sec_crash", ">=", 0.15]])]
            _out = []
            for _lbl, _cs in _fam:
                if any(c_[0] not in q.columns for c_ in _cs):
                    continue
                _t = dedup_trades(q, apply(q, _cs))
                if len(_t) < 30:
                    continue
                _t = _t.assign(sector=q.loc[_t.index, "sector"].to_numpy(), dd_=pd.to_datetime(_t["date"]).dt.normalize())
                _g = _t.groupby("sector").agg(n=("win", "size"), w=("win", "mean"), d=("dd_", "nunique")).sort_values("n", ascending=False)
                _eq = _g.loc[_g["n"] >= 5, "w"].mean()
                _out += ["", f"### {_lbl}：{len(_t)}件 {pct(_t['win'].mean())}、業種数 {len(_g)}、業種均等（5件以上の業種）{pct(_eq)}", "",
                         "| 業種 | 取引数 | 信号日数 | 勝率 | 同じ日の他業種との差（日数均等） | 比べた日数 |", "|---|---|---|---|---|---|"]
                for _s, _r in _g.head(8).iterrows():
                    _x = _t.assign(me=_t["sector"] == _s).groupby(["dd_", "me"])["win"].mean().unstack()
                    _x = _x.dropna() if (True in _x.columns and False in _x.columns) else _x.iloc[0:0]
                    _df = (_x[True] - _x[False]).mean() * 100 if len(_x) else float("nan")
                    _out.append(f"| {_s} | {int(_r['n'])} | {int(_r['d'])} | {pct(_r['w'])} | "
                                f"{'' if len(_x) == 0 else f'{_df:+.1f}pt'} | {len(_x)} |")
            if _out:
                md += ["", "## 業種の偏りは同じ信号日の中でも残るか（担当2・170周目。情報用：差が小さければ業種の偏りは買う日の偏り）"] + _out
        except Exception as e:
            md += ["", f"（業種の偏りの集計は失敗：{e}）"]

    def row(lbl, r):
        sp = r.get("splits") or []
        return (f"| {lbl} | {r.get('n', 0)} | {pct(r.get('win'))} | {pct(r.get('pnl'), 2)} | "
                + " / ".join(f"{s['n']}:{pct(s['win'])}" for s in sp) + " |")
    md += ["", "## 条件を1つずつ外したとき", "",
           "| 外した条件 | 取引数 | 勝率 | 平均損益 | 各期間(取引数:勝率) |", "|---|---|---|---|---|",
           row("（外さない）", evaluate(q, conds, edges))]
    for i, c in enumerate(conds):
        md.append(row(fmt_cond(*c), evaluate(q, conds[:i] + conds[i + 1:], edges)))
    # 担当2：条件の効き目が「少数の取引の入れ替わり」だけで出ていないか（同一銘柄の重複除外で買う日がずれる分も含む）
    try:
        def _keys(d):
            return list(zip(d["code"].astype(str), pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")))
        kt = set(_keys(t))
        md += ["", "## 条件ごとの取引の入れ替わり（その条件を外した版との差）", "",
               "条件を外すと増える取引（＝その条件が除いた取引）と、外すと消える取引（＝同一銘柄の重複除外で買う日がずれて"
               "その条件があるときだけ現れる取引）。入れ替わりが数件だけで勝率差が大きい条件は、少数の取引による偶然の疑い。", "",
               "| 条件 | 除いた取引 | その勝率 | その平均損益 | 条件があるときだけの取引 | その勝率 | 外した版との勝率差 |",
               "|---|---|---|---|---|---|---|"]
        small = []
        for i, c in enumerate(conds):
            t2 = dedup_trades(q, apply(q, conds[:i] + conds[i + 1:]))
            k2 = set(_keys(t2))
            rem = t2[[k not in kt for k in _keys(t2)]]
            add = t[[k not in k2 for k in _keys(t)]]
            dwin = (t["win"].mean() - t2["win"].mean()) * 100 if len(t2) else float("nan")
            md.append(f"| {fmt_cond(*c)} | {len(rem)} | {pct(rem['win'].mean()) if len(rem) else '-'} | "
                      f"{pct(rem['pnl'].mean(), 2) if len(rem) else '-'} | {len(add)} | "
                      f"{pct(add['win'].mean()) if len(add) else '-'} | {dwin:+.1f}pt |")
            if 0 < len(rem) + len(add) <= 12:
                small.append((c, rem, add))
        for c, rem, add in small:
            md += ["", f"- 入れ替わりが少ない条件：{fmt_cond(*c)}（除いた {len(rem)} 件・現れた {len(add)} 件）", "",
                   "| 区分 | 信号日 | 銘柄 | 勝ち | 損益 |", "|---|---|---|---|---|"]
            for lbl, d in (("除いた", rem), ("現れた", add)):
                for _, r in d.sort_values("date").iterrows():
                    md.append(f"| {lbl} | {pd.Timestamp(r['date']).date()} | {r['code']} | {int(r['win'])} | {pct(r['pnl'], 2)} |")
    except Exception as e:  # 情報用の出力なので失敗しても本体は止めない
        md += ["", f"（取引の入れ替わりの点検は失敗：{e}）"]
    # 担当2 71周目：条件の効き目を「買う日の選別」と「同じ日の中での銘柄選び」に分ける（情報用）
    try:
        md += ["", "## 同じ日の中での条件の効き（買う日の選別か、銘柄選びか。情報用）", "",
               "その条件を外した版の取引を、条件を満たす／満たさないに分け、同じ信号日の中で勝率を比べる"
               "（日ごとの差を、その日の少ない側の件数で重みづけ）。全体の差が大きく同日の差が小さい条件は、"
               "主に「良い日を選ぶ」役で、独立した局面の数を減らしている。相場全体の値の条件は同じ日に差が出ないため「-」。", "",
               "| 条件 | 外した版の取引 | 満たす取引の勝率 | 満たさない取引の勝率 | 全体の差 | 同じ日の中の差 | 比べた日数 | 上回った日の割合 |",
               "|---|---|---|---|---|---|---|---|"]
        for i, (f, op, th) in enumerate(conds):
            t2 = dedup_trades(q, apply(q, conds[:i] + conds[i + 1:]))
            if t2.empty:
                continue
            v = q.loc[t2.index, f]
            inn = (v >= th) if op == ">=" else (v <= th) if op == "<=" else (v == th)
            t2 = t2.assign(inn=inn.values)
            a_, b_ = t2[t2["inn"]], t2[~t2["inn"]]
            g_ = t2.groupby(["date", "inn"])["win"].agg(["size", "mean"]).unstack()
            g_ = g_.dropna() if all((k_, b2) in g_.columns for k_ in ("size", "mean") for b2 in (True, False)) else g_.iloc[0:0]
            if len(g_):
                w_ = np.minimum(g_[("size", True)], g_[("size", False)])
                d_ = g_[("mean", True)] - g_[("mean", False)]
                sd_, up_ = f"{float((d_ * w_).sum() / w_.sum()) * 100:+.1f}pt", f"{float((d_ > 0).mean()) * 100:.0f}%"
            else:
                sd_, up_ = "-", "-"
            md.append(f"| {fmt_cond(f, op, th)} | {len(t2)} | {pct(a_['win'].mean()) if len(a_) else '-'} | "
                      f"{pct(b_['win'].mean()) if len(b_) else '-'} | "
                      f"{(format((a_['win'].mean() - b_['win'].mean()) * 100, '+.1f') + 'pt') if len(a_) and len(b_) else '-'} | "
                      f"{sd_} | {len(g_)} | {up_} |")
    except Exception as e:  # 情報用の出力なので失敗しても本体は止めない
        md += ["", f"（同じ日の中での条件の効きの点検は失敗：{e}）"]
    md += ["", "## 閾値を少しずらしたとき（崖のように急に悪化するなら偶然の疑い）", "",
           "| 条件 → ずらした値 | 取引数 | 勝率 | 平均損益 | 各期間(取引数:勝率) |", "|---|---|---|---|---|"]
    for i, (f, op, th) in enumerate(conds):
        for v in _shift_variants(f, op, th):
            cs = conds[:i] + [[f, op, v]] + conds[i + 1:]
            md.append(row(f"{fmt_cond(f, op, th)} → {fmt_cond(f, op, v)}", evaluate(q, cs, edges)))
    # 担当2：閾値を緩めると勝率が大きく下がる場合、増えた取引がどの信号日から来たか（相場全体の値の条件は日付ごとに丸ごと出入りする）
    try:
        kt2 = set(zip(t["code"].astype(str), t["date"].dt.strftime("%Y-%m-%d")))
        cliff = []
        for i, (f, op, th) in enumerate(conds):
            for v in _shift_variants(f, op, th):
                t2 = dedup_trades(q, apply(q, conds[:i] + [[f, op, v]] + conds[i + 1:]))
                if len(t2) <= len(t):
                    continue
                d2 = pd.to_datetime(t2["date"]).dt.strftime("%Y-%m-%d")
                extra = t2[[k not in kt2 for k in zip(t2["code"].astype(str), d2)]]
                if len(extra) >= 5 and extra["win"].mean() < t["win"].mean() - 0.1:
                    cliff.append((f"{fmt_cond(f, op, th)} → {fmt_cond(f, op, v)}", extra))
        md += ["", "## 閾値を緩めたときに増える取引の中身（増えた取引の勝率が採用ルールより10pt以上低いもの）", "",
               "増えた取引が少数の信号日に集中していれば、閾値はその日を外すために選ばれた形（偶然の疑い）。"
               "多くの日に散らばっていれば、閾値に意味がある可能性が高い。同じ局面の数日前の日が増える場合は、買う時機が早すぎることを表す。", ""]
        if not cliff:
            md.append("- 該当なし（どの条件も、緩めて増える取引の勝率は採用ルールとの差10pt以内）")
        for lbl, ex in cliff:
            g = ex.groupby(pd.to_datetime(ex["date"]).dt.strftime("%Y-%m-%d")).agg(
                n=("win", "size"), win=("win", "mean"), pnl=("pnl", "mean")).sort_values("n", ascending=False)
            md.append(f"- {lbl}：増えた取引 {len(ex)} 件・勝率 {pct(ex['win'].mean())}・平均損益 {pct(ex['pnl'].mean(), 2)}・"
                      f"信号日 {len(g)} 日（最多の日に {g['n'].iloc[0] / len(ex) * 100:.0f}%）："
                      + "、".join(f"{d} {int(r['n'])}件 {pct(r['win'])}" for d, r in g.head(6).iterrows()))
    except Exception as e:  # 情報用
        md += ["", f"（閾値を緩めたときの中身の点検は失敗：{e}）"]
    # 条件を減らした簡単な版：外しても勝率が最も下がらない条件から順に1つずつ外していく（どの条件が勝率を支えているか）
    def weeks(cs):
        tt = dedup_trades(q, apply(q, cs))
        return int(pd.to_datetime(tt["date"]).dt.to_period("W").nunique()) if len(tt) else 0
    md += ["", "## 条件を減らした簡単な版（勝率への影響が小さい条件から順に外す）", "",
           "| 外した条件（累積） | 残りの条件数 | 取引数 | 取引のあった週 | 勝率 | 平均損益 | 各期間(取引数:勝率) |",
           "|---|---|---|---|---|---|---|"]
    cur = list(conds)
    core3 = None
    r0 = evaluate(q, cur, edges)
    md.append(f"| （元のルール） | {len(cur)} | {r0.get('n', 0)} | {weeks(cur)} | {pct(r0.get('win'))} | {pct(r0.get('pnl'), 2)} | "
              + " / ".join(f"{s['n']}:{pct(s['win'])}" for s in r0.get("splits") or []) + " |")
    while len(cur) > 1:
        best = None
        for i in range(len(cur)):
            cs = cur[:i] + cur[i + 1:]
            r = evaluate(q, cs, edges)
            if best is None or (r.get("win") or 0) > (best[1].get("win") or 0):
                best = (i, r, cs)
        i, r, cs = best
        md.append(f"| {fmt_cond(*cur[i])} | {len(cs)} | {r.get('n', 0)} | {weeks(cs)} | {pct(r.get('win'))} | {pct(r.get('pnl'), 2)} | "
                  + " / ".join(f"{s['n']}:{pct(s['win'])}" for s in r.get("splits") or []) + " |")
        cur = cs
        if len(cur) == 3:
            core3 = list(cur)
    # 簡単な3条件版に1条件ずつ足したとき：局面（週）を減らさずに勝率を上げる条件はどれか（要因別の成績の上位150条件から）
    if singles and core3:
        rc = evaluate(q, core3, edges)
        wc = weeks(core3)
        used = {c[0] for c in core3}
        rows3 = []
        for sg in [x["cond"] for x in singles[:150]]:
            if sg[0] in used:
                continue
            cs = core3 + [list(sg)]
            r = evaluate(q, cs, edges)
            sp = r.get("splits") or []
            if r.get("n", 0) >= 300 and all(x["n"] >= 30 and (x["pnl"] or -1) > 0 for x in sp):
                rows3.append((r["win"], r["n"], weeks(cs), min(x["win"] for x in sp), fmt_cond(*sg)))
        rows3.sort(key=lambda x: -x[0])
        md += ["", f"## 簡単な3条件版に1条件ずつ足したとき（取引300件以上・各期間30件以上・損益プラスのもの、上位30）", "",
               f"3条件版：{' かつ '.join(fmt_cond(*c) for c in core3)} → 勝率 {pct(rc.get('win'))} 取引数 {rc.get('n', 0)} 週 {wc}", "",
               "| 足した条件 | 勝率 | 取引数 | 取引のあった週 | 最悪期間の勝率 |", "|---|---|---|---|---|"]
        md += [f"| {lbl} | {pct(w)} | {n} | {wk_} | {pct(mn)} |" for w, n, wk_, mn, lbl in rows3[:30]]
    # 担当2(114周目)：採用ルールは局面5回だけで 100%。簡単な3条件版の局面のうち、採用ルールが「拾った局面」と「拾わなかった局面」の
    # 成績を並べる。拾わなかった局面がそろって負けているなら、足した条件は主に「勝った局面を選ぶ」役（日付のつまみ食いの疑い）。
    # 拾わなかった局面にも勝ちが多いなら、足した条件は件数を絞っただけ。情報用（passes() には使わない）
    if core3:
        try:
            t3 = dedup_trades(q, apply(q, core3)).copy()
            t3["date"] = pd.to_datetime(t3["date"])
            t3 = t3.sort_values("date")
            ep3 = (t3["date"].diff().dt.days.fillna(0) > 30).cumsum()
            e3 = t3.groupby(ep3).agg(start=("date", "min"), end=("date", "max"), n=("win", "size"),
                                     win=("win", "mean"), pnl=("pnl", "mean"))
            ad_ = t["date"].to_numpy()
            e3["n_adopt"] = [int(((ad_ >= r_.start) & (ad_ <= r_.end)).sum()) for r_ in e3.itertuples()]
            pk_, sk_ = e3[e3["n_adopt"] > 0], e3[e3["n_adopt"] == 0]
            md += ["", "## 簡単な3条件版の局面のうち、採用ルールが拾った局面と拾わなかった局面（情報用）", "",
                   "拾わなかった局面がそろって負けていれば、残りの条件は「勝った局面を選ぶ」役（日付のつまみ食いの疑い）。"
                   "拾わなかった局面でも勝ちが多ければ、残りの条件は件数を絞っただけ。", "",
                   f"- 3条件版の局面 {len(e3)} 回（局面を等しく数えた勝率 {pct(e3['win'].mean())}）",
                   f"- 採用ルールが拾った局面 {len(pk_)} 回：3条件版の取引 {int(pk_['n'].sum())} 件・局面均等の勝率 "
                   f"{pct(pk_['win'].mean() if len(pk_) else None)}・取引の勝率 {pct((pk_['win'] * pk_['n']).sum() / pk_['n'].sum() if len(pk_) else None)}",
                   f"- 拾わなかった局面 {len(sk_)} 回：3条件版の取引 {int(sk_['n'].sum())} 件・局面均等の勝率 "
                   f"{pct(sk_['win'].mean() if len(sk_) else None)}・取引の勝率 {pct((sk_['win'] * sk_['n']).sum() / sk_['n'].sum() if len(sk_) else None)}"
                   f"・勝率50%未満の局面 {int((sk_['win'] < 0.5).sum())} 回", "",
                   "| 開始 | 終了 | 3条件版の取引数 | 勝率 | 平均損益 | 採用ルールの取引数 |", "|---|---|---|---|---|---|"]
            for r_ in e3.sort_values("n", ascending=False).head(40).sort_values("start").itertuples():
                md.append(f"| {r_.start.date()} | {r_.end.date()} | {r_.n} | {pct(r_.win)} | {pct(r_.pnl, 2)} | {r_.n_adopt} |")
        except Exception as e:
            md += ["", f"（3条件版の局面の集計は失敗：{e}）"]
    # seeds の局面集中（勝率が高くても少数の局面に偏っていないか）
    try:
        seeds = json.load(open(os.path.join(RDIR, "seeds.json"), encoding="utf-8")).get("seeds", [])
    except Exception:
        seeds = []
    srows = []
    # 担当2(45周目)：seeds は手元の速報データ（QUICK_FROM 以降の約8か月）で見つけたもの。5年分の勝率にはその期間も含まれるので、
    # 速報に使っていない期間（QUICK_FROM より前）だけの勝率を別に出す＝見つけた期間の外でも効くか（情報用。採用判定には使わない）
    oos_rows = []
    # 担当3 18周目：seeds が採用されない理由（情報用。passes() と同じ順に判定するだけで、採用の判定には使わない）
    try:
        rch_ = evaluate(q, conds, edges)
    except Exception:
        rch_ = None

    def _why(res_, ch_):
        if res_["n"] < MIN_N:
            return f"取引数{res_['n']}<{MIN_N}"
        sp_ = res_["splits"]
        lo_ = [str(i + 1) for i, x in enumerate(sp_) if x["n"] < MIN_N_SPLIT]
        if lo_:
            return "期間" + "・".join(lo_) + f"の件数<{MIN_N_SPLIT}"
        if any(x["pnl"] is None or x["pnl"] <= 0 for x in sp_):
            return "損益マイナスの期間あり"
        if not ch_ or not ch_.get("splits"):
            return "-"
        if res_["win"] < ch_["win"] + 0.01:
            return "勝率が採用ルール+1pt未満"
        if min(x["win"] for x in sp_) <= min(x["win"] for x in ch_["splits"]):
            return "最悪期間の勝率が採用ルール以下"
        return "基準内"

    # 担当3 2026-12-16：推奨は20日ボラ0.8〜4%の銘柄だけから選ぶので、seeds の取引をその幅の内と外に分けた5年分（情報用）
    def _volsplit(tt_):
        try:
            if "vol20" not in q.columns or "idx" not in tt_.columns:
                return None
            v_ = q.loc[tt_["idx"].values, "vol20"].to_numpy(float)
            inn = (v_ >= 0.008) & (v_ <= 0.04)
            out_ = []
            for m_ in (inn, ~inn):
                s_ = tt_[m_]
                out_.append((int(len(s_)), float(s_["win"].mean()) if len(s_) else None,
                             float(s_["pnl"].mean()) if len(s_) else None,
                             float(s_["pnl"].quantile(0.1)) if len(s_) >= 10 else None,
                             int(pd.to_datetime(s_["date"]).dt.normalize().nunique()) if len(s_) else 0))
            return out_
        except Exception:
            return None
    for s in seeds:
        cs = [list(c) for c in s.get("conds", [])]
        tt = dedup_trades(q, apply(q, cs))
        if len(tt) < 30:
            continue
        spl_ = []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            s_ = tt[(tt["date"] >= a_) & (tt["date"] < b_)]
            spl_.append({"n": int(len(s_)), "win": float(s_["win"].mean()) if len(s_) else None,
                         "pnl": float(s_["pnl"].mean()) if len(s_) else None})
        spt_ = " / ".join(f"{x['n']}:{pct(x['win'])}" for x in spl_)
        # 担当2 2026-12-18：各期間の取引が何局面・何信号日から来ているか（「3期間とも30件以上」が1局面の大量の信号だけで満たされていないかの目安。情報用）
        _epl = []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            _d2 = pd.to_datetime(tt.loc[(tt["date"] >= a_) & (tt["date"] < b_), "date"]).dt.normalize().drop_duplicates().sort_values()
            _epl.append(f"{int((_d2.diff().dt.days.fillna(0) > 30).sum() + 1) if len(_d2) else 0}({len(_d2)})")
        why_ = _why({"n": int(len(tt)), "win": float(tt["win"].mean()), "splits": spl_}, rch_)
        dd = pd.to_datetime(tt["date"]).sort_values()
        epn = int((dd.diff().dt.days.fillna(0) > 30).sum() + 1)
        wk = dd.dt.to_period("W").value_counts()
        qw = tt.groupby(pd.to_datetime(tt["date"]).dt.to_period("Q"))["win"].agg(["mean", "size"])
        qw5 = qw[qw["size"] >= 5]
        # 仮説(担当2 30周目)：信号日を単位にしたブートストラップ（500回）の勝率の5%点＝同じ日の重なりを考えた悪い側の勝率
        gdw = tt.groupby(pd.to_datetime(tt["date"]).dt.normalize())["win"].agg(["sum", "size"])
        b5 = None
        if len(gdw) >= 3:
            rs_ = np.random.default_rng(0)
            sw_, sn_ = gdw["sum"].to_numpy(float), gdw["size"].to_numpy(float)
            ix_ = rs_.integers(0, len(gdw), (500, len(gdw)))
            b5 = float(np.percentile(sw_[ix_].sum(1) / sn_[ix_].sum(1), 5))
        # 担当2 110周目：信号日の数・信号日を等しく数えた勝率・最多の1日が占める割合（件数の多い当たり日への依存。情報用）
        _dm = gdw["sum"] / gdw["size"]
        srows.append((tt["win"].mean(), len(tt), tt["pnl"].mean(), wk.size, wk.iloc[:3].sum() / len(tt), epn,
                      " かつ ".join(fmt_cond(*c) for c in cs), qw["mean"].mean(), len(qw),
                      (qw5["mean"].min() if len(qw5) else None), b5, spt_, why_,
                      len(gdw), float(_dm.mean()), float(gdw["size"].max() / len(tt)), cs, _volsplit(tt), " / ".join(_epl)))
        _is = pd.to_datetime(tt["date"]) >= QUICK_FROM
        oos_rows.append((float(tt["win"].mean()), len(tt), int((~_is).sum()),
                         float(tt.loc[~_is, "win"].mean()) if (~_is).any() else None, int(_is.sum()),
                         float(tt.loc[_is, "win"].mean()) if _is.any() else None, " かつ ".join(fmt_cond(*c) for c in cs),
                         tuple(sorted({re.split(r" (?:>=|<=) ", fmt_cond(*c))[0] for c in cs}))))   # 担当3 73周目：条件別の集計用
    if srows:
        srows.sort(key=lambda x: -x[0])
        md += ["", f"## seeds の局面集中（取引30件以上の {len(srows)} 個、勝率の高い順）", "",
               "（四半期の勝率＝取引のあった四半期を1つずつ等しく数えた勝率、最悪の四半期＝取引5件以上の四半期で最も低い勝率、"
               "信号日単位5%点＝信号日を単位にしたブートストラップ500回の勝率の5%点、"
               "信号日均等の勝率＝信号日ごとの勝率を等しく数えた平均、最多の1日の割合＝取引が最も多い信号日が全取引に占める割合、"
               "各期間の局面数(信号日数)＝3期間それぞれの取引が何局面（信号日の間が30日超で別）・何信号日から来ているか）", "",
               "| 勝率 | 取引数 | 平均損益 | 週数 | 上位3週の割合 | 局面の数 | 四半期の勝率 | 四半期数 | 最悪の四半期 | 信号日単位5%点 | 条件 | 各期間(取引数:勝率) | 採用されない理由 | 信号日数 | 信号日均等の勝率 | 最多の1日の割合 | 各期間の局面数(信号日数) |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {pct(w)} | {n} | {pct(p, 2)} | {wkn} | {t3*100:.0f}% | {e} | {pct(qm)} | {qn} | {pct(qmin)} | {pct(b5)} | {lbl} | {spt} | {why} | {nd} | {pct(dw)} | {d1*100:.0f}% | {_r[18] if len(_r) > 18 else '-'} |"
               for _r in srows for w, n, p, wkn, t3, e, lbl, qm, qn, qmin, b5, spt, why, nd, dw, d1, *_ in [_r]]
        # 担当2 118周目：局面が多くても勝率が保たれる版（採用基準 passes() とは別の見方。情報用）。
        # 採用ルールは局面が少ないので、局面・信号日が多く、信号日を等しく数えても高い seeds を並べて比べる
        try:
            _wide = sorted([r for r in srows if r[13] >= 30 and r[5] >= 7], key=lambda r: -r[14])[:20]
            _ad = t.groupby(t["date"].dt.normalize())["win"].mean()
            md += ["", "## 局面が多くても勝率が保たれる seeds（信号日30日以上・局面7回以上、信号日均等の勝率の高い順、上位20。情報用）", "",
                   f"比べる相手：採用ルール 勝率 {pct(t['win'].mean())} n={len(t)}・信号日 {len(_ad)} 日・局面 {len(eps)} 回・"
                   f"信号日均等の勝率 {pct(float(_ad.mean()))}。採用基準（全体勝率が採用ルール+1pt以上）とは別の見方で、"
                   "将来の新しい局面での勝率の目安としては、局面の多い版の方が当てになりやすい。", "",
                   "| 信号日均等の勝率 | 勝率 | 取引数 | 信号日数 | 局面の数 | 最悪の四半期 | 平均損益 | 条件 |", "|---|---|---|---|---|---|---|---|"]
            md += [f"| {pct(r[14])} | {pct(r[0])} | {r[1]} | {r[13]} | {r[5]} | {pct(r[9])} | {pct(r[2], 2)} | {r[6]} |" for r in _wide]
            # 担当2 120周目：上位3つの年別・局面別（局面の多い版が特定の年だけで勝っていないか。情報用）
            for k_, r in enumerate(_wide[:3], 1):
                tw_ = dedup_trades(q, apply(q, r[16])).copy()
                tw_["date"] = pd.to_datetime(tw_["date"])
                yr_ = tw_.groupby(tw_["date"].dt.year).agg(n=("win", "size"), w=("win", "mean"), p=("pnl", "mean"))
                tw_ = tw_.sort_values("date")
                ep_ = tw_.groupby((tw_["date"].diff().dt.days.fillna(0) > 30).cumsum()).agg(
                    s=("date", "min"), e=("date", "max"), n=("win", "size"), w=("win", "mean"))
                md += ["", f"- 上位{k_}（{pct(r[14])}・局面{r[5]}回）の年別：" + "、".join(
                           f"{y} {int(g.n)}件 {pct(g.w)}" for y, g in yr_.iterrows()),
                       f"  - 局面別：" + "、".join(f"{g.s:%Y-%m}〜{g.e:%m} {int(g.n)}件 {pct(g.w)}" for g in ep_.itertuples())]
        except Exception as e:
            md += ["", f"（局面の多い seeds の集計は失敗：{e}）"]
        # 担当2 133周目：銘柄を2群（コードの文字の和の偶奇）に分けたときの成績（情報用）。
        # 条件が銘柄の性質を捉えていれば両群でそろう。片方の群だけ高ければ、少数の銘柄のつまみ食いの疑い
        try:
            _wide2 = sorted([r for r in srows if r[13] >= 30 and r[5] >= 7], key=lambda r: -r[14])[:20]
            def _grp(cs_):
                tg_ = dedup_trades(q, apply(q, cs_))
                g_ = tg_["code"].astype(str).map(lambda c: sum(map(ord, c)) % 2).to_numpy()
                a_, b_ = tg_[g_ == 0], tg_[g_ == 1]
                return a_, b_
            hrow = []
            for lbl_, cs_ in [("採用ルール", conds)] + [(r[6], r[16]) for r in _wide2]:
                a_, b_ = _grp(cs_)
                if len(a_) and len(b_):
                    hrow.append(f"| {len(a_)} | {pct(a_['win'].mean())} | {len(b_)} | {pct(b_['win'].mean())} | "
                                f"{(a_['win'].mean() - b_['win'].mean()) * 100:+.1f}pt | {a_['code'].nunique()} / {b_['code'].nunique()} | {lbl_} |")
            if hrow:
                md += ["", "## 銘柄を2群に分けたとき（コードの文字の和の偶奇。採用ルールと局面の多い seeds 上位20。情報用）", "",
                       "条件が銘柄の性質を捉えていれば両群の勝率はそろう（取引数による誤差の目安：各群100件で±5pt程度）。", "",
                       "| 群A 取引数 | 群A 勝率 | 群B 取引数 | 群B 勝率 | 差 | 銘柄数 A/B | 条件 |", "|---|---|---|---|---|---|---|"] + hrow
        except Exception as e:
            md += ["", f"（銘柄を2群に分けた集計は失敗：{e}）"]
    try:
        _vr = [r for r in srows if len(r) > 17 and r[17] and r[1] >= 300 and r[5] >= 10 and r[17][0][0] >= 30]
        if _vr:
            _vr.sort(key=lambda r: -(r[17][0][2] or -9))
            md += ["", f"## 推奨のボラの幅（20日ボラ0.8〜4%）の内と外に分けた seeds（取引300件以上・局面10回以上で、幅の内に30件以上の {len(_vr)} 個、幅の内の平均損益の高い順 上位25。情報用・担当3）", "",
                   "推奨は20日ボラ0.8〜4%の銘柄だけから選ぶ。5年分で強い seeds でも、その幅の内の取引が少ない・成績が悪いなら推奨には効かない。", "",
                   "| 幅の内 取引数 | 勝率 | 平均損益 | 下位10% | 信号日 | 幅の外 取引数 | 勝率 | 平均損益 | 下位10% | 全体の平均損益 | 局面 | 条件 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            md += [f"| {a[0]} | {pct(a[1])} | {pct(a[2], 2)} | {pct(a[3], 1)} | {a[4]} | {b[0]} | {pct(b[1])} | {pct(b[2], 2)} | {pct(b[3], 1)} | {pct(r[2], 2)} | {r[5]} | {r[6]} |"
                   for r in _vr[:25] for a, b in [r[17]]]
            _d = [r[17][0][2] - r[17][1][2] for r in _vr if r[17][1][0] >= 30 and r[17][0][2] is not None and r[17][1][2] is not None]
            if _d:
                md += ["", f"- 両方に30件以上の {len(_d)} 個で、幅の内 − 幅の外 の平均損益の差の中央値 {np.median(_d) * 100:+.2f}pt、"
                           f"幅の内の方が高い割合 {np.mean(np.array(_d) > 0) * 100:.0f}%"]
    except Exception as e:
        md += ["", f"（ボラの幅の集計は失敗：{e}）"]
    try:
        _ct = dedup_trades(q, apply(q, conds))
        _ci = pd.to_datetime(_ct["date"]) >= QUICK_FROM
        _ok = [r for r in oos_rows if r[2] >= 30 and r[4] >= 10]
        md += ["", f"## 速報に使った期間を除いた成績（seeds を見つけた手元データ {QUICK_FROM:%Y-%m-%d} 以降を除く。情報用）", "",
               f"- 採用ルール：除いた期間 {int((~_ci).sum())}件 {pct(_ct.loc[~_ci, 'win'].mean() if (~_ci).any() else None)} ／ "
               f"速報の期間 {int(_ci.sum())}件 {pct(_ct.loc[_ci, 'win'].mean() if _ci.any() else None)}"]
        if _ok:
            _d = np.array([r[5] - r[3] for r in _ok])
            md += [f"- seeds（両方の期間に件数がある {len(_ok)} 個）：速報の期間の勝率 − 除いた期間の勝率 の中央値 {np.median(_d) * 100:+.1f}pt、"
                   f"除いた期間の方が5pt以上低いもの {int((_d > 0.05).sum())} 個（見つけた期間だけで効いている疑い）", "",
                   "| 5年分の勝率 | 取引数 | 除いた期間の取引数 | 除いた期間の勝率 | 速報の期間の取引数 | 速報の期間の勝率 | 条件 |",
                   "|---|---|---|---|---|---|---|"]
            md += [f"| {pct(w)} | {n} | {no} | {pct(wo)} | {ni} | {pct(wi)} | {lbl} |"
                   for w, n, no, wo, ni, wi, lbl, *_ in sorted(_ok, key=lambda x: -x[0])[:40]]
            # 担当3 73周目：条件（要因）ごとに、それを含む seeds の「速報の期間 − 除いた期間」の勝率差を集計（見つけた期間だけで効く要因の洗い出し）
            _fd = {}
            for r in _ok:
                for f_ in r[7]:
                    _fd.setdefault(f_, []).append(r[5] - r[3])
            _fr = sorted(((np.median(v), f_, len(v), float(np.mean(np.array(v) > 0.05))) for f_, v in _fd.items() if len(v) >= 20), key=lambda x: -x[0])
            if _fr:
                md += ["", f"### 条件ごとの偏り（その条件を含む seeds が20個以上の {len(_fr)} 条件、差の中央値の大きい順）", "",
                       "差＝速報の期間の勝率 − 除いた期間の勝率。大きいほど「手元の8か月だけで効いている」疑い。全体の中央値 "
                       f"{np.median(_d) * 100:+.1f}pt と比べて読む。", "",
                       "| 条件 | 含む seeds | 差の中央値 | 5pt以上低い割合 |", "|---|---|---|---|"]
                md += [f"| {f_} | {k_} | {m_ * 100:+.1f}pt | {b_ * 100:.0f}% |" for m_, f_, k_, b_ in _fr]
    except Exception as e:
        md += ["", f"（速報の期間を除いた成績の集計は失敗：{e}）"]
    # 担当2が検証中の条件について、seeds からその条件を外した版との差（その条件の上乗せが5年分でもあるか）
    CHECK = ("disc_share", "mkt_us_corr20", "mkt_us_corr_chg", "mkt_corr_chg", "stop_lo5", "mkt_stop_lo", "xsec_disp_rel60", "xsec_disp_pk10", "xsec_disp_d4",
             "sec_cap_pk5", "mkt_rate_corr60", "mkt_rate_corr_chg", "mkt_fx_corr_chg", "mg_ratio", "mg_long_chg4", "nk_beta", "ovn20",
             "boj_next", "cb_next", "fomc_next",
             "frgn_turn", "vol20", "jgb10y_chg20", "us10y_chg20", "mcap", "from_lo60", "mg_long_d")   # 担当2 48周目：担当1の業種の投げ売り・担当2の金利相関／132周目：金融行事の暦
    # 担当3 2026-12-16：海外の売り加速なし・ボラ上限・金利の向きを追加。海外の条件は投資部門別のある2022年4月以降しか満たされないので、
    # 外した版は frgn_turn≥-1（データのある週は必ず満たす）に置き換えて期間をそろえる
    crow = []

    def _psd(rw, ro):   # 担当2 132周目：期間ごとの上乗せ（足した版−外した版）。最後の期間だけ上がる＝見つけた期間だけで効く疑い
        o_ = []
        for a_, b_ in zip(rw["splits"], ro["splits"]):
            o_.append(f"{(a_['win'] - b_['win']) * 100:+.0f}({a_['n']})" if a_["win"] is not None and b_["win"] is not None else "-")
        return " / ".join(o_)
    for s in seeds:
        cs = [list(c) for c in s.get("conds", [])]
        for j, cnd in enumerate(cs):
            if cnd[0] in CHECK and len(cs) > 1:
                if cnd[0] == "frgn_turn" and cnd[2] <= -1:
                    continue   # 期間をそろえる対照そのもの
                alt_ = cs[:j] + ([["frgn_turn", ">=", -1.0]] if cnd[0] == "frgn_turn" else []) + cs[j + 1:]
                rw, ro = evaluate(q, cs, edges), evaluate(q, alt_, edges)
                if rw.get("n") and ro.get("n"):
                    crow.append(f"| {fmt_cond(*cnd)} | {pct(ro['win'])} (n={ro['n']}) | {pct(rw['win'])} (n={rw['n']}) | "
                                f"{(rw['win'] - ro['win']) * 100:+.1f}pt | {min(x['win'] or 0 for x in ro['splits'])*100:.0f}% → "
                                f"{min(x['win'] or 0 for x in rw['splits'])*100:.0f}% | {' かつ '.join(fmt_cond(*c) for c in cs[:j] + cs[j + 1:])} | "
                                f"{_psd(rw, ro)} | {pct(ro.get('pnl'), 2)} → {pct(rw.get('pnl'), 2)} |")
    if crow:
        md += ["", "## 検証中の条件の上乗せ（seeds からその条件を外した版との比較）", "",
               "期間別の差＝期間ごとの（足した版の勝率−外した版の勝率）pt（足した版の取引数）。最後の期間だけ大きいものは手元8か月だけで効いている疑い。"
               "海外の売り加速の条件（frgn_turn）は、外した版を frgn_turn≥-1（投資部門別のある2022年4月以降）にして期間をそろえている。", "",
               "| 条件 | 外した版の勝率 | 足した版の勝率 | 差 | 最悪期間の勝率 | 元の条件 | 期間別の差 | 平均損益（外した版→足した版） |", "|---|---|---|---|---|---|---|---|"] + crow
    # 担当2 136周目：日経寄りの上乗せは期間を追って大きくなった（+0/+3/+8pt）。NT の開きの大きさ（nt_vol60）で取引を3つに分け、
    # どの地合いで日経寄りが効くかを見る（情報用。開きが大きい時だけ効くなら、相場の型が変わると効き目が薄れる）
    try:
        if "nt_vol60" in q.columns and "nk_beta" in q.columns:
            nrow = []
            for bl, bc in (("≤-15%×グロース以外×同業種急落", [["ret20", "<=", -0.15], ["mkt_seg", "<=", 2], ["sec_crash", ">=", 0.15]]),
                           ("同上×回転率≥1.2%", [["ret20", "<=", -0.15], ["mkt_seg", "<=", 2], ["sec_crash", ">=", 0.15], ["turn20", ">=", 0.012]]),
                           ("同業種急落×ばらつき≥4%×回転率≥1.2%", [["sec_crash", ">=", 0.15], ["xsec_disp20", ">=", 0.04], ["turn20", ">=", 0.012]])):
                tb = dedup_trades(q, apply(q, bc))
                nv, kb = q.loc[tb.index, "nt_vol60"], q.loc[tb.index, "nk_beta"]
                ok_ = nv.notna() & kb.notna()
                if ok_.sum() < 90:
                    continue
                tb, nv, kb = tb[ok_], nv[ok_], kb[ok_]
                cut_ = np.nanquantile(nv, [1 / 3, 2 / 3])
                for k_, (lo_, hi_) in enumerate(((-np.inf, cut_[0]), (cut_[0], cut_[1]), (cut_[1], np.inf))):
                    m_ = (nv > lo_) & (nv <= hi_)
                    a_, b_ = tb[m_ & (kb >= 0.5)], tb[m_ & (kb < 0.5)]
                    if not m_.any():
                        continue
                    rg_ = f"{lo_ * 100:.2f}%超" if np.isinf(hi_) else (f"{hi_ * 100:.2f}%以下" if np.isinf(lo_) else f"{lo_ * 100:.2f}〜{hi_ * 100:.2f}%")
                    nrow.append(f"| {bl} | {('小', '中', '大')[k_]}（{rg_}） | "
                                f"{len(a_)} | {pct(a_['win'].mean() if len(a_) else None)} | {len(b_)} | {pct(b_['win'].mean() if len(b_) else None)} | "
                                f"{((a_['win'].mean() - b_['win'].mean()) * 100 if len(a_) and len(b_) else float('nan')):+.1f}pt | "
                                f"{pd.to_datetime(tb.loc[m_, 'date']).dt.year.value_counts().sort_index().to_dict()} |")
            if nrow:
                md += ["", "## 日経寄りの効き目と NT の開きの大きさ（5年分。情報用）", "",
                       "NT の開き＝日経225−TOPIX(ETF)の日次騰落差の60日標準偏差。取引を開きの大きさで3等分し、日経寄り≥0.5 と <0.5 の勝率を比べる。", "",
                       "| 土台 | NTの開き | 日経寄り≥0.5 取引数 | 勝率 | 日経寄り<0.5 取引数 | 勝率 | 差 | 年別の取引数 |", "|---|---|---|---|---|---|---|---|"] + nrow
    except Exception as e:
        md += ["", f"（日経寄りと NT の開きの集計は失敗：{e}）"]
    # 担当2 77周目：研究中の銘柄ごとの要因が、同じ信号日の中でも効くか（買う日の選別でないか）を5年分で確かめる（情報用）
    try:
        SD_BASES = (("20日騰落≤-15%", [["ret20", "<=", -0.15]]),
                    ("≤-15%×グロース以外×同業種急落≥15%", [["ret20", "<=", -0.15], ["mkt_seg", "<=", 2], ["sec_crash", ">=", 0.15]]))
        SD_F = (("nk_beta", ">=", 0.5), ("nk_beta", ">=", 1.0), ("mfg", ">=", 1), ("min1_5", "<=", -0.05), ("vol20", ">=", 0.03),
                ("big_dn20", ">=", 3), ("turn20", ">=", 0.012), ("hammer5", ">=", 1), ("tv5_60", "<=", 1.2), ("ovn20", "<=", -0.10),
                ("gap_fill", "<=", 0.15), ("mg_long_chg4", "<=", 0.0), ("mg_ratio", ">=", 5),
                # 担当2 155周目：決算日数・業種の割安さ（銘柄ごとの値）が季節（買う日）の代わりか、同じ日の中の銘柄選びかを分ける
                ("since_disc", ">=", 21), ("since_disc", "<=", 80), ("sec_opy_rel", "<=", 0.0), ("sec_pbr_rel", ">=", 0.0),
                # 担当2 183周目：2度目の急落・年初来の大きな下げ・引けの買い戻し
                ("prior_crash", ">=", 1), ("ytd_ret", "<=", -0.3), ("ytd_ret", "<=", -0.15), ("cl_vwap1", ">=", 0.0))
        srow = []
        for bl, bc in SD_BASES:
            tb = dedup_trades(q, apply(q, bc))
            if tb.empty:
                continue
            for f, op, th in SD_F:
                if f not in q.columns:
                    continue
                v = q.loc[tb.index, f]
                inn = ((v >= th) if op == ">=" else (v <= th)).values
                tt = tb.assign(inn=inn)
                a_, b_ = tt[tt["inn"]], tt[~tt["inn"]]
                if len(a_) < 20 or len(b_) < 20:
                    continue
                g_ = tt.groupby(["date", "inn"])["win"].agg(["size", "mean"]).unstack()
                if not all((k_, b2) in g_.columns for k_ in ("size", "mean") for b2 in (True, False)):
                    continue
                g_ = g_.dropna()
                if not len(g_):
                    continue
                w_ = np.minimum(g_[("size", True)], g_[("size", False)])
                d_ = g_[("mean", True)] - g_[("mean", False)]
                srow.append(f"| {bl} | {fmt_cond(f, op, th)} | {len(a_)} | {pct(a_['win'].mean())} | {pct(b_['win'].mean())} | "
                            f"{(a_['win'].mean() - b_['win'].mean()) * 100:+.1f}pt | {float((d_ * w_).sum() / w_.sum()) * 100:+.1f}pt | "
                            f"{len(g_)} | {float((d_ > 0).mean()) * 100:.0f}% | {a_['date'].nunique()} / {tb['date'].nunique()} |")
        if srow:
            md += ["", "## 研究中の要因の同じ日の中での効き（5年分。情報用）", "",
                   "土台の取引を条件を満たす／満たさないに分け、同じ信号日の中で勝率を比べる（日ごとの差を少ない側の件数で重みづけ）。"
                   "全体の差より同じ日の中の差がずっと小さい条件は、主に買う日を選ぶ役。", "",
                   "| 土台 | 条件 | 満たす取引 | その勝率 | 満たさない取引の勝率 | 全体の差 | 同じ日の中の差 | 比べた日数 | 上回った日の割合 | 満たす取引の信号日 / 土台の信号日 |",
                   "|---|---|---|---|---|---|---|---|---|---|"] + srow
    except Exception as e:  # 情報用の出力なので失敗しても本体は止めない
        md += ["", f"（研究中の要因の同じ日の中での効きの集計は失敗：{e}）"]
    # 担当2 183周目：年初来の下げ・2度目の急落の効きが特定の月（年末の節税売りの季節など）や年に偏っていないか（情報用）
    try:
        _mrow = []
        _tb = dedup_trades(q, apply(q, [["ret20", "<=", -0.15]]))
        if len(_tb):
            _tb = _tb.assign(mo=pd.to_datetime(_tb["date"]).dt.month, yr=pd.to_datetime(_tb["date"]).dt.year)
            for _f, _op, _th in (("ytd_ret", "<=", -0.3), ("prior_crash", ">=", 1)):
                if _f not in q.columns:
                    continue
                _v = q.loc[_tb.index, _f]
                _in = ((_v >= _th) if _op == ">=" else (_v <= _th)).to_numpy() & _v.notna().to_numpy()
                _ok = _v.notna().to_numpy()
                for _key, _lab in (("mo", "月"), ("yr", "年")):
                    _cells = []
                    for _k, _g in _tb[_ok].assign(inn=_in[_ok]).groupby(_key):
                        _a, _b = _g[_g["inn"]], _g[~_g["inn"]]
                        if len(_a) >= 5:
                            _cells.append(f"{_k}{_lab} {len(_a)}件 {pct(_a['win'].mean())}（他 {pct(_b['win'].mean()) if len(_b) else '-'}）")
                    if _cells:
                        _mrow.append(f"- 20日騰落≤-15% × {fmt_cond(_f, _op, _th)}（{_lab}別、5件以上）：" + "／".join(_cells))
        if _mrow:
            md += ["", "## 年初来の下げ・2度目の急落の月別・年別（担当2・183周目。情報用：特定の月や年だけで効いていないか）", ""] + _mrow
    except Exception as e:
        md += ["", f"（年初来・2度目の急落の月別の集計は失敗：{e}）"]
    _write_keep_manual(path, md)


ROBUST_HTML = os.path.join("docs", {"short": "short_robustness.html", "momo": "momo_robustness.html"}.get(PROFILE, "robustness.html"))


def _md_to_html(text):
    """robustness.md をサイト用の簡単な HTML にする（見出し・箇条書き・表・太字のみ）"""
    import html as _h
    import re as _re
    def inl(x):
        return _re.sub(r"\*\*(.+?)\*\*", r"<b></b>", _h.escape(x))
    out, i, lines = [], 0, text.splitlines()
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("<!--") or not ln.strip():
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                th = "".join(f"<th>{inl(c)}</th>" for c in rows[0])
                tb = "".join("<tr>" + "".join(f"<td>{inl(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
                out.append(f"<div class='tablewrap'><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>")
            continue
        if ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                items.append(f"<li>{inl(lines[i].lstrip()[2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if ln.startswith("# "):
            out.append(f"<h1>{inl(ln[2:])}</h1>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inl(ln[3:])}</h2>")
        else:
            out.append(f"<p>{inl(ln)}</p>")
        i += 1
    return "\n".join(out)


def write_robust_html():
    if not os.path.exists(ROBUST_MD):
        return
    try:
        from web_report import _page
    except Exception:
        _page = None
    body = _md_to_html(open(ROBUST_MD, encoding="utf-8").read())
    try:
        st = json.load(open(STATE, encoding="utf-8"))
        ch = st["champion"]
        body = (f"<h2>現在のルールの期間ごとの勝率（過去5年・3分割）</h2>"
                f"<div class='chart-card bars-card'>{_split_bars(ch, st.get('baseline', {}))}"
                f"<div class='legend'>緑＝条件なし（点線）より高い期間、赤＝低い期間。全体 勝率 {pct(ch['win'])}・取引数 {ch['n']}</div></div>"
                + body)
    except Exception as e:
        print("点検ページの棒グラフ作成に失敗:", e)
    html = _page(f"{LAB} 採用ルールの点検", {"short": "short", "momo": "momo"}.get(PROFILE, "rules"), body) if _page else f"<!doctype html><meta charset=utf-8><body>{body}"
    os.makedirs("docs", exist_ok=True)
    open(ROBUST_HTML, "w", encoding="utf-8").write(html)


def _write_keep_manual(path, md):
    """研究担当が手で書いた考察（AUTO 印より前）は残し、自動部分だけ書き換える"""
    mark = "<!-- AUTO: ここから下は rule_lab.py が毎回書き換える -->"
    head = ""
    if os.path.exists(path):
        old = open(path, encoding="utf-8").read()
        if mark in old:
            head = old.split(mark)[0]
    open(path, "w", encoding="utf-8").write(head + mark + "\n\n" + "\n".join(md) + "\n")


def explain(prev_conds, new_conds):
    p = {rule_key([c]): c for c in prev_conds}
    n = {rule_key([c]): c for c in new_conds}
    add = [fmt_cond(*n[k]) for k in n if k not in p]
    rem = [fmt_cond(*p[k]) for k in p if k not in n]
    parts = []
    if add:
        parts.append("追加: " + "、".join(add))
    if rem:
        parts.append("削除: " + "、".join(rem))
    return " ／ ".join(parts) or "変更なし"


def git_push(msg):
    def run(*a):
        r = subprocess.run(["git", *a], capture_output=True, text=True)
        print("git", " ".join(a), "->", r.returncode, (r.stdout + r.stderr).strip()[:300])
        return r.returncode
    run("add", *[p for p in (RULES_MD, RULES_HTML, STATE, os.path.join(RDIR, "feature_report.md"), ROBUST_MD, ROBUST_HTML,
                             SIG_HTML, INDEX_HTML, TOP_STAGE, MAIL_HTML, MAIL_TXT, MAIL_JSON, MAIL_PART, LIVE_CSV)
                 if os.path.exists(p)])
    if run("commit", "-m", msg) != 0:
        return
    run("pull", "--rebase", "-X", "theirs", "origin", "main")
    run("push", "origin", "HEAD:main")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--force-write", action="store_true")
    ap.add_argument("--page-only", action="store_true", help="ルール探索はせず、ページ（トップの欄を含む）だけ作り直す")
    ap.add_argument("--splice-top", action="store_true",
                    help="データを読まず、毎時のルール探索が作った欄の下書き（rules/top_block.html）をトップページに貼るだけ")
    a = ap.parse_args()
    if a.splice_top:
        if not os.path.exists(TOP_STAGE):
            print(f"{TOP_STAGE} がありません（毎時のルール探索がまだ作っていない）。欄は前回のまま")
            return   # 失敗にしない（今日の候補・実績ページの保存は続ける）
        splice_top_block(open(TOP_STAGE, encoding="utf-8").read())
        print(f"{TOP_STAGE} をトップページの欄に貼りました")
        return

    q = add_features(load_data(not a.no_fetch))
    # 2026-11-30 担当1：q[q["win"].notna()] は全要因の列（約380列）を丸ごと複製し、5年分では数GBになって
    # Actions（メモリ16GB）が途中で止まっていた（11/24夜〜の失敗）。日付の列だけ取り出す
    _vd = q.loc[q["win"].notna(), "date"]
    d0, d1 = _vd.min(), _vd.max()
    del _vd
    edges = list(pd.date_range(d0, d1 + pd.Timedelta(days=1), periods=4))
    last_date = q["date"].max()
    print(f"データ {q['code'].nunique()}銘柄 {q['date'].min().date()}〜{last_date.date()} / 検証期間 {d0.date()}〜{d1.date()}")
    q = keep_rows(q, last_date)

    state = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else None
    base = evaluate(q, [], edges)
    if state is None:
        state = {"champion": {"conds": [], **base}, "history": [], "tested": {}, "baseline": base}
    state["baseline"] = base
    # チャンピオンは最新データで再評価
    champ = {"conds": state["champion"]["conds"], **evaluate(q, state["champion"]["conds"], edges)}
    state["champion"] = champ
    print(f"基準(条件なし) 勝率 {pct(base['win'])} n={base['n']} / 現ルール 勝率 {pct(champ['win'])} n={champ['n']}")

    if state.get("singles_date") != str(last_date.date()):
        state["singles"] = single_report(q, edges, base)
        state["singles_date"] = str(last_date.date())
        state["updated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        os.makedirs(RDIR, exist_ok=True)
        write_feature_report(state)
        print(f"要因別レポート更新（{len(state['singles'])}条件）")
    cands = [] if a.page_only else candidates(champ["conds"], state["tested"])[:BATCH]
    print(f"今回テスト: {len(cands)} ルール")
    improved = False
    for i, cs in enumerate(cands):
        r = evaluate(q, cs, edges)
        state["tested"][rule_key(cs)] = round(r.get("win", 0) or 0, 4)
        if passes(r, champ):
            ex = explain(champ["conds"], cs)
            print(f"  ★採用 勝率 {pct(champ['win'])} → {pct(r['win'])} n={r['n']}  {ex}")
            state["history"].append({"date": dt.date.today().isoformat(), "conds": cs, "win": r["win"],
                                     "prev_win": champ["win"], "n": r["n"], "pnl": r["pnl"], "explain": ex})
            champ = {"conds": cs, **r}
            state["champion"] = champ
            improved = True
    state["updated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    os.makedirs(RDIR, exist_ok=True)
    json.dump(state, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    try:   # 担当2の点検（情報用。採用判定には使わない）。ページだけ作り直すときは省く
        if a.page_only:
            raise RuntimeError("--page-only のため省略")
        robustness_report(q, champ["conds"], edges, base, singles=state.get("singles"))
        write_robust_html()
        print(f"{ROBUST_MD}・{ROBUST_HTML} を更新")
    except Exception as e:
        print("点検レポートの作成に失敗:", e)
    try:   # トップページの上位10銘柄に使うルールの成績（データ日が変わったときだけ計算）
        update_pool(state, q, edges, last_date)
        json.dump(state, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    except Exception as e:
        print("上位10銘柄用のルール評価に失敗:", e)
    # ルールページは毎回作り直す。トップページの欄は朝8時・16時の top_page.yml（--page-only）だけが更新する
    write_outputs(state, q, last_date, top=a.page_only)
    try:   # トップの欄の下書き（表示はしない。朝8時・16時の top_page.yml が --splice-top で貼る）
        picks = select_picks(state, q, last_date)
        open(TOP_STAGE, "w", encoding="utf-8").write(top_signals_html(state, q, last_date, picks))
        print(f"{TOP_STAGE} を更新（トップの欄の下書き）")
    except Exception as e:
        print("トップの欄の下書きの作成に失敗:", e)
    try:   # 平日朝8:15のメール「今日の注目株TOP3」の本文（Claude のクラウド定期実行がこれを読んで送る）
        write_mail(state, q, last_date, locals().get("picks"))
        print(f"{MAIL_HTML} を更新（朝のメールの本文）")
    except Exception as e:
        print("朝のメールの本文の作成に失敗:", e)
    print("rules/RULES.md・docs/rules.html を更新" + ("・トップページの欄を更新" if a.page_only else ""))
    if a.push:
        if improved:
            git_push(f"{LAB} ルール更新: {PERIOD}{TPT}勝率 {pct(champ['win'])}（n={champ['n']}）")
        else:
            git_push(f"{LAB} ルール探索: 改善なし（累計 {len(state['tested'])} 件検証）")
    print(f"RESULT improved={improved} win={pct(champ['win'])} n={champ['n']} tested_total={len(state['tested'])}")


if __name__ == "__main__":
    main()
