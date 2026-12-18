# -*- coding: utf-8 -*-
"""
fetch_data.py — 勝率分析用データを data/ に少しずつ蓄積（古い日→新しい日へ）

・1回の実行は時間予算（環境変数 FETCH_MINUTES、既定 50分）内で取得し、40日ごとに保存。
  GitHub Actions の時間切れでも途中までのデータが残り、次回はその続きから取る。
・株価は「未調整の生データ + 調整係数」で保存し、分割調整は rule_lab が全期間通して行う
  （取得の区切りごとに調整すると分割前後で価格がずれるため）。
・状態は data/fetch_status.txt（ready=最新まで取得済み / partial=途中）
"""
import datetime as dt
import json
import os
import time

import pandas as pd

import cache
from sources import JQuants, QUOTE_COLUMNS, normalize, JST

START = pd.Timestamp(os.environ.get("FETCH_START", "2021-06-01"))
BUDGET = float(os.environ.get("FETCH_MINUTES", "50")) * 60
T0 = time.time()
PROG = os.path.join("data", "fetch_progress.json")


def _prog():
    try:
        return json.load(open(PROG))
    except Exception:
        return {}


def _set_prog(name, day):
    p = _prog()
    p[name] = str(day.date())
    os.makedirs("data", exist_ok=True)
    json.dump(p, open(PROG, "w"))


def _norm_q(raw):
    df = normalize(raw, QUOTE_COLUMNS, required=["code", "date", "close", "volume"], label="株価日足")
    df["code"] = df["code"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "volume", "turnover_value", "adj_factor"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def grow(name, fetch_raw, norm, keys):
    cur = cache.load(name)
    done = _prog().get(name)
    start = START if done is None else pd.Timestamp(done) + pd.Timedelta(days=1)
    end = pd.Timestamp(dt.datetime.now(JST).date())
    days = pd.bdate_range(start, end)
    if len(days) == 0:
        print(f"  {name}: 最新まで取得済み（{done}まで）")
        return True
    print(f"  {name}: {days[0].date()}〜 {len(days)}営業日分が未取得")
    chunk = 40
    for i in range(0, len(days), chunk):
        if time.time() - T0 > BUDGET:
            print(f"  {name}: 時間予算に達したので中断（次回続きから）")
            return False
        a, b = days[i], days[min(i + chunk, len(days)) - 1]
        s = dt.datetime.combine(a.date(), dt.time(), tzinfo=JST)
        e = dt.datetime.combine(b.date(), dt.time(), tzinfo=JST)
        raw = fetch_raw(s, e)
        if raw is not None and len(raw):
            cur = cache.merge(cur, norm(raw), keys=keys)
            cache.save(name, cur)
        # 当日分はまだ出ていない可能性があるので、進捗は「前営業日まで」に留める
        last_ok = b if b.date() < end.date() else b - pd.offsets.BDay(1)
        _set_prog(name, last_ok)
        print(f"    {name}: 〜{b.date()} 保存（{0 if cur is None else len(cur)}行）")
    return True


def grow_short_sale(jq):
    """担当2(2026-12-19)：空売り残高報告（発行済株式数の0.5%以上の大口の空売り・銘柄別・J-Quants の公式データ）。
    開示日を1日ずつ取る（全銘柄が1回で取れる）。前の報告から続く持ち高を数えるため、株価より1年前（2020-06）から取る。
    時間予算に達したら途中で止め、次回続きから。失敗しても止めない"""
    name = "short_sale"
    cur = cache.load(name)
    done = _prog().get(name)
    start = pd.Timestamp(os.environ.get("SHORT_SALE_START", "2020-06-01")) if done is None else pd.Timestamp(done) + pd.Timedelta(days=1)
    end = pd.Timestamp(dt.datetime.now(JST).date())
    days = pd.bdate_range(start, end)
    if len(days) == 0:
        return True
    print(f"  {name}: {days[0].date()}〜 {len(days)}営業日分が未取得")
    keep = ["DiscDate", "CalcDate", "Code", "SSName", "FundName", "ShrtPosToSO"]
    buf, last_ok = [], None
    t1, cap = time.time(), float(os.environ.get("SHORT_SALE_MINUTES", "12")) * 60   # 1回の実行で使う時間の上限（ルール探索を遅らせない）
    for k, d in enumerate(days, 1):
        if time.time() - T0 > BUDGET or time.time() - t1 > cap:
            print(f"  {name}: 時間予算に達したので中断（次回続きから）")
            break
        try:
            r = jq.cli.get_mkt_short_sale_report(disclosed_date=d.strftime("%Y%m%d"))
        except Exception as e:
            print(f"  {name} {d.date()} error {str(e)[:120]}")
            break
        if r is not None and len(r) and set(keep) <= set(r.columns):
            buf.append(r[keep].copy())
        if d.date() < end.date():
            last_ok = d
        time.sleep(0.5)
        if k % 40 == 0 or k == len(days):
            if buf:
                new = pd.concat(buf, ignore_index=True)
                new["Code"] = new["Code"].astype(str)
                cur = new if cur is None else pd.concat([cur, new], ignore_index=True)
                cur = cur.drop_duplicates(keep).reset_index(drop=True)
                cache.save(name, cur)
                buf = []
            if last_ok is not None:
                _set_prog(name, last_ok)
            print(f"    {name}: 〜{d.date()} 保存（{0 if cur is None else len(cur)}行）")
    if buf:
        new = pd.concat(buf, ignore_index=True)
        new["Code"] = new["Code"].astype(str)
        cur = new if cur is None else pd.concat([cur, new], ignore_index=True)
        cache.save(name, cur.drop_duplicates(keep).reset_index(drop=True))
        if last_ok is not None:
            _set_prog(name, last_ok)
    return True


def main():
    jq = JQuants()
    ok_q = grow("raw_quotes", jq.raw_quotes, _norm_q, ["code", "date"])
    if ok_q:
        grow("fin", jq.raw_fin, jq._normalize_fin, ["code", "disclosed_date"])
        # 担当2(51周目)：信用取引週末残高（銘柄別・週次。J-Quants の公式データ）。失敗しても株価・ルール探索は止めない
        # （取得状態 fetch_status は株価だけで決める。途中までなら rule_lab では残りが欠損になるだけ）
        try:
            grow("margin", jq.raw_margin, jq._normalize_margin, ["code", "date"])
        except (Exception, SystemExit) as e:
            print("margin error", e)
        # 2026-12-15 戦略レビュー（利用者「投資家の流れ・資金の動きも」）：投資部門別売買状況（JPX・週次。海外投資家・個人・信託銀行など）。
        # 小さいので毎回、契約で取れる範囲（直近約10年）をまとめて取り直す。失敗しても止めない
        try:
            import datetime as _dt
            _f = (_dt.date.today() - _dt.timedelta(days=3600)).strftime("%Y%m%d")
            inv = jq.cli.get_eq_investor_types(from_yyyymmdd=_f, to_yyyymmdd=_dt.date.today().strftime("%Y%m%d"))
            if inv is not None and len(inv):
                cache.save("investor", inv)
                print(f"investor {len(inv)}行 公表日 〜{inv['PubDate'].max()}")
        except (Exception, SystemExit) as e:
            print("investor error", e)
        # 担当2(2026-12-19)：業種別の空売り比率（J-Quants の公式データ・日次・33業種＋全体9999）。業種を指定すると
        # 全期間が1回で取れるので、34回の呼び出しでまとめて取り直す（前営業日まで取得済みなら飛ばす）。失敗しても止めない
        try:
            _sr = cache.load("short_ratio")
            _need = _sr is None or len(_sr) == 0 or \
                pd.Timestamp(_sr["date"].max()) < pd.Timestamp(dt.datetime.now(JST).date()) - pd.offsets.BDay(1)
            if _need:
                _codes = ["0050", "1050", "2050", "3050", "3100", "3150", "3200", "3250", "3300", "3350", "3400",
                          "3450", "3500", "3550", "3600", "3650", "3700", "3750", "3800", "4050", "5050", "5100",
                          "5150", "5200", "5250", "6050", "6100", "7050", "7100", "7150", "7200", "8050", "9050", "9999"]
                _f = START.strftime("%Y%m%d")
                _t = dt.datetime.now(JST).strftime("%Y%m%d")
                _fr = []
                for _c in _codes:
                    try:
                        _r = jq.cli.get_mkt_short_ratio(sector_33_code=_c, from_yyyymmdd=_f, to_yyyymmdd=_t)
                        if _r is not None and len(_r):
                            _fr.append(_r)
                    except Exception as e:
                        print("short_ratio", _c, "error", e)
                    time.sleep(1.1)
                if _fr:
                    _n = jq._normalize_short_ratio(pd.concat(_fr, ignore_index=True))
                    _n = _n.dropna(subset=["short_ratio"]).drop_duplicates(["sector33", "date"]).reset_index(drop=True)
                    cache.save("short_ratio", _n)
                    print(f"short_ratio {len(_n)}行 {_n['sector33'].nunique()}業種 〜{_n['date'].max().date()}")
        except (Exception, SystemExit) as e:
            print("short_ratio error", e)
        try:
            grow_short_sale(jq)
        except (Exception, SystemExit) as e:
            print("short_sale error", e)
    try:
        if cache.load("listed") is None or ok_q:
            jq.listed(use_cache=True)
    except Exception as e:
        print("listed error", e)
    q = cache.load("raw_quotes")
    status = "ready" if ok_q else "partial"
    if q is not None:
        print(f"raw_quotes {len(q)}行 {q['date'].min().date()}〜{q['date'].max().date()} 銘柄 {q['code'].nunique()}")
    os.makedirs("data", exist_ok=True)
    open(os.path.join("data", "fetch_status.txt"), "w").write(status)
    print("FETCH_STATUS", status)


if __name__ == "__main__":
    main()
