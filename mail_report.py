# -*- coding: utf-8 -*-
"""平日朝のメール「今日の注目株 TOP3」の本文を作る（2026-12-03 利用者の依頼）

rule_lab.py の毎回の実行で rules/mail_top3.html・.txt・.json を書き出し、
Claude のクラウド定期実行（平日 8:15）がそれを読んで Gmail で送る。

- 研究①（1か月で+10%）と研究②（短期）の欄を1通にまとめる。各研究の並びはトップページの「勝率の高い順 上位10銘柄」と同じ順（top_ranked）で、
  各研究とも1日最大3銘柄・同じ業種は最大2銘柄（利用者指定）
- チャートはメールで画像が使えないため、表と色付きの箱で描いたローソク足と出来高（直近20営業日。Gmail は約100KBを超えると本文を切るため短め）
- 情報として出すだけで、投資助言ではない
"""

from __future__ import annotations

import datetime as dt
from html import escape

UP, DN = "#2563eb", "#dc2626"          # サイトと同じ：上げ＝青・下げ＝赤
TGT, BUY = "#059669", "#9ca3af"         # +10%（勝ちの水準）・直近の終値
INK, SUB, LINE, BG = "#111827", "#4b5563", "#e5e7eb", "#f9fafb"


def _spct(x, d=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if x != x else f"{x * 100:+.{d}f}%"


def _yen(v):
    return f"{v:,.0f}円"


def candle_chart(d, close, H=100, days=20, cw=6, tp=0.10):
    """日足（date, open, high, low, close［, volume］）から、メールで表示できる表のローソク足と出来高を作る"""
    d = d.dropna(subset=["open", "high", "low", "close"]).sort_values("date").tail(days)
    if len(d) < 5:
        return "<p style='color:#6b7280;font-size:12px'>チャートのデータが足りません</p>"
    tgt = close * (1 + tp)
    hi = max(float(d["high"].max()), tgt) * 1.004
    lo = min(float(d["low"].min()), close) * 0.996
    sc = H / (hi - lo)

    def y(v):
        return max(0, min(H, int(round((hi - v) * sc))))

    yt, yb = y(tgt), y(close)
    cols = []
    for r in d.itertuples():
        col = UP if r.close >= r.open else DN
        yh, yl = y(r.high), y(r.low)
        bt, bb = y(max(r.open, r.close)), y(min(r.open, r.close))
        bb = max(bb, bt + 1)
        yl = max(yl, yh + 1, bb)
        pts = sorted({p for p in (0, H, yh, yl, bt, bb, yt, yt + 1, yb, yb + 1) if 0 <= p <= H})
        segs = []
        for a, b in zip(pts, pts[1:]):
            if bt <= a and b <= bb:
                k = "body"
            elif yh <= a and b <= yl:
                k = "wick"
            elif a == yt:
                k = "tgt"
            elif a == yb:
                k = "buy"
            else:
                k = "sp"
            if segs and segs[-1][0] == k:
                segs[-1][1] += b - a
            else:
                segs.append([k, b - a])
        html = []
        for k, h in segs:
            if k == "sp":
                html.append(f'<div style="height:{h}px"></div>')
            elif k == "body":
                html.append(f'<div style="height:{h}px;background:{col}"></div>')
            elif k == "wick":
                html.append(f'<div style="height:{h}px;width:1px;margin:auto;background:{col}"></div>')
            else:
                html.append(f'<div style="height:{h}px;background:{TGT if k == "tgt" else BUY}"></div>')
        cols.append('<td width="%d" valign="top" style="padding:0 1px">%s</td>' % (cw, "".join(html)))
    # 出来高（下段の棒。上げた日＝薄い青・下げた日＝薄い赤）
    vrow = ""
    if "volume" in d.columns and d["volume"].notna().any() and float(d["volume"].max() or 0) > 0:
        vmax, VH = float(d["volume"].max()), 32
        vc = []
        for r in d.itertuples():
            v = 0 if r.volume != r.volume else float(r.volume)
            h = max(1, int(round(v / vmax * VH))) if v > 0 else 0
            c = "#93c5fd" if r.close >= r.open else "#fca5a5"
            vc.append('<td width="%d" valign="top" style="padding:0 1px"><div style="height:%dpx"></div>'
                      '<div style="height:%dpx;background:%s"></div></td>' % (cw, VH - h, h, c))
        vrow = (f'<tr><td colspan="{len(d)}" style="height:4px;font-size:0;line-height:0;border-bottom:1px solid {LINE}"></td><td></td></tr>'
                f'<tr style="height:{VH}px">{"".join(vc)}'
                f'<td style="padding-left:4px;vertical-align:bottom;font-size:11px;line-height:14px;color:{SUB};white-space:nowrap">出来高</td></tr>')
    # 右端の目盛り（+10% と 直近の終値）
    lt, lb = max(0, yt - 6), max(yt + 8, yb - 6)
    lab = (f'<div style="height:{lt}px"></div>'
           f'<div style="height:14px;font-size:11px;line-height:14px;color:{TGT};white-space:nowrap">+{tp * 100:g}% {tgt:,.0f}</div>'
           f'<div style="height:{max(0, lb - lt - 14)}px"></div>'
           f'<div style="height:14px;font-size:11px;line-height:14px;color:{SUB};white-space:nowrap">終値 {close:,.0f}</div>')
    d0, d1 = d["date"].iloc[0], d["date"].iloc[-1]
    return ('<table role="img" aria-label="直近の日足チャート" cellpadding="0" cellspacing="0" border="0" '
            f'style="border-collapse:collapse;background:#fff;border:1px solid {LINE}">'
            f'<tr><td style="padding:8px 0 4px 6px"><table cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse;font-size:0;line-height:0">'
            f'<tr style="height:{H}px">{"".join(cols)}'
            f'<td style="padding-left:4px;vertical-align:top;font-size:0;line-height:0">{lab}</td></tr>{vrow}</table></td></tr>'
            f'<tr><td style="padding:0 6px 6px;font-size:11px;color:{SUB}">'
            f'{d0:%m/%d} 〜 {d1:%m/%d}（直近{len(d)}営業日）</td></tr></table>')


def spark_chart(d, close, tp=0.10, days=20):
    """メール用の軽いチャート（文字の棒で描く終値と出来高）。Claude が本文を丸ごと写して送るので、表で描くローソク足（約12KB/銘柄）
    では長すぎて送信が途中で止まった（2026-12-03 試し送信）。1銘柄 約1.5KB"""
    d = d.dropna(subset=["close"]).sort_values("date").tail(days)
    if len(d) < 5:
        return f'<div style="font-size:12px;color:{SUB}">チャートのデータが足りません</div>'
    bl = "▁▂▃▄▅▆▇█"
    tgt = close * (1 + tp)
    hi, lo = max(float(d["high"].max()), tgt), float(d["low"].min())

    def row(vals, cols):
        out, cur, buf = [], None, ""
        for ch, c in zip(vals, cols):
            if c != cur and buf:
                out.append(f'<span style="color:{cur}">{buf}</span>'); buf = ""
            cur = c; buf += ch
        if buf:
            out.append(f'<span style="color:{cur}">{buf}</span>')
        return "".join(out)

    up = (d["close"] >= d["open"]).tolist()
    px = [bl[max(0, min(7, int(round((float(c) - lo) / (hi - lo) * 7))))] for c in d["close"]]
    lines = [row(px, [UP if u else DN for u in up]) + f'<span style="color:{TGT}">┈</span>']
    if "volume" in d.columns and float(d["volume"].max() or 0) > 0:
        vm = float(d["volume"].max())
        vv = [bl[max(0, min(7, int(round(float(v) / vm * 7))))] if v == v else bl[0] for v in d["volume"]]
        lines.append(row(vv, ["#93c5fd" if u else "#fca5a5" for u in up]))
    return (f'<div style="background:#fff;border:1px solid {LINE};padding:6px 8px">'
            f'<div style="font-family:Menlo,Consolas,monospace;font-size:18px;line-height:20px;white-space:nowrap">'
            + "<br>".join(lines) +
            f'</div><div style="font-size:11px;color:{SUB};line-height:1.5;margin-top:2px">直近{len(d)}営業日の終値（上段・上端 {hi:,.0f}円／下端 {lo:,.0f}円・'
            f'<span style="color:{TGT}">┈</span>=目標 {tgt:,.0f}円）と出来高（下段）</div></div>')


def build_part(lab, desc, ranked, names, last_date, basewin, q, fmt_cond, code4, pct, hold, tp, live=""):
    """1つの研究の欄（最大3銘柄）。ranked = (ルール, 銘柄の行) の組。もう一方の研究の欄と assemble で1通にまとめる"""
    ld = last_date.date() if hasattr(last_date, "date") else last_date
    tpt = f"+{tp * 100:g}%"
    cards, texts, codes = [], [], []
    for i, (r, row) in enumerate(ranked[:3], 1):
        code = str(row["code"])
        name = names.get(code, "") or code4(code)
        close = float(row["close"])
        n, win, pnl = int(r["n"]), r["win"], r["pnl"]
        conds = [fmt_cond(*c) for c in r["conds"]]
        times = (win / basewin) if basewin else None
        why = [f"過去5年、同じ条件の日に買うと <b>{n}回中 {pct(win)}</b> が{hold}営業日以内に{tpt}に届いた"
               + (f"（条件なしで買った場合は {pct(basewin)}）" if basewin else ""),
               f"1回あたりの平均損益は <b>{_spct(pnl, 2)}</b>（届かなかった回も含む）",
               "当てはまった条件：<br>" + "<br>".join("・" + escape(c) for c in conds[:6])
               + (f"<br>ほか{len(conds) - 6}個" if len(conds) > 6 else "")]
        now = f"前日比 {_spct(row.get('ret1'))}・20日間で {_spct(row.get('ret20'))}"
        d = q.loc[q["code"] == row["code"], ["date", "open", "high", "low", "close"] + (["volume"] if "volume" in q.columns else [])]
        chart = spark_chart(d, close, tp=tp)
        cards.append(
            f'<tr><td style="padding:14px 16px;border-top:1px solid {LINE}">'
            f'<div style="font-size:12px;color:{SUB}">{escape(lab)} {i}位　{escape(str(row.get("sector", "")))}</div>'
            f'<div style="font-size:18px;font-weight:700;color:{INK};margin:2px 0 6px">{escape(name)} '
            f'<span style="font-size:13px;color:{SUB};font-weight:400">({escape(code4(code))})</span></div>'
            f'<div style="font-size:14px;color:{INK};margin:0 0 4px">過去の平均損益 '
            f'<b style="font-size:22px;color:{TGT}">{_spct(pnl, 1)}</b>'
            f' <span style="font-size:13px;color:{SUB}">勝率 {pct(win)}（{n}回）</span></div>'
            f'<div style="font-size:14px;color:{INK}">終値 <b>{_yen(close)}</b> → {tpt}で <b style="color:{TGT}">{_yen(close * (1 + tp))}</b></div>'
            f'<div style="font-size:12px;color:{SUB};margin:2px 0 8px">{escape(now)}</div>'
            f'{chart}'
            f'<div style="font-size:13px;font-weight:700;color:{INK};margin:10px 0 2px">選んだ理由</div>'
            f'<ul style="margin:0;padding-left:20px;font-size:13px;line-height:1.7;color:{INK}">'
            + "".join(f"<li>{w}</li>" for w in why) + "</ul></td></tr>")
        texts.append(f"{lab} {i}位 {name}（{code4(code)}）{row.get('sector', '')}\n"
                     f"  過去の平均損益 {_spct(pnl, 2)}・勝率 {pct(win)}（{n}回）\n"
                     f"  終値 {_yen(close)} → {tpt}の水準 {_yen(close * (1 + tp))}／{now}\n"
                     f"  当てはまった条件：{'／'.join(conds)}")
        codes.append(code4(code))
    if not cards:
        cards.append(f'<tr><td style="padding:12px 16px;font-size:14px;color:{INK};border-top:1px solid {LINE}"><b>今日は見送り</b>：過去の平均損益が十分で、'
                     f'値動きが荒すぎない銘柄がありませんでした。無理に買わないのも作戦です。</td></tr>')
        texts.append("今日は見送り：過去の平均損益が十分で、値動きが荒すぎない銘柄がありませんでした。")
    return {"lab": lab, "desc": desc, "data_date": str(ld), "tpt": tpt, "hold": hold,
            "cards": "".join(cards), "text": "\n\n".join(texts), "codes": codes, "live": live}


def assemble(parts, warn=None):
    """研究①・②の欄を1通のメールにまとめる。(html, text, meta)。warn を省くと欄に保存した海外市場の注意を使う"""
    if warn is None:
        warn = next((p.get("warn") for p in parts if p.get("warn")), [])
    jst = dt.timezone(dt.timedelta(hours=9))
    made = dt.datetime.now(jst)
    dd = min(p["data_date"] for p in parts)
    ld = dt.date.fromisoformat(dd)
    nums = "".join(c for p in parts for c in p["lab"][2:3])
    subject = f"今日の注目株（研究{'・'.join(nums) or '①・②'}）{ld:%m/%d}終値まで｜株ルール研究"
    warn_html = ""
    if warn:
        warn_html = (f'<tr><td style="padding:10px 16px;background:#fff7ed;font-size:13px;color:#9a3412;border-top:1px solid {LINE}">'
                     "<b>海外市場の注意</b>：" + "。".join(escape(w) for w in warn) +
                     "。こうした日は、今朝の始値が大きく動くことがあります。</td></tr>")
    secs, texts = [], []
    for k, p in enumerate(parts):
        col = "#7c3aed" if "②" in p["lab"] else ("#0f766e" if "③" in p["lab"] else "#1d4ed8")
        secs.append(
            f'<tr><td style="padding:12px 16px;background:{col};color:#fff">'
            f'<div style="font-size:16px;font-weight:700">{escape(p["lab"])}の注目株</div>'
            f'<div style="font-size:12px;line-height:1.6;margin-top:2px">{escape(p["desc"])}'
            f'（{p["data_date"][5:].replace("-", "/")}終値まで・最大3銘柄・同じ業種は2銘柄まで）</div></td></tr>'
            + (f'<tr><td style="padding:8px 16px;background:#f3f4f6;font-size:12px;color:{INK};line-height:1.6">{escape(p["live"])}</td></tr>'
               if p.get("live") else "")
            + p["cards"])
        texts.append(f"■{p['lab']}の注目株：{p['desc']}\n" + (f"{p['live']}\n" if p.get("live") else "") + f"\n{p['text']}")
    html = (
        '<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"></head>'
        f'<body style="margin:0;padding:0;background:{BG}">'
        f'<table width="100%" cellpadding="0" cellspacing="0" border="0" style="background:{BG}"><tr><td align="center" style="padding:12px 8px">'
        f'<table cellpadding="0" cellspacing="0" border="0" style="max-width:560px;width:100%;background:#fff;'
        f'border:1px solid {LINE};border-radius:8px;font-family:-apple-system,\'Hiragino Sans\',\'Meiryo\',sans-serif">'
        f'<tr><td style="padding:16px 16px 10px">'
        f'<div style="font-size:12px;color:{SUB}">株ルール研究｜{ld:%Y年%m月%d日}の終値までのデータ</div>'
        f'<div style="font-size:20px;font-weight:700;color:{INK};margin-top:2px">今日の注目株</div>'
        f'<div style="font-size:13px;color:{SUB};margin-top:6px;line-height:1.6">2つの研究それぞれで、過去5年の同じ条件で'
        f'「<b>今朝の始値で買ったときの1回あたりの平均損益</b>」が高い順です（値動きが荒すぎる銘柄と、保有期間中に推奨済みの銘柄は除きます）。銘柄の上に、どちらの研究の結果かを書いています。過去の統計で、投資助言ではありません。</div></td></tr>'
        f'{warn_html}{"".join(secs)}'
        f'<tr><td style="padding:10px 16px;border-top:1px solid {LINE};font-size:12px;color:{SUB};line-height:1.6">'
        f'チャートの見方：棒の高さ＝終値（上段）と出来高（下段）。<span style="color:{UP}">■</span>上がった日　<span style="color:{DN}">■</span>下がった日　'
        f'<span style="color:{TGT}">┈</span>目標（勝ちの水準）。詳しいローソク足はサイトでご覧ください。</td></tr>'
        f'<tr><td style="padding:10px 16px 16px;border-top:1px solid {LINE};font-size:11px;color:{SUB};line-height:1.6">'
        '過去の統計で、たくさんのルールを試した中から選んでいるため、実際の勝率は表示より下がることがあります。'
        '手数料・税は含みません。投資助言ではありません。売買の判断と結果は、ご自身の責任でお願いします。<br>'
        '詳しくは <a href="https://hamaba0217-wq.github.io/kabu/" style="color:#2563eb">株ルール研究のサイト</a>'
        f'　／作成 {made:%m/%d %H:%M}</td></tr>'
        '</table></td></tr></table></body></html>')
    text = (f"今日の注目株（{ld:%Y/%m/%d}の終値までのデータ）\n"
            "2つの研究それぞれで、過去5年の同じ条件で「今朝の始値で買ったときの1回あたりの平均損益」が高い順です（値動きが荒すぎる銘柄と、保有期間中に推奨済みの銘柄は除きます）。\n\n"
            + ("海外市場の注意：" + "。".join(warn) + "\n\n" if warn else "")
            + "\n\n".join(texts)
            + "\n\n投資助言ではありません。詳しくは https://hamaba0217-wq.github.io/kabu/\n")
    meta = {"data_date": dd, "made": made.strftime("%Y-%m-%d %H:%M"), "subject": subject,
            "parts": {p["lab"]: {"data_date": p["data_date"], "codes": p["codes"]} for p in parts}}
    return html, text, meta
