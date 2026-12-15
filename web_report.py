# -*- coding: utf-8 -*-
"""
web_report.py
1. daily_morning_routine を実行（0件でも必ず最新日付でCSVを生成）し、株価と推奨を受け取る
2. 今日の推奨を history/picks.csv に追記（蓄積）
3. docs/index.html（今日の候補）と docs/results.html（推奨のその後＝実績）を生成
   ※ J-Quantsは daily_morning_routine の1回だけ取得し、追跡でも再利用（二重取得しない）
"""
from __future__ import annotations
import os
import glob
import html
import re
import datetime as dt
import pandas as pd

import config
from daily_morning_routine import run_morning_routine
import track_picks

DOCS = "docs"


def _esc(v):
    return html.escape(str(v))


# ---- 両ページ共通のスタイルとメニュー ----------------------------------
BASE_STYLE = """
    /* ===== デザインの基本（色・文字・余白）。端末の設定に合わせて暗い/明るい配色を切り替える ===== */
    :root {
      color-scheme: dark light;
      --bg: #0B1120; --surface: #111A2E; --surface-2: #17223A; --border: #24324D;
      --text: #E6EAF2; --muted: #9AA8BF; --primary: #6EA8FE; --primary-soft: rgba(110,168,254,.14);
      --pos: #34D399; --pos-soft: rgba(52,211,153,.14); --neg: #F87171; --neg-soft: rgba(248,113,113,.14);
      --warn: #FBBF24; --warn-soft: rgba(251,191,36,.14);
      --up: #4C9BFF; --down: #FF5C5C; --chart-bg: #0E1628; --grid: #1D2942; --mark: #C08BFF; --line-buy: #A3AEC2;
      --nav-bg: rgba(11,17,32,.92);
      --radius: 12px; --shadow: 0 1px 2px rgba(0,0,0,.35);
      --font: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", "Yu Gothic UI", "Segoe UI", Meiryo, sans-serif;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #F3F5F9; --surface: #FFFFFF; --surface-2: #F1F4F9; --border: #DDE3EC;
        --text: #0F172A; --muted: #51607A; --primary: #1D4ED8; --primary-soft: rgba(29,78,216,.08);
        --pos: #047857; --pos-soft: rgba(4,120,87,.09); --neg: #B91C1C; --neg-soft: rgba(185,28,28,.08);
        --warn: #8A5A00; --warn-soft: rgba(217,119,6,.10);
        --up: #1E6FE0; --down: #E03A3A; --chart-bg: #FFFFFF; --grid: #EDF1F6; --mark: #7E22CE; --line-buy: #5B6474;
        --nav-bg: rgba(255,255,255,.94); --shadow: 0 1px 3px rgba(15,23,42,.08);
      }
    }
    * { box-sizing: border-box; }
    html { -webkit-text-size-adjust: 100%; }
    body { font-family: var(--font); margin: 0; background: var(--bg); color: var(--text); line-height: 1.6; font-size: 16px; }
    a { color: var(--primary); text-underline-offset: 2px; }
    a:focus-visible, th:focus-visible, summary:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; border-radius: 6px; }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 16px 8px; }
    h1 { font-size: 1.45rem; line-height: 1.35; margin: 6px 0 10px; letter-spacing: .01em; }
    h2 { font-size: 1.15rem; margin: 32px 0 10px; padding-top: 4px; display: flex; align-items: center; gap: 8px; }
    h2::before { content: ""; width: 4px; height: 1.1em; border-radius: 2px; background: var(--primary); flex: none; }
    h3 { font-size: 1.02rem; margin: 22px 0 8px; color: var(--text); }
    b, strong { font-weight: 700; }
    td, .px, .stat, .card, .meta, .date-badge { font-variant-numeric: tabular-nums; }

    /* ===== 上部メニュー（スマホでは横にスクロール） ===== */
    .nav { position: sticky; top: 0; z-index: 20; background: var(--nav-bg); backdrop-filter: saturate(160%) blur(10px);
           -webkit-backdrop-filter: saturate(160%) blur(10px); border-bottom: 1px solid var(--border); }
    .nav-in { max-width: 1120px; margin: 0 auto; display: flex; align-items: center; gap: 4px; padding: 6px 10px;
              overflow-x: auto; scrollbar-width: none; -webkit-overflow-scrolling: touch; }
    .nav-in::-webkit-scrollbar { display: none; }
    .brand { font-weight: 800; font-size: .95rem; color: var(--text); white-space: nowrap; padding: 0 10px 0 4px; margin-right: 4px;
             border-right: 1px solid var(--border); }
    .nav a { display: inline-flex; align-items: center; gap: 6px; min-height: 44px; padding: 0 12px; border-radius: 10px;
             color: var(--muted); text-decoration: none; font-weight: 600; font-size: .9rem; white-space: nowrap;
             transition: background-color .2s ease, color .2s ease; }
    .nav a svg { width: 18px; height: 18px; flex: none; }
    .nav a:hover { color: var(--text); background: var(--surface-2); }
    .nav a.active { color: var(--primary); background: var(--primary-soft); }

    /* ===== カード・バッジ・文字 ===== */
    .date-badge, .meta { display: inline-flex; align-items: center; gap: 6px; background: var(--surface-2); color: var(--muted);
             border: 1px solid var(--border); padding: 4px 12px; border-radius: 999px; font-size: .85rem; font-weight: 600; margin: 2px 0 14px; }
    .card, .strategy-card, .no-data { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
             box-shadow: var(--shadow); padding: 16px 18px; margin-top: 12px; }
    .card.strong { border-color: color-mix(in srgb, var(--primary) 45%, var(--border)); background:
             linear-gradient(180deg, var(--primary-soft), transparent 140px), var(--surface); }
    .card .name { font-weight: 700; font-size: 1.02rem; margin-bottom: 6px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .card ul { margin: 6px 0; padding-left: 1.2em; } .card li { margin: 3px 0; }
    .stat { color: var(--text); font-size: .93rem; margin: 6px 0; }
    .no-data { text-align: center; color: var(--muted); padding: 32px 18px; }
    .none { color: var(--muted); padding: 12px 0; }
    .note { color: var(--muted); font-size: .82rem; margin-top: 18px; line-height: 1.7; }
    .legend { font-size: .82rem; color: var(--muted); margin: 8px 0 0; line-height: 1.8; }
    .legend .up { color: var(--up); font-weight: 700; } .legend .dn { color: var(--down); font-weight: 700; }
    .c-buy { color: var(--line-buy); } .c-tp { color: var(--pos); } .c-sl { color: var(--neg); } .c-mk { color: var(--mark); font-weight: 700; }
    .code { color: var(--muted); font-size: .85em; font-weight: 500; }
    .pill, .badge-main, .badge-sub { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; font-weight: 700;
             line-height: 1.6; white-space: nowrap; }
    .pill, .badge-main { background: var(--primary-soft); color: var(--primary); }
    .pill.up, .badge-sub { background: var(--pos-soft); color: var(--pos); }
    .pill.down, .pill.dn { background: var(--neg-soft); color: var(--neg); }
    .win, .pos, .price-tp { color: var(--pos); font-weight: 700; }
    .lose, .neg, .price-sl { color: var(--neg); font-weight: 700; }
    .track, .flat { color: var(--warn); font-weight: 700; }
    .price-buy { font-weight: 700; }
    .strategy-container { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
    .strategy-card { border-top: 3px solid var(--primary); margin-top: 0; }
    .strategy-card.alt { border-top-color: var(--pos); }
    .strategy-card h3 { margin-top: 0; color: var(--primary); } .strategy-card.alt h3 { color: var(--pos); }
    .strategy-card p, .strategy-card ul { font-size: .9rem; } .strategy-card ul { color: var(--muted); padding-left: 1.2em; }

    /* ===== 表 ===== */
    .tablewrap { overflow-x: auto; -webkit-overflow-scrolling: touch; margin-top: 12px; border: 1px solid var(--border);
                 border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow); }
    table { width: 100%; border-collapse: collapse; font-size: .9rem; }
    th, td { padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    th { position: sticky; top: 0; background: var(--surface-2); color: var(--muted); font-weight: 700; font-size: .8rem;
         letter-spacing: .02em; }
    th[data-sortable] { cursor: pointer; user-select: none; }
    th[data-sortable]:after { content: " \\2195"; opacity: .45; font-size: .85em; }
    tbody tr:last-child td { border-bottom: none; }
    tbody tr { transition: background-color .15s ease; }
    tbody tr:hover { background: var(--surface-2); }

    /* ===== チャート ===== */
    .chart-grid, .pick-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; margin-top: 14px; }
    .chart-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow);
                  padding: 14px 14px 12px; min-width: 0; }
    .chart-card .ttl { font-weight: 700; font-size: 1rem; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; }
    .chart-card .ttl .res { margin-left: auto; font-size: .85rem; }
    .chart-card .sub { color: var(--muted); font-size: .8rem; margin: 2px 0 6px; }
    .chart-card .px { font-size: .85rem; margin: 2px 0 8px; display: flex; flex-wrap: wrap; gap: 4px 14px; }
    .chart-card .px .tp { color: var(--pos); font-weight: 600; } .chart-card .px .sl { color: var(--neg); font-weight: 600; }
    svg.candles, svg.bars { width: 100%; height: auto; display: block; border-radius: 8px; }
    svg.candles .bg, svg.bars .bg { fill: var(--chart-bg); }
    svg .gl { stroke: var(--grid); } svg .ax { fill: var(--muted); }
    svg.candles .u { fill: var(--up); stroke: var(--up); } svg.candles .d { fill: var(--down); stroke: var(--down); }
    svg.candles .vu { fill: var(--up); opacity: .4; } svg.candles .vd { fill: var(--down); opacity: .4; }
    svg .l-tp { stroke: var(--pos); } svg .t-tp { fill: var(--pos); }
    svg .l-buy { stroke: var(--line-buy); } svg .t-buy { fill: var(--line-buy); }
    svg .l-sl { stroke: var(--neg); } svg .t-sl { fill: var(--neg); }
    svg .l-mk { stroke: var(--mark); } svg .t-mk { fill: var(--mark); font-weight: 700; } svg .p-mk { fill: var(--mark); stroke: var(--chart-bg); }
    svg.bars .b { fill: var(--primary); } svg.bars .b.good { fill: var(--pos); } svg.bars .b.bad { fill: var(--neg); }
    svg.bars .ref { stroke: var(--warn); } svg.bars .t-ref { fill: var(--warn); } svg.bars .lbl { fill: var(--text); }
    .chart-none { color: var(--muted); font-size: .85rem; padding: 22px; text-align: center; background: var(--surface-2); border-radius: 8px; }
    .bars-card { max-width: 560px; }
    .lazy-chart { width: 100%; background: var(--chart-bg); border-radius: 8px; }

    footer { margin-top: 40px; padding: 20px 16px 36px; text-align: center; font-size: .8rem; color: var(--muted); border-top: 1px solid var(--border); }

    @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }

    /* ===== スマホ：表は縦積みカードにする（横スクロールなし） ===== */
    @media (max-width: 640px) {
      .wrap { padding: 14px 12px 8px; }
      h1 { font-size: 1.25rem; } h2 { font-size: 1.06rem; margin-top: 26px; }
      .brand { display: none; }
      .nav a { padding: 0 10px; font-size: .84rem; }
      .tablewrap { overflow-x: visible; border: none; background: transparent; box-shadow: none; }
      table { font-size: .92rem; }
      thead { position: absolute; left: -9999px; top: -9999px; }
      table, tbody, tr, td { display: block; width: 100%; }
      tr { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); margin-bottom: 10px; padding: 4px 14px; }
      tbody tr:hover { background: var(--surface); }
      td { text-align: right !important; white-space: normal; border-bottom: 1px dashed var(--border); padding: 9px 0 9px 44%; position: relative; min-height: 40px; }
      td:last-child { border-bottom: none; }
      td::before { content: attr(data-label); position: absolute; left: 0; width: 42%; text-align: left; color: var(--muted); font-weight: 600; font-size: .85rem; white-space: normal; }
      .chart-grid, .pick-list, .strategy-container { grid-template-columns: 1fr; gap: 12px; }
    }
"""

# クリックで昇順↔降順に並び替え（数値/日付は数値として、それ以外は文字列として比較）
SORT_SCRIPT = """
<script>
document.querySelectorAll('table').forEach(function(tbl){
  // スマホ縦積み用：各セルに見出しラベルを付与
  var hs = Array.prototype.map.call(tbl.querySelectorAll('thead th'), function(th){
    return th.textContent.replace(/[\\u2191\\u2193\\u2195]/g,'').trim();
  });
  function relabel(){
    tbl.querySelectorAll('tbody tr').forEach(function(tr){
      Array.prototype.forEach.call(tr.cells, function(td,i){
        if (hs[i] !== undefined) td.setAttribute('data-label', hs[i]);
      });
    });
  }
  relabel();
  var ths = tbl.querySelectorAll('thead th[data-sortable]');
  ths.forEach(function(th, idx){
    var col = th.cellIndex;
    var asc = true;
    th.addEventListener('click', function(){
      var tb = tbl.querySelector('tbody');
      var rows = Array.prototype.slice.call(tb.querySelectorAll('tr'));
      rows.sort(function(a,b){
        var x = a.cells[col].getAttribute('data-v') || a.cells[col].innerText;
        var y = b.cells[col].getAttribute('data-v') || b.cells[col].innerText;
        var nx = parseFloat(String(x).replace(/[^0-9.\\-]/g,''));
        var ny = parseFloat(String(y).replace(/[^0-9.\\-]/g,''));
        var both = !isNaN(nx) && !isNaN(ny);
        if (both) return asc ? nx-ny : ny-nx;
        return asc ? String(x).localeCompare(String(y),'ja') : String(y).localeCompare(String(x),'ja');
      });
      rows.forEach(function(r){ tb.appendChild(r); });
      asc = !asc;
    });
  });
});
</script>
"""


def _candles_svg(dfc, buy=None, tp=None, sl=None, months=6, mark_date=None,
                 label=None, buy_label="買い", tp_label="利確"):
    """1銘柄の日足ローソク＋出来高棒を SVG で描画（直近~6か月）。
    dfc: code の株価（date, open, high, low, close, volume を含む）。外部JS不使用。
    mark_date: 指定するとその日付（推奨日）に縦線＋買い点の丸印を描く。"""
    if dfc is None or len(dfc) == 0:
        return '<div class="chart-none">チャートデータなし</div>'
    d = dfc.sort_values("date")
    need = [c for c in ("open", "high", "low", "close") if c in d.columns]
    if len(need) < 4:
        return '<div class="chart-none">OHLCデータなし</div>'
    n = int(months * 21)  # 1か月≒21営業日
    d = d.tail(n)
    o = d["open"].to_numpy(dtype=float)
    h = d["high"].to_numpy(dtype=float)
    lo = d["low"].to_numpy(dtype=float)
    c = d["close"].to_numpy(dtype=float)
    vol = d["volume"].to_numpy(dtype=float) if "volume" in d.columns else None
    m = len(c)
    if m == 0:
        return '<div class="chart-none">チャートデータなし</div>'

    W, H = 420.0, 236.0   # スマホ幅でも目盛りの文字が読める大きさ
    padL, padR, padT, padB = 4.0, 58.0, 10.0, 6.0
    priceH, gap, volH = 160.0, 10.0, 50.0   # 上=価格 / 下=出来高
    priceTop = padT
    priceBot = padT + priceH
    volTop = priceBot + gap
    volBot = volTop + volH
    plotW = W - padL - padR

    # 推奨日の位置を特定
    mark_i = None
    if mark_date is not None:
        try:
            md = pd.Timestamp(mark_date)
            for i, t in enumerate(d["date"]):
                if pd.Timestamp(t) >= md:
                    mark_i = i
                    break
        except Exception:
            mark_i = None

    # 株式分割などで記録時と現在のスケールがズレた場合に、買い/利確/損切りを
    # チャートの推奨日終値に合わせて補正（通常は scale≈1 で変化なし）
    scale = 1.0
    if mark_i is not None and buy is not None and buy == buy and float(buy) > 0:
        rc = c[mark_i]
        if rc == rc and rc > 0:
            s = rc / float(buy)
            if abs(s - 1.0) > 0.08:   # 8%以上ズレ＝分割等とみなし補正
                scale = s
    buy_d = float(buy) * scale if (buy is not None and buy == buy) else None
    tp_d = float(tp) * scale if (tp is not None and tp == tp) else None
    sl_d = float(sl) * scale if (sl is not None and sl == sl) else None

    lows = [x for x in lo if x == x]
    highs = [x for x in h if x == x]
    pmin = min(lows) if lows else 0.0
    pmax = max(highs) if highs else 1.0
    for v in (buy_d, tp_d, sl_d):
        if v is not None and v == v:
            pmin = min(pmin, float(v)); pmax = max(pmax, float(v))
    if pmax <= pmin:
        pmax = pmin + 1.0
    rng = pmax - pmin

    def y(p):
        return priceTop + (pmax - p) / rng * priceH

    step = plotW / m
    bw = max(1.2, min(6.0, step * 0.65))
    # 陽線=青 / 陰線=赤（＋が青）。色は CSS（.u / .d）で配色に合わせて決める

    parts = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" class="candles" role="img" aria-label="{html.escape(label or "株価チャート")}" '
             f'preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg">']
    parts.append(f'<rect x="0" y="0" width="{W:.0f}" height="{H:.0f}" class="bg"/>')

    # 価格の補助線・目盛（上・中・下）
    for frac in (0.0, 0.5, 1.0):
        pv = pmax - frac * rng
        yy = y(pv)
        parts.append(f'<line x1="{padL:.1f}" y1="{yy:.1f}" x2="{padL+plotW:.1f}" y2="{yy:.1f}" '
                     f'class="gl" stroke-width="1"/>')
        parts.append(f'<text x="{padL+plotW+4:.1f}" y="{yy+3:.1f}" font-size="12" class="ax">{pv:,.0f}</text>')

    # 出来高の棒グラフ（下段）
    if vol is not None:
        vmax = max([x for x in vol if x == x] or [1.0])
        if vmax <= 0:
            vmax = 1.0
        parts.append(f'<text x="{padL+plotW+4:.1f}" y="{volTop+8:.1f}" font-size="11" class="ax">出来高</text>')
        for i in range(m):
            vi = vol[i]
            if not (vi == vi):
                continue
            bh = (vi / vmax) * volH
            cx = padL + i * step + step / 2.0
            col = "vu" if (c[i] >= o[i]) else "vd"
            parts.append(f'<rect x="{cx-bw/2:.1f}" y="{volBot-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" class="{col}"/>')

    # ローソク（上段）
    for i in range(m):
        cx = padL + i * step + step / 2.0
        oi, hi, li, ci = o[i], h[i], lo[i], c[i]
        if not (hi == hi and li == li):
            continue
        col = "u" if (ci >= oi) else "d"
        parts.append(f'<line x1="{cx:.1f}" y1="{y(hi):.1f}" x2="{cx:.1f}" y2="{y(li):.1f}" class="{col}" stroke-width="1"/>')
        y1, y2 = y(oi), y(ci)
        top = min(y1, y2); bh = max(0.8, abs(y2 - y1))
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{bh:.1f}" class="{col}"/>')

    # 指値ライン（買い=灰・利確=緑・損切り=赤）
    def hline(v, color, text):
        if v is None or not (v == v):
            return
        yy = y(float(v))
        parts.append(f'<line x1="{padL:.1f}" y1="{yy:.1f}" x2="{padL+plotW:.1f}" y2="{yy:.1f}" '
                     f'class="l-{color}" stroke-width="1" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{padL+2:.1f}" y="{yy-3:.1f}" font-size="12" class="t-{color}">{text}</text>')
    hline(tp_d, "tp", tp_label)
    hline(buy_d, "buy", buy_label)
    hline(sl_d, "sl", "損切り")

    # 推奨日の縦線＋買い点の丸印
    if mark_i is not None:
        mx = padL + mark_i * step + step / 2.0
        parts.append(f'<line x1="{mx:.1f}" y1="{priceTop:.1f}" x2="{mx:.1f}" y2="{volBot:.1f}" '
                     f'class="l-mk" stroke-width="1.4" stroke-dasharray="3 2"/>')
        parts.append(f'<text x="{mx+3:.1f}" y="{priceTop+11:.1f}" font-size="12" class="t-mk">推奨</text>')
        # 買い値に丸印（＝ここで買った点。推奨日の終値に乗る）
        if buy_d is not None:
            parts.append(f'<circle cx="{mx:.1f}" cy="{y(buy_d):.1f}" r="4" '
                         f'class="p-mk" stroke-width="1"/>')

    parts.append("</svg>")
    return "".join(parts)


# メニューのアイコン（線画の SVG。絵文字は使わない）
_ICONS = {
    "index": '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/>'
             '<rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    "ipo": '<path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/>'
           '<path d="M12 15l-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/>',
    "recent": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "results": '<path d="M22 7l-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "rules": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "short": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "momo": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
}
_MENU = [("index", "index.html", "今日の候補"), ("ipo", "ipo.html", "IPO注目"),
         ("recent", "recent.html", "過去10日の推奨"), ("results", "results.html", "推奨のその後"),
         ("rules", "rules.html", "研究①ルール"), ("short", "short.html", "研究②短期"), ("momo", "momo.html", "研究③勢い")]


def _nav(active):
    links = []
    for key, href, label in _MENU:
        on = key == active
        links.append(f'<a href="{href}"' + (' class="active" aria-current="page"' if on else '') + '>'
                     f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
                     f'stroke-linejoin="round" aria-hidden="true">{_ICONS[key]}</svg>{label}</a>')
    return ('<nav class="nav" aria-label="ページ"><div class="nav-in">'
            '<span class="brand">株ルール研究</span>' + "".join(links) + '</div></nav>')


# 見出しの先頭の絵文字は外す（アイコンは SVG に統一）
_EMOJI_HEAD = re.compile(r'(<h[1-3][^>]*>)\s*(?:[\U0001F300-\U0001FAFF☀-➿⭐⬆↔-⇿]️?\s*)+')
# 古い書き方の色指定（明るい背景前提）を、配色に合わせたクラスに置き換える
_INLINE = [("style=\"color:#5f6368\"", 'class="c-buy"'), ("style='color:#5f6368'", "class='c-buy'"),
           ("style=\"color:#137333\"", 'class="c-tp"'), ("style='color:#137333'", "class='c-tp'"),
           ("style=\"color:#d93025\"", 'class="c-sl"'), ("style='color:#d93025'", "class='c-sl'"),
           ("style=\"color:#9c27b0;font-weight:700\"", 'class="c-mk"'),
           ("style=\"color:#999;font-size:0.85em\"", 'class="code"'), ("style=\"color:#999\"", 'class="code"'),
           ("style='color:#999'", "class='code'")]


def _clean(body):
    body = _EMOJI_HEAD.sub(r'\1', body)
    for o, n in _INLINE:
        body = body.replace(o, n)
    return body


_SVG_CANDLE = re.compile(r'<svg viewBox="0 0 (\d+) (\d+)" class="candles".*?</svg>', re.S)


def _lazy_charts(body, keep=12):
    n = [0]

    def rep(m):
        n[0] += 1
        if n[0] <= keep:
            return m.group(0)
        return (f'<div class="lazy-chart" style="aspect-ratio:{m.group(1)}/{m.group(2)}">'
                f'<template>{m.group(0)}</template></div>')
    return _SVG_CANDLE.sub(rep, body)


LAZY_SCRIPT = """
<script>
(function(){
  var els = document.querySelectorAll('.lazy-chart');
  function show(el){ var t = el.querySelector('template'); if (t) { el.outerHTML = t.innerHTML; } }
  if (!('IntersectionObserver' in window)) { els.forEach(show); return; }
  var io = new IntersectionObserver(function(es){ es.forEach(function(e){ if (e.isIntersecting) { io.unobserve(e.target); show(e.target); } }); },
                                    { rootMargin: '600px 0px' });
  els.forEach(function(el){ io.observe(el); });
})();
</script>
"""


def _page(title, active, body):
    return f"""<!DOCTYPE html>
<html lang="ja"><head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="dark light">
<meta name="theme-color" content="#0B1120" media="(prefers-color-scheme: dark)">
<meta name="theme-color" content="#FFFFFF" media="(prefers-color-scheme: light)">
<title>{_esc(title)}｜株ルール研究</title>
<style>{BASE_STYLE}</style>
</head><body>
{_nav(active)}
<main class="wrap">
{_lazy_charts(_clean(body))}
</main>
<footer>過去データの統計にもとづく情報です。投資助言ではありません。売買の判断と結果責任は利用者にあります（手数料・税は未考慮）。</footer>
{SORT_SCRIPT}{LAZY_SCRIPT}
</body></html>"""


# ---- どのページでも使うチャートの部品 ------------------------------------
def index_quotes(quotes):
    """株価を銘柄コードごとに分けておく（チャート用）。無ければ None"""
    if quotes is None or getattr(quotes, "empty", True):
        return None
    qs = quotes.copy()
    qs["code"] = qs["code"].astype(str)
    return {code: g for code, g in qs.groupby("code")}


def find_code(by_code, code):
    if not by_code:
        return None
    code = str(code)
    for k in (code, code[:4], code + "0"):
        if k in by_code:
            return by_code[k]
    return None


def chart_card(title, code="", sub="", px="", svg="", badge=""):
    return ('<div class="chart-card">'
            f'<div class="ttl">{title}' + (f' <span class="code">{_esc(code)}</span>' if code else '') +
            (f'<span class="res">{badge}</span>' if badge else '') + '</div>' +
            (f'<div class="sub">{sub}</div>' if sub else '') + (f'<div class="px">{px}</div>' if px else '') +
            f'{svg}</div>')


CANDLE_LEGEND = ('<p class="legend"><span class="up">■</span> 陽線（終値≥始値）　<span class="dn">■</span> 陰線（終値&lt;始値）'
                 '　／ 点線：<span class="c-buy">買い</span>・<span class="c-tp">利確</span>・<span class="c-sl">損切り</span>'
                 '　／ <span class="c-mk">縦線＝推奨日</span>　／ 下段＝出来高・直近6か月</p>')


def bars_svg(items, ref=None, ref_label="基準", title="", fmt=lambda v: f"{v*100:.1f}%"):
    """横棒グラフ（勝率の比較など）。items=[(ラベル, 値0〜1, 補足)]。ref=比較の線"""
    items = [(str(l), float(v), str(x or "")) for l, v, x in items if v is not None and v == v]
    if not items:
        return '<div class="chart-none">グラフのデータがありません</div>'
    W, rowH, padL, padR, top = 400.0, 34.0, 62.0, 118.0, 26.0
    H = top + rowH * len(items) + 18
    vmax = max([v for _, v, _ in items] + ([ref] if ref else [])) * 1.08 or 1.0
    plotW = W - padL - padR
    out = [f'<svg viewBox="0 0 {W:.0f} {H:.0f}" class="bars" role="img" aria-label="{_esc(title or "棒グラフ")}" '
           f'xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="{W:.0f}" height="{H:.0f}" class="bg"/>']
    for i, (lab, v, extra) in enumerate(items):
        y = top + i * rowH
        w = max(1.0, v / vmax * plotW)
        cls = "b" if ref is None else ("b good" if v > ref else "b bad")
        out.append(f'<text x="{padL-8:.0f}" y="{y+20:.0f}" font-size="14" text-anchor="end" class="lbl">{_esc(lab)}</text>')
        out.append(f'<rect x="{padL:.0f}" y="{y+5:.0f}" width="{w:.1f}" height="20" rx="4" class="{cls}"/>')
        out.append(f'<text x="{padL+w+6:.1f}" y="{y+20:.0f}" font-size="14" font-weight="700" class="lbl">{_esc(fmt(v))}'
                   + (f'<tspan class="ax" font-size="11" font-weight="400"> {_esc(extra)}</tspan>' if extra else '') + '</text>')
    if ref:
        x = padL + ref / vmax * plotW
        out.append(f'<line x1="{x:.1f}" y1="{top-4:.0f}" x2="{x:.1f}" y2="{H-14:.0f}" class="ref" stroke-width="1.5" stroke-dasharray="4 3"/>')
        out.append(f'<text x="{min(x+4, W-130):.1f}" y="{top-9:.0f}" font-size="12" class="t-ref">{_esc(ref_label)} {_esc(fmt(ref))}</text>')
    out.append('</svg>')
    return "".join(out)


# ---- 今日の候補ページ（index.html）------------------------------------
def _rule_signals_block():
    """rule_lab.py が毎時作る「勝率がいちばん高いルールに当てはまる銘柄」の欄（docs/_rule_signals.html）"""
    try:
        with open(os.path.join(DOCS, "_rule_signals.html"), encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _build_index(df, target_date, quotes=None):
    body = [f'<h1>今日のおすすめ株と市場の状況</h1>',
            f'<div class="date-badge">基準日: {_esc(target_date)}</div>',
            _rule_signals_block(),
            '<h2>💡 検証方法・アプローチ別の特徴とおすすめ</h2>',
            '''<div class="strategy-container">
        <div class="strategy-card">
            <h3>📈 【本命】勝ちパターン</h3>
            <p><strong>考え方:</strong> 過去の推奨の勝ち負けを分析し、勝率が高かった「<b>上昇トレンド（25日線の上）× 出来高が静か × 深い底ではない</b>」銘柄を優先。静かに上昇を続ける銘柄の小さな押し目を狙います。</p>
            <p><strong>検証結果:</strong></p>
            <ul><li>この条件の過去勝率は約59%（全体は36%）、前半後半とも再現。</li>
                <li>逆に「売られすぎ・出来高急増・荒い値動き」は負けやすいと判明し除外。</li></ul>
        </div>
        <div class="strategy-card alt">
            <h3>⚡ 出口と注意</h3>
            <p><strong>出口の目安:</strong> 利確+10% / 損切り-5%。検証では長く持つほど不利だったため、<b>目安10営業日前後</b>での手仕舞いを推奨。</p>
            <p><strong>注意:</strong></p>
            <ul><li>勝率が高くても相場全体に勝てるかは別問題。あくまで目安・自己責任で。</li>
                <li>条件を満たす銘柄が少ない日は、スコア上位で補完して表示します。</li></ul>
        </div>
    </div>''',
            '<h2>📋 本日のスクリーニング＆指値結果一覧</h2>']

    if df is not None and not df.empty:
        body.append('<p class="legend">売買代金5億円以上から、勝ちパターン（上昇トレンド×出来高静か×深い底でない）'
                    'を優先してスコア上位8銘柄を表示。指値・利確・損切りは目安、投資助言ではありません。</p>')
        body.append('<p class="legend"><span class="up">■</span> 陽線（終値≥始値）　'
                    '<span class="dn">■</span> 陰線（終値&lt;始値）　'
                    '／ 点線：<span style="color:#5f6368">買い</span>・'
                    '<span style="color:#137333">利確+10%</span>・'
                    '<span style="color:#d93025">損切り-5%</span>　／ 下段＝出来高</p>')

        qs = None
        if quotes is not None and not quotes.empty:
            qs = quotes.copy()
            qs["code"] = qs["code"].astype(str)
            by_code = {code: g for code, g in qs.groupby("code")}

        def _yen(v):
            try:
                return f"{float(v):,.1f}円"
            except (TypeError, ValueError):
                return f"{_esc(v)}円"

        items = []
        for _, r in df.iterrows():
            try:
                code = str(r["銘柄コード"])
                badge = "badge-main" if "本命" in str(r["区分"]) else "badge-sub"
                svg = '<div class="chart-none">チャート用の株価データがありません（毎朝の実行で表示されます）。</div>'
                if qs is not None:
                    dfc = by_code.get(code)
                    if dfc is None:
                        dfc = by_code.get(code[:4])
                    if dfc is None:
                        dfc = by_code.get(code + "0")
                    svg = _candles_svg(dfc, buy=r.get("買い指値"),
                                       tp=r.get("利確目標(TP+10%)"), sl=r.get("損切ライン(SL-5%)"))
                items.append(
                    '<div class="chart-card">'
                    f'<div class="ttl">{_esc(r["企業名"])} <span style="color:#999">({_esc(code)})</span>'
                    f'<span class="res"><span class="{badge}">{_esc(r["区分"])}</span></span></div>'
                    f'<div class="sub">{_esc(r["業種"])}｜おすすめ度 {r["おすすめ度(%)"]}%・出来高 {r["出来高倍率"]}倍</div>'
                    f'<div class="px"><b>買い {_yen(r.get("買い指値"))}</b>　'
                    f'<span class="tp">利確 {_yen(r.get("利確目標(TP+10%)"))}</span>　'
                    f'<span class="sl">損切 {_yen(r.get("損切ライン(SL-5%)"))}</span></div>'
                    f'{svg}'
                    '</div>')
            except Exception as e:
                items.append(f'<div class="chart-card"><div class="chart-none">生成エラー: {_esc(e)}</div></div>')
        body.append(f'<div class="pick-list">{"".join(items)}</div>')
    else:
        body.append('<div class="no-data"><p>本日は候補を表示できませんでした'
                    '（株価データ未取得、または売買代金5億円以上の銘柄が抽出できませんでした）。'
                    '翌営業日の自動実行で更新されます。</p></div>')

    return _page("今日のおすすめ株と市場の状況", "index", "\n".join(body))


# ---- 推奨のその後ページ（results.html）--------------------------------
def _build_results(tracked, quotes=None):
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")
    body = ['<h1>📈 推奨のその後（実績）</h1>',
            f'<div class="date-badge">更新: {now}</div>']

    if tracked is None or tracked.empty:
        body.append('<div class="no-data"><p>まだ記録がありません。'
                    '毎朝の実行で推奨が記録され、その後の結果がここに貯まっていきます。</p></div>')
        body.append('<div class="note">※ 買い指値＝推奨日の終値。翌日その値で約定できたと仮定した追跡です。'
                    '利確+10%・損切り-5%は終値ベース、到達順で先に来たほうを結果とします。手数料・スリッページ未考慮。</div>')
        return _page("推奨のその後（実績）", "results", "\n".join(body))

    done = tracked[tracked["結果"].isin(["利確+10%到達", "損切り-5%到達"])]
    n_done = len(done)
    n_win = int((done["結果"] == "利確+10%到達").sum())
    n_track = int(tracked["結果"].astype(str).str.startswith("追跡中").sum())
    wr = f"{n_win / n_done * 100:.0f}%" if n_done else "—"
    body.append(f'<div class="card">記録した推奨: <b>{len(tracked)}件</b>／'
                f'結果確定: <b>{n_done}件</b>（利確 {n_win}件・損切り {n_done - n_win}件、'
                f'勝率 <b>{wr}</b>）／追跡中: <b>{n_track}件</b></div>')

    tracked = tracked.sort_values("推奨日", ascending=False)

    # --- 1社ごとに「情報 → その銘柄のチャート」を縦に並べる（推奨日を縦線で表示）---
    body.append('<p class="legend"><span class="up">■</span> 陽線（終値≥始値）　'
                '<span class="dn">■</span> 陰線（終値&lt;始値）　／ '
                '点線：<span style="color:#5f6368">買い</span>・'
                '<span style="color:#137333">利確</span>・'
                '<span style="color:#d93025">損切り</span>　／ '
                '<span style="color:#9c27b0;font-weight:700">縦線＝推奨日・●＝買った値</span>'
                '　／ 下段＝出来高</p>')

    qs = None
    if quotes is not None and not quotes.empty:
        qs = quotes.copy()
        qs["code"] = qs["code"].astype(str)
        by_code = {code: g for code, g in qs.groupby("code")}

    def num(v):
        return "" if v is None or (isinstance(v, float) and v != v) else v

    items = []
    for _, r in tracked.iterrows():
        try:
            code = str(r["code"])
            res = str(r["結果"])
            rcls = "win" if "利確" in res else ("lose" if "損切り" in res else "track")
            # チャート
            svg = '<div class="chart-none">チャート用の株価データがありません</div>'
            if qs is not None:
                dfc = by_code.get(code)
                if dfc is None:
                    dfc = by_code.get(code[:4])
                if dfc is None:
                    dfc = by_code.get(code + "0")
                svg = _candles_svg(dfc, buy=r.get("買い指値"), tp=r.get("利確"),
                                   sl=r.get("損切り"), mark_date=r.get("推奨日"))
            items.append(
                '<div class="chart-card">'
                f'<div class="ttl">{_esc(r["銘柄名"])} <span style="color:#999">({_esc(code)})</span>'
                f'<span class="res {rcls}">{_esc(res)}</span></div>'
                f'<div class="sub">推奨日 {_esc(r["推奨日"])}｜{_esc(r.get("区分",""))}　'
                f'最新 {_esc(num(r.get("最新時点%")))}%・最大 {_esc(num(r.get("現在まで最大%")))}%'
                f'・最小 {_esc(num(r.get("現在まで最小%")))}%</div>'
                f'<div class="px"><b>買い {r["買い指値"]:,.1f}円</b>　'
                f'<span class="tp">利確 {r["利確"]:,.1f}円</span>　'
                f'<span class="sl">損切 {r["損切り"]:,.1f}円</span></div>'
                f'{svg}'
                '</div>')
        except Exception as e:
            items.append(f'<div class="chart-card"><div class="chart-none">生成エラー: {_esc(e)}</div></div>')
    body.append(f'<div class="pick-list">{"".join(items)}</div>')

    body.append('<div class="note">※ 買い指値＝推奨日の終値。翌日その値で約定できたと仮定した追跡です。'
                '利確+10%・損切り-5%は終値ベース、到達順で先に来たほうを結果とします。'
                '記録開始より前の推奨は復元できません。手数料・スリッページ未考慮・投資助言ではありません。</div>')
    return _page("推奨のその後（実績）", "results", "\n".join(body))


def _build_recent(tracked, days=10, quotes=None):
    """直近10営業日分（推奨日ベース）の推奨を、日付ごとにまとめて表示。実データのみ。"""
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M")
    body = ['<h1>🗓 過去10日の推奨</h1>',
            f'<div class="date-badge">更新: {now}</div>']

    if tracked is None or tracked.empty:
        body.append('<div class="no-data"><p>まだ記録がありません。'
                    '毎朝の実行で推奨が記録され、直近10営業日分がここに表示されます。</p></div>')
        return _page("過去10日の推奨", "recent", "\n".join(body))

    t = tracked.copy()
    t["推奨日"] = t["推奨日"].astype(str)
    recent_dates = sorted(t["推奨日"].unique(), reverse=True)[:days]
    t = t[t["推奨日"].isin(recent_dates)]

    # 全体サマリ（この10日分）
    done = t[t["結果"].isin(["利確+10%到達", "損切り-5%到達"])]
    n_done = len(done); n_win = int((done["結果"] == "利確+10%到達").sum())
    wr = f"{n_win / n_done * 100:.0f}%" if n_done else "—"
    body.append(f'<div class="card">直近{len(recent_dates)}営業日の推奨: <b>{len(t)}件</b>／'
                f'結果確定: <b>{n_done}件</b>（利確 {n_win}・損切り {n_done - n_win}、勝率 <b>{wr}</b>）</div>')

    def num(v):
        return "" if v is None or (isinstance(v, float) and v != v) else v

    def _pc(v):
        v = num(v)
        return "—" if v == "" else f"{_esc(v)}%"

    by_code = index_quotes(quotes)
    body.append(CANDLE_LEGEND)
    for d in recent_dates:
        g = t[t["推奨日"] == d]
        body.append(f'<h2>{_esc(d)}（{len(g)}件）</h2>')
        head = ["銘柄名", "区分", "買い指値", "利確", "損切り", "最新時点%", "最大%", "最小%", "結果"]
        thead = "".join(f'<th data-sortable>{_esc(h)}</th>' for h in head)
        rows = []
        for _, r in g.iterrows():
            res = str(r["結果"])
            cls = "win" if "利確" in res else ("lose" if "損切り" in res else "track")
            rows.append(
                "<tr>"
                f'<td>{_esc(r["銘柄名"])}<br><span style="color:#999;font-size:0.85em">{_esc(r["code"])}</span></td>'
                f'<td>{_esc(r.get("区分", ""))}</td>'
                f'<td data-v="{r["買い指値"]}">{r["買い指値"]:,.1f}</td>'
                f'<td data-v="{r["利確"]}">{r["利確"]:,.1f}</td>'
                f'<td data-v="{r["損切り"]}">{r["損切り"]:,.1f}</td>'
                f'<td data-v="{num(r.get("最新時点%"))}">{_esc(num(r.get("最新時点%")))}</td>'
                f'<td data-v="{num(r.get("現在まで最大%"))}">{_esc(num(r.get("現在まで最大%")))}</td>'
                f'<td data-v="{num(r.get("現在まで最小%"))}">{_esc(num(r.get("現在まで最小%")))}</td>'
                f'<td><span class="{cls}">{_esc(res)}</span></td>'
                "</tr>")
        body.append(f'<div class="tablewrap"><table><thead><tr>{thead}</tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table></div>')
        # その日の推奨銘柄のチャート（推奨日を縦線で表示）
        cards = []
        for _, r in g.iterrows():
            res = str(r["結果"])
            cls = "win" if "利確" in res else ("lose" if "損切り" in res else "track")
            dfc = find_code(by_code, r["code"])
            svg = (_candles_svg(dfc, buy=r.get("買い指値"), tp=r.get("利確"), sl=r.get("損切り"),
                                mark_date=r.get("推奨日"), label=f'{r["銘柄名"]}の株価チャート')
                   if dfc is not None else '<div class="chart-none">チャート用の株価データがありません</div>')
            cards.append(chart_card(_esc(r["銘柄名"]), r["code"],
                                    sub=f'{_esc(r.get("区分", ""))}｜最新 {_pc(r.get("最新時点%"))}・最大 {_pc(r.get("現在まで最大%"))}',
                                    px=f'<b>買い {r["買い指値"]:,.1f}円</b><span class="tp">利確 {r["利確"]:,.1f}円</span><span class="sl">損切 {r["損切り"]:,.1f}円</span>',
                                    svg=svg, badge=f'<span class="{cls}">{_esc(res)}</span>'))
        body.append(f'<div class="chart-grid">{"".join(cards)}</div>')

    body.append('<div class="note">※ 買い指値＝推奨日の終値。翌日約定と仮定した実データ追跡。'
                '利確+10%・損切り-5%は終値ベース、到達順で先に来たほうを結果とします。'
                '手数料・スリッページ未考慮・投資助言ではありません。</div>')
    return _page("過去10日の推奨", "recent", "\n".join(body))


def generate_web_report(df=None, quotes=None, target_date=None, listed=None):
    print("=" * 76)
    print("Webレポート（docs/index.html・results.html）生成中...")
    print("=" * 76)
    os.makedirs(DOCS, exist_ok=True)

    # df/quotes が渡されなければ、CSVから復元（indexのみ・追跡はスキップ）
    if df is None:
        pattern = os.path.join(config.OUTPUT_DIR, "*_morning_orders.csv")
        files = glob.glob(pattern)
        df = pd.DataFrame()
        target_date = target_date or dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date().isoformat()
        if files:
            latest = max(files, key=os.path.getmtime)
            try:
                target_date = os.path.basename(latest).split("_")[0]
                df = pd.read_csv(latest)
                print(f"  最新の指値CSVを読み込み: {latest}（{len(df)}件）")
            except Exception as e:
                print(f"  CSV読み込みエラー: {e}")

    if target_date is None:
        target_date = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date().isoformat()
    else:
        target_date = str(pd.Timestamp(target_date).date()) if not isinstance(target_date, str) else target_date

    # index.html
    try:
        html_index = _build_index(df, target_date, quotes=quotes)
    except Exception as e:
        import traceback; traceback.print_exc()
        html_index = _page("今日の株式運用候補", "index",
                           f'<h1>今日の株式運用候補</h1><div class="no-data">生成中にエラー: {_esc(e)}</div>')
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(html_index)
    print(f"  docs/index.html を生成しました")

    # results.html（追跡）— quotes があるときだけ最新まで追跡。無くても既存履歴で生成
    tracked = None
    try:
        if df is not None and not df.empty:
            track_picks.record_from_orders(df, target_date)
        tracked = track_picks.track(quotes) if quotes is not None else track_picks.track(_dummy_quotes())
    except Exception as e:
        print(f"  追跡でエラー（実績ページは前回内容/空で継続）: {e}")
    with open(os.path.join(DOCS, "results.html"), "w", encoding="utf-8") as f:
        f.write(_build_results(tracked, quotes))
    print(f"  docs/results.html を生成しました")

    # recent.html（過去10日の推奨）
    try:
        with open(os.path.join(DOCS, "recent.html"), "w", encoding="utf-8") as f:
            f.write(_build_recent(tracked, days=10, quotes=quotes))
        print(f"  docs/recent.html を生成しました")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"  recent.html 生成エラー: {e}")

    # ipo.html（IPO注目シグナル）
    try:
        import ipo_signals
        if quotes is not None and not quotes.empty:
            today_sig = ipo_signals.find_today_signals(quotes, listed)
            td = target_date or dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date().isoformat()
            ipo_signals.record_signals(today_sig, td)
            ipo_tracked = ipo_signals.track_signals(quotes)
        else:
            today_sig = pd.DataFrame()
            ipo_tracked = ipo_signals.track_signals(quotes) if quotes is not None else pd.DataFrame()
        body = ipo_signals.build_ipo_body(today_sig, ipo_tracked, quotes=quotes)
        with open(os.path.join(DOCS, "ipo.html"), "w", encoding="utf-8") as f:
            f.write(_page("IPO注目", "ipo", body))
        print(f"  docs/ipo.html を生成しました")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"  ipo.html 生成エラー: {e}")


def _dummy_quotes():
    """quotes が無い環境向け。履歴は表示するが追跡結果は『データなし』となる。"""
    return pd.DataFrame(columns=["code", "date", "close"])


def main():
    print(">>> 1. スクリーニング実行中（daily_morning_routine）...")
    df = quotes = target_date = listed = None
    try:
        ret = run_morning_routine()
        if isinstance(ret, tuple):
            df, quotes, target_date, listed = (list(ret) + [None, None, None, None])[:4]
    except SystemExit as e:
        # JQuants() はAPIキー未設定/ネット中断で SystemExit を投げる。
        # ここで握りつぶし、Webページ生成は必ず継続する（ジョブを赤くしない）。
        print(f"スクリーニング中断（APIキー/通信など）: {e}")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"スクリーニング実行エラー: {e}")

    print(">>> 2. WebレポートHTML生成中（index.html・ipo.html・recent.html・results.html）...")
    try:
        generate_web_report(df=df, quotes=quotes, target_date=target_date, listed=listed)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Web生成エラー: {e}")
    print(">>> 完了（ジョブは正常終了）")


if __name__ == "__main__":
    main()
