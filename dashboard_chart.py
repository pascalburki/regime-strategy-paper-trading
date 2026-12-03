import json

import numpy as np
import pandas as pd

LWC = "https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"
DAILY_TF = ["D", "W", "M", "Y"]
INTRA_TF = ["15m", "30m", "1h", "2h"]
BARS_PER_YEAR = {"15m": 252 * 26, "30m": 252 * 13, "1h": 252 * 7, "2h": 252 * 4, "D": 252, "W": 52, "M": 12, "Y": 1}


def _ohlc_resample(df, rule, **kw):
    out = df.resample(rule, **kw).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return out


def daily_frames(df):
    df = df[["open", "high", "low", "close"]].dropna()
    frames = {"D": df}
    for tf, rule in [("W", "W-FRI"), ("M", "ME"), ("Y", "YE")]:
        try:
            g = df.resample(rule)
        except ValueError:
            g = df.resample({"ME": "M", "YE": "A"}.get(rule, rule))
        agg = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        first_day = df.index.to_series().resample(g.freq).first().reindex(agg.index)
        agg.index = pd.DatetimeIndex(first_day.values)
        frames[tf] = agg
    return frames


def intraday_frames(df15):
    if df15 is None or len(df15) == 0:
        return {}
    frames = {"15m": df15}
    for tf, rule in [("30m", "30min"), ("1h", "60min"), ("2h", "120min")]:
        frames[tf] = _ohlc_resample(df15, rule, origin="start_day", offset="30min")
    return frames


def candles(df, intraday):
    out = []
    for t, r in df.iterrows():
        time = int(pd.Timestamp(t).tz_localize("UTC").timestamp()) if intraday else pd.Timestamp(t).strftime("%Y-%m-%d")
        out.append({"time": time, "open": round(float(r["open"]), 4), "high": round(float(r["high"]), 4),
                    "low": round(float(r["low"]), 4), "close": round(float(r["close"]), 4)})
    return out


def bar_time(index, when, intraday):
    pos = index.searchsorted(pd.Timestamp(when), side="right") - 1
    if pos < 0:
        return None
    t = index[pos]
    return int(pd.Timestamp(t).tz_localize("UTC").timestamp()) if intraday else pd.Timestamp(t).strftime("%Y-%m-%d")


def markers_for(frames, events):
    out = {}
    for tf, df in frames.items():
        intraday = tf in INTRA_TF
        agg = {}
        for ev in events:
            if ev.get("daily_only") and intraday:
                continue
            t = bar_time(df.index, ev["time"], intraday)
            if t is None:
                continue
            agg.setdefault(t, {"buy": [], "sell": []})[ev["side"]].append(ev["label"])
        ms = []
        for t, a in agg.items():
            for side, pos, color, shape, tag in [("buy", "belowBar", "#26a69a", "arrowUp", "B"), ("sell", "aboveBar", "#ef5350", "arrowDown", "S")]:
                if a[side]:
                    labels = list(dict.fromkeys(a[side]))
                    ms.append({"time": t, "position": pos, "color": color, "shape": shape,
                               "text": f"{tag} " + ", ".join(labels[:3]) + ("…" if len(labels) > 3 else "")})
        out[tf] = sorted(ms, key=lambda m: m["time"])
    return out


def exposure_bars(frames, exposure):
    out = {}
    exposure = exposure.dropna()
    for tf in DAILY_TF:
        if tf not in frames:
            continue
        starts = frames[tf].index
        ends = list(starts[1:]) + [exposure.index[-1] + pd.Timedelta(days=1)]
        vals = []
        for st_, en in zip(starts, ends):
            seg = exposure.loc[st_:en - pd.Timedelta(seconds=1)]
            if len(seg):
                v = float(seg.iloc[-1])
                vals.append({"time": pd.Timestamp(st_).strftime("%Y-%m-%d"), "value": round(v, 3),
                             "color": "rgba(41,98,255,0.35)" if v <= 1.0 else "rgba(255,152,0,0.5)"})
        out[tf] = vals
    return out


def series_payload(daily_df=None, intra_df=None, events=None, exposure=None):
    frames = {}
    if daily_df is not None and len(daily_df):
        frames.update(daily_frames(daily_df))
    frames.update(intraday_frames(intra_df))
    return {"data": {tf: candles(df, tf in INTRA_TF) for tf, df in frames.items()},
            "markers": markers_for(frames, events or []),
            "exposure": exposure_bars(frames, exposure) if exposure is not None and len(exposure) else {}}


def build_html(panes, theme="dark", default_tf="D", default_range="1Y", height_main=420, height_other=230, pct=True):
    """panes: list of dicts {name, payload, note (optional)}; the first pane is the strategy."""
    payload = json.dumps({"panes": panes, "theme": theme, "tf": default_tf, "range": default_range, "barsPerYear": BARS_PER_YEAR,
                          "hMain": height_main, "hOther": height_other, "hCmp": 380, "pct": pct})
    return TEMPLATE.replace("__LWC__", LWC).replace("__PAYLOAD__", payload)


def total_height(n_panes, height_main=420, height_other=230):
    return 170 + 32 * n_panes + 400 + height_main + height_other * (n_panes - 1)


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><script src="__LWC__"></script>
<style>
:root{--bg:#131722;--panel:#1e222d;--text:#d1d4dc;--muted:#8a93a6;--line:#2a2e39;--accent:#2962ff;--up:#26a69a;--down:#ef5350}
body.light{--bg:#ffffff;--panel:#f0f3fa;--text:#131722;--muted:#5d6577;--line:#e0e3eb;--accent:#2962ff}
html,body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Trebuchet MS",Roboto,Ubuntu,sans-serif}
.bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:8px 10px;border-bottom:1px solid var(--line)}
.grp{display:flex;gap:2px;background:var(--panel);border-radius:6px;padding:2px;margin-right:8px}
button{background:transparent;color:var(--muted);border:0;padding:5px 9px;border-radius:4px;font-size:13px;font-weight:600;cursor:pointer}
button:hover{color:var(--text)} button.on{background:var(--accent);color:#fff} button:disabled{opacity:.35;cursor:default}
.lbl{color:var(--muted);font-size:12px;margin-right:2px}
.rank{padding:6px 10px 8px;border-bottom:1px solid var(--line);font-size:13px}
.rank table{border-collapse:collapse;width:100%} .rank th{color:var(--muted);font-weight:600;text-align:right;padding:3px 10px;font-size:12px}
.rank td{text-align:right;padding:3px 10px;border-top:1px solid var(--line)} .rank td:first-child,.rank th:first-child{text-align:left}
.rank .sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:7px}
.pos{color:var(--up)} .neg{color:var(--down)}
.pane{position:relative;border-bottom:1px solid var(--line)}
.head{position:absolute;top:6px;left:10px;z-index:5;pointer-events:none;font-size:13px;line-height:1.45}
.head .name{font-size:15px;font-weight:700} .head .ohlc{color:var(--muted)} .head b{color:var(--text);font-weight:600}
.stats{font-size:12.5px;color:var(--muted)}
.msg{position:absolute;inset:0;display:none;align-items:center;justify-content:center;color:var(--muted);font-size:14px;z-index:4;text-align:center;padding:0 30px}
</style></head><body>
<div class="bar">
 <span class="lbl">Timeframe</span><div class="grp" id="tfs"></div>
 <span class="lbl">Range</span><div class="grp" id="ranges"></div>
 <span class="lbl">Scale</span><div class="grp" id="modes"></div>
 <span class="lbl">Show</span><div class="grp" id="shows"></div>
 <span class="lbl">Layout</span><div class="grp" id="layout"></div>
</div>
<div class="rank" id="rank"></div>
<div id="panes"></div>
<script>
const P = __PAYLOAD__;
if (P.theme === "light") document.body.classList.add("light");
const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
const LW = LightweightCharts;
const SW = ["#2962ff","#787b86","#00bcd4","#f7a600","#26a69a","#e91e63","#9c27b0"];
const TFS = ["15m","30m","1h","2h","D","W","M","Y"], RANGES = ["1M","3M","6M","YTD","1Y","5Y","All"];
const money = {type:"custom", minMove:0.01, formatter: v => Math.abs(v) >= 1000 ? "$" + v.toLocaleString(undefined,{maximumFractionDigits:0}) : v.toFixed(2)};
const fmt = v => Math.abs(v) >= 1000 ? v.toLocaleString(undefined,{maximumFractionDigits:0}) : v.toFixed(2);
const pct = v => (v>=0?"+":"") + (v*100).toFixed(2) + "%";
const tnum = t => typeof t === "number" ? t : Date.parse(t + "T00:00:00Z")/1000;
let tf = P.tf, curRange = P.range, syncing = false;
const chartOpts = (bottom) => ({autoSize:true, layout:{background:{type:"solid",color:css("--bg")},textColor:css("--text"),fontSize:12},
    grid:{vertLines:{color:css("--line")},horzLines:{color:css("--line")}}, crosshair:{mode:LW.CrosshairMode.Normal},
    rightPriceScale:{borderColor:css("--line"),scaleMargins:{top:0.22,bottom:bottom},minimumWidth:90},
    timeScale:{borderColor:css("--line"),timeVisible:true,secondsVisible:false,rightOffset:4,minBarSpacing:0.5,visible:true},
    handleScroll:{mouseWheel:true,pressedMouseMove:true,horzTouchDrag:true},handleScale:{mouseWheel:true,pinch:true,axisPressedMouseMove:true}});
const cmpWrap = document.createElement("div"); cmpWrap.className = "pane";
cmpWrap.innerHTML = `<div class="head"><div class="name">Compare · the same 100k put into each one at the left edge of the chart</div><div class="ohlc" id="cmpLeg"></div></div><div class="c" style="height:${P.hCmp}px"></div>`;
document.getElementById("panes").appendChild(cmpWrap);
const cmp = LW.createChart(cmpWrap.querySelector(".c"), chartOpts(0.06));
cmp.priceScale("right").applyOptions({mode:LW.PriceScaleMode.Percentage});
const panes = P.panes.map((p, i) => {
  const wrap = document.createElement("div"); wrap.className = "pane";
  wrap.innerHTML = `<div class="head"><div class="name"><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;background:${SW[i%SW.length]}"></span>${p.name}</div><div class="ohlc"></div><div class="stats"></div></div><div class="msg"></div><div class="c" style="height:${i===0?P.hMain:P.hOther}px"></div>`;
  document.getElementById("panes").appendChild(wrap);
  const chart = LW.createChart(wrap.querySelector(".c"), chartOpts(i===0?0.2:0.06));
  const series = chart.addCandlestickSeries({upColor:css("--up"),downColor:css("--down"),borderVisible:false,wickUpColor:css("--up"),wickDownColor:css("--down"),priceFormat:money});
  let ex = null;
  if (p.payload.exposure && Object.keys(p.payload.exposure).length){
    ex = chart.addHistogramSeries({priceScaleId:"exp",priceFormat:{type:"custom",formatter:v=>v.toFixed(2)+"x"},lastValueVisible:false,priceLineVisible:false});
    chart.priceScale("exp").applyOptions({scaleMargins:{top:0.84,bottom:0},visible:false});
  }
  return {p, i, wrap, chart, series, ex, cur:[], map:new Map(), visible:true,
          ohlc:wrap.querySelector(".ohlc"), stats:wrap.querySelector(".stats"), msg:wrap.querySelector(".msg")};
});
const vis = () => panes.filter(x => x.visible);
const lines = panes.map(x => cmp.addLineSeries({color:SW[x.i%SW.length], lineWidth:x.i===0?3:2, priceLineVisible:false, lastValueVisible:true, title:x.p.short||x.p.name, priceFormat:money}));
const charts = () => [cmp, ...panes.map(x => x.chart)];
function setTf(t){
  tf = t;
  for (const x of panes){
    const d = x.p.payload.data[t] || [];
    x.cur = d; x.map = new Map(d.map(b=>[b.time,b]));
    x.series.setData(d); x.series.setMarkers(x.p.payload.markers[t] || []);
    if (x.ex) x.ex.setData(x.p.payload.exposure[t] || []);
    x.msg.style.display = d.length ? "none" : "flex"; x.msg.textContent = x.p.note || "No data for this timeframe.";
    lines[x.i].setData(d.map(b => ({time:b.time, value:b.close})));
  }
  document.querySelectorAll("#tfs button").forEach(b=>b.classList.toggle("on", b.dataset.v===t));
  setRange(curRange); legend(null);
}
function setRange(r){
  curRange = r;
  document.querySelectorAll("#ranges button").forEach(b=>b.classList.toggle("on", b.dataset.v===r));
  const ref = (panes.find(x => x.cur.length) || {}).cur; if (!ref) return;
  if (r === "All"){ charts().forEach(c => c.timeScale().fitContent()); return; }
  const last = tnum(ref[ref.length-1].time), d = new Date(last*1000);
  const from = r === "YTD" ? Date.UTC(d.getUTCFullYear(),0,1)/1000 : last - {"1M":31,"3M":92,"6M":183,"1Y":365,"5Y":1826}[r]*86400;
  const conv = x => typeof ref[0].time === "number" ? x : new Date(x*1000).toISOString().slice(0,10);
  charts().forEach(c => { try { c.timeScale().setVisibleRange({from:conv(from), to:ref[ref.length-1].time}); } catch(e){} });
}
let mode = "usd";
const usdFmt = p => "$" + Math.round(100000 * (1 + p / 100)).toLocaleString();
const pctFmt = p => (p >= 0 ? "+" : "") + p.toFixed(2) + "%";
function setMode(m){
  mode = m;
  const pm = {usd:LW.PriceScaleMode.Percentage, price:LW.PriceScaleMode.Normal, pct:LW.PriceScaleMode.Percentage, log:LW.PriceScaleMode.Logarithmic}[m];
  const f = m === "usd" ? usdFmt : pctFmt;
  panes.forEach(x => { x.chart.priceScale("right").applyOptions({mode:pm}); x.chart.applyOptions({localization:{percentageFormatter:f}}); });
  cmp.applyOptions({localization:{percentageFormatter:f}});
  document.querySelectorAll("#modes button").forEach(b=>b.classList.toggle("on", b.dataset.v===m));
  legend(null);
}
function firstVisible(x){
  const r = x.chart.timeScale().getVisibleRange(); if (!r || !x.cur.length) return x.cur[0];
  const a = tnum(r.from); return x.cur.find(b => tnum(b.time) >= a) || x.cur[0];
}
function calc(data, range){
  if (!range || !data.length) return null;
  const a = tnum(range.from), b = tnum(range.to);
  const v = data.filter(x => tnum(x.time) >= a && tnum(x.time) <= b);
  if (v.length < 2) return null;
  let peak = -Infinity, mdd = 0; const rs = [];
  for (let i=0;i<v.length;i++){ peak = Math.max(peak, v[i].high); mdd = Math.min(mdd, v[i].low/peak - 1); if (i>0) rs.push(v[i].close/v[i-1].close - 1); }
  const m = rs.reduce((s,x)=>s+x,0)/rs.length, sd = Math.sqrt(rs.reduce((s,x)=>s+(x-m)*(x-m),0)/Math.max(rs.length-1,1));
  const ret = v[v.length-1].close/v[0].open - 1, yrs = (tnum(v[v.length-1].time) - tnum(v[0].time)) / (365.25*86400);
  const cagr = yrs >= 0.5 ? Math.pow(1 + ret, 1/yrs) - 1 : NaN;
  return {ret, cagr, calmar: (mdd < 0 && !isNaN(cagr)) ? cagr/Math.abs(mdd) : NaN, mdd, sh: sd>0 ? m/sd*Math.sqrt(P.barsPerYear[tf]) : NaN,
          vol: sd*Math.sqrt(P.barsPerYear[tf]), from: v[0].time, to: v[v.length-1].time};
}
function update(){
  const range = panes[0].chart.timeScale().getVisibleRange() || (vis()[0] && vis()[0].chart.timeScale().getVisibleRange());
  const rows = [];
  for (const x of panes){
    const s = calc(x.cur, x.chart.timeScale().getVisibleRange() || range);
    x.stats.innerHTML = s ? `Visible: return <span class="${s.ret>=0?'pos':'neg'}">${pct(s.ret)}</span> · max drawdown <span class="neg">${pct(s.mdd)}</span> · Sharpe ${isNaN(s.sh)?'–':s.sh.toFixed(2)}` : "";
    if (s) rows.push({name:x.p.name, i:x.i, ...s});
  }
  rows.sort((a,b) => b.ret - a.ret);
  const span = rows.length ? `${typeof rows[0].from==="number"?new Date(rows[0].from*1000).toISOString().slice(0,16).replace("T"," "):rows[0].from} → ${typeof rows[0].to==="number"?new Date(rows[0].to*1000).toISOString().slice(0,16).replace("T"," "):rows[0].to}` : "";
  const num = (v, d) => isNaN(v) ? "–" : v.toFixed(d);
  document.getElementById("rank").innerHTML = rows.length ? `<table><tr><th>Ranking for the visible period (${span})</th><th>$100k became</th><th>Return</th><th>CAGR</th><th>Max drawdown</th><th>Calmar</th><th>Volatility</th><th>Sharpe</th></tr>` +
    rows.map((r,k) => `<tr><td>${k+1}. <span class="sw" style="background:${SW[r.i%SW.length]}"></span>${r.name}</td><td class="${r.ret>=0?'pos':'neg'}">$${Math.round(100000*(1+r.ret)).toLocaleString()}</td><td class="${r.ret>=0?'pos':'neg'}">${pct(r.ret)}</td><td>${isNaN(r.cagr)?'–':pct(r.cagr)}</td><td class="neg">${pct(r.mdd)}</td><td>${num(r.calmar,2)}</td><td>${(r.vol*100).toFixed(1)}%</td><td>${num(r.sh,2)}</td></tr>`).join("") + "</table>" : "";
}
function cmpLegend(p){
  const range = cmp.timeScale().getVisibleRange(); if (!range) return;
  const a = tnum(range.from), parts = [];
  for (const x of panes){
    if (!x.visible || !x.cur.length) continue;
    const first = x.cur.find(b => tnum(b.time) >= a); const bar = (p && p.time !== undefined) ? x.map.get(p.time) : x.cur[x.cur.length-1];
    if (!first || !bar) continue;
    const ch = bar.close/first.close - 1;
    parts.push({ch, html:`<span style="color:${SW[x.i%SW.length]};font-weight:700">${x.p.short||x.p.name}</span> <span class="${ch>=0?'pos':'neg'}">${pct(ch)}</span> <span style="color:var(--muted)">(100k → ${Math.round(100000*(1+ch)/1000)}k)</span>`});
  }
  parts.sort((u,v) => v.ch - u.ch);
  document.getElementById("cmpLeg").innerHTML = parts.map(q => q.html).join(" &nbsp; ");
}
function legend(p){
  for (const x of panes){
    const bar = (p && p.time !== undefined) ? x.map.get(p.time) : x.cur[x.cur.length-1];
    if (!bar){ x.ohlc.innerHTML = ""; continue; }
    const ch = bar.close/bar.open - 1;
    const t = typeof bar.time === "number" ? new Date(bar.time*1000).toISOString().replace("T"," ").slice(0,16) : bar.time;
    if (mode === "usd"){
      const f0 = firstVisible(x), k = f0 ? 100000 / f0.close : 1, tot = f0 ? bar.close / f0.close - 1 : 0;
      x.ohlc.innerHTML = `${t} &nbsp;$100k invested at the left edge is now <b>$${Math.round(bar.close*k).toLocaleString()}</b> <span class="${tot>=0?'pos':'neg'}">${pct(tot)}</span> · day <span class="${ch>=0?'pos':'neg'}">${pct(ch)}</span> · H <b>$${Math.round(bar.high*k).toLocaleString()}</b> L <b>$${Math.round(bar.low*k).toLocaleString()}</b>`;
    } else {
      x.ohlc.innerHTML = `${t} &nbsp;O <b>${fmt(bar.open)}</b> H <b>${fmt(bar.high)}</b> L <b>${fmt(bar.low)}</b> C <b>${fmt(bar.close)}</b> <span class="${ch>=0?'pos':'neg'}">${pct(ch)}</span>`;
    }
  }
}
let timer = null;
for (const c of charts()){
  c.timeScale().subscribeVisibleTimeRangeChange(r => {
    clearTimeout(timer); timer = setTimeout(() => { update(); cmpLegend(null); legend(null); }, 60);
    if (syncing || !r) return; syncing = true;
    for (const d of charts()) if (d !== c) { try { d.timeScale().setVisibleRange(r); } catch(e){} }
    syncing = false;
  });
  c.subscribeCrosshairMove(p => {
    legend(p); cmpLegend(p);
    for (const y of panes) if (y.chart !== c){
      if (p && p.time !== undefined && y.map.has(p.time)) y.chart.setCrosshairPosition(y.map.get(p.time).close, p.time, y.series); else y.chart.clearCrosshairPosition();
    }
    if (c !== cmp){ const x0 = panes[0]; if (p && p.time !== undefined && x0.map.has(p.time)) cmp.setCrosshairPosition(x0.map.get(p.time).close, p.time, lines[0]); else cmp.clearCrosshairPosition(); }
  });
}
const mkBtns = (id, vals, fn, labels, dis) => { const g = document.getElementById(id);
  vals.forEach((v,k) => { const b = document.createElement("button"); b.textContent = labels ? labels[k] : v; b.dataset.v = v;
    if (dis) b.disabled = dis(v); b.onclick = () => fn(v, b); g.appendChild(b); }); };
mkBtns("tfs", TFS, setTf, null, v => !panes.some(x => (x.p.payload.data[v] || []).length));
mkBtns("ranges", RANGES, setRange);
mkBtns("modes", ["usd","pct","price","log"], setMode, ["$100k invested","% change","Price","Log"]);
let compareOnly = false;
mkBtns("shows", panes.map((x,k)=>String(k)), (v, b) => { const x = panes[+v]; x.visible = !x.visible; x.wrap.style.display = (x.visible && !compareOnly) ? "" : "none";
  lines[x.i].applyOptions({visible:x.visible}); b.classList.toggle("on", x.visible); update(); cmpLegend(null); }, panes.map(x => x.p.short || x.p.name));
mkBtns("layout", ["all","cmp"], (v) => { compareOnly = v === "cmp"; panes.forEach(x => x.wrap.style.display = (x.visible && !compareOnly) ? "" : "none");
  document.querySelectorAll("#layout button").forEach(b => b.classList.toggle("on", b.dataset.v === v)); }, ["Compare + candles","Compare only"]);
document.querySelector('#layout button[data-v="all"]').classList.add("on");
document.querySelectorAll("#shows button").forEach(b => b.classList.add("on"));
setTf(tf); setMode(P.pct ? "usd" : "price");
</script></body></html>"""
