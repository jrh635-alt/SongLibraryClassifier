"""Build the static GitHub Pages explorer from the project's frozen UMAP map.

The published map remains the canonical 1,837-recording visualization used in
the paper. Per-track prediction details available in the repository come from
the later 2,104-track rerun and are explicitly labeled as exploratory in the
site UI; they are never used to restate the paper's headline metrics.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "presentation" / "assets" / "music-embedding-demo.html"
PREDICTIONS = ROOT / "analysis" / "logistic_held_out_predictions.csv"
EMBEDDINGS = ROOT / "embeddings" / "song_embeddings.npz"
OUT = ROOT / "docs"


def extract(pattern: str, source: str):
    match = re.search(pattern, source, re.DOTALL)
    if not match:
        raise RuntimeError(f"Could not find {pattern!r} in {ASSET}")
    return json.loads(match.group(1))


def build_data() -> None:
    source = ASSET.read_text()
    raw_points = extract(r"const points = (\[.*?\]);\n    const labels", source)
    previews = extract(r"const previewUrls = (\{.*?\});\n    const cases", source)
    cases = extract(r"const cases = (\[.*?\]);\n    const plot", source)

    predictions = pd.read_csv(PREDICTIONS).set_index("isrc")
    isrcs = [row[5] for row in raw_points]
    missing = [isrc for isrc in isrcs if isrc not in predictions.index]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} UMAP recordings in predictions")
    prediction_rows = predictions.loc[isrcs]

    with np.load(EMBEDDINGS) as archive:
        embedding_ids = archive["isrc"].astype(str)
        vectors = archive["embeddings"].astype(np.float32)
    index = {isrc: i for i, isrc in enumerate(embedding_ids)}
    vectors = vectors[[index[isrc] for isrc in isrcs]]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    neighbors = np.argpartition(similarities, -5, axis=1)[:, -5:]
    neighbors = np.take_along_axis(
        neighbors,
        np.argsort(np.take_along_axis(similarities, neighbors, axis=1), axis=1)[:, ::-1],
        axis=1,
    )

    feature_names = [
        "energy", "tempo", "acousticness", "danceability", "loudness",
        "speechiness", "valence", "instrumentalness", "liveness",
    ]
    tracks = []
    for i, point in enumerate(raw_points):
        row = prediction_rows.iloc[i]
        tracks.append({
            "x": point[0], "y": point[1], "library": point[2],
            "title": point[3], "artist": point[4], "isrc": point[5],
            "features": dict(zip(feature_names, point[6:15], strict=True)),
            "exploratory_prediction": row.mert_prediction,
            "exploratory_jack_probability": float(row.mert_jack_probability),
            "exploratory_fold": int(row.fold),
            "neighbors": [
                [int(j), round(float(similarities[i, j]), 4)] for j in neighbors[i]
            ],
            "preview": previews.get(point[5]),
        })

    data = {
        "title": "Music Library Embedding Explorer",
        "canonical_note": (
            "The map contains the 1,837-recording matched evaluation set used in the "
            "paper. The paper's reported 88.0% MERT balanced accuracy is the frozen "
            "canonical result."
        ),
        "prediction_note": (
            "Point-level predictions below come from a later 2,104-track exploratory "
            "rerun retained in the repository. They support interaction only and are not "
            "the canonical paper metrics."
        ),
        "features": feature_names,
        "tracks": tracks,
        "canonical_cases": cases,
    }
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def build_page() -> None:
    page = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Interactive UMAP explorer for two personal music libraries.">
  <title>Music Library Embedding Explorer</title>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <style>
    :root{--ink:#211431;--muted:#6b6174;--paper:#fbf9fd;--line:#dfd7e8;--jack:#57068c;--sinclair:#00766f;--accent:#ffca3a;--panel:#fff}
    *{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    header{background:linear-gradient(135deg,#351052,#57068c);color:#fff;padding:38px max(20px,calc((100vw - 1220px)/2));} header h1{font-size:clamp(1.8rem,4vw,3rem);line-height:1.05;margin:0 0 10px} header p{max-width:760px;margin:0;color:#eee3f8}
    main{max-width:1220px;margin:0 auto;padding:26px 20px 48px}.notice{margin:0 0 20px;border-left:4px solid var(--jack);padding:12px 15px;background:#f0eaf6;color:#40334d}.notice strong{display:block}
    .controls{display:flex;gap:12px;align-items:end;flex-wrap:wrap;margin-bottom:14px}.control{display:grid;gap:4px;color:var(--muted);font-size:.86rem;font-weight:700}.control input,.control select{min-height:38px;border:1px solid #cfc3da;border-radius:7px;background:#fff;color:var(--ink);padding:7px 10px;font:inherit;font-weight:400}.control input{width:min(360px,78vw)}
    .legend{display:flex;gap:16px;align-items:center;flex-wrap:wrap;font-size:.9rem;color:var(--muted)}.dot{width:12px;height:12px;border-radius:50%;display:inline-block;margin-right:5px;vertical-align:-1px}.triangle{width:0;height:0;border-left:7px solid transparent;border-right:7px solid transparent;border-bottom:13px solid var(--sinclair);display:inline-block;margin-right:5px;vertical-align:-2px}
    .layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(300px,.8fr);gap:22px;align-items:start}.map-card,.detail{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:0 3px 12px #24113f0a}.map-card{padding:14px}.detail{padding:20px;position:sticky;top:14px}.detail h2{margin:0 0 2px;font-size:1.35rem}.detail .artist{margin:0 0 16px;color:var(--muted)}.empty{color:var(--muted);margin:0}.metric{display:flex;justify-content:space-between;gap:12px;padding:8px 0;border-top:1px solid #eee8f3}.metric span{color:var(--muted)}.metric strong{text-align:right}.correct{color:#08776e}.wrong{color:#9b2759}
    svg{display:block;width:100%;height:auto;touch-action:none}.axis text{fill:#70667a;font-size:11px}.axis path,.axis line,.grid line{stroke:#e2dce8}.grid path{display:none}.point{cursor:pointer;opacity:.63}.point:hover,.point.selected{opacity:1;stroke:#1d102d;stroke-width:1.5}.halo{fill:none;stroke:var(--accent);stroke-width:2.5;pointer-events:none}.neighbor{fill:none;stroke:#00766f;stroke-width:2;pointer-events:none}
    .tooltip{position:fixed;pointer-events:none;z-index:2;background:#29153d;color:#fff;padding:8px 10px;border-radius:7px;font-size:.84rem;max-width:260px;opacity:0;transition:opacity .1s}.tooltip strong,.tooltip span{display:block}.section-title{font-size:.82rem;letter-spacing:.08em;text-transform:uppercase;color:#756a80;margin:22px 0 7px}.neighbors{margin:0;padding:0;list-style:none}.neighbors li{padding:10px 0;border-top:1px solid #eee8f3}.neighbors button{font:inherit;color:#43106b;background:transparent;border:0;padding:0;text-align:left;cursor:pointer;text-decoration:underline}.neighbors small{display:block;color:var(--muted)}audio{width:100%;height:32px;margin-top:5px}.caption{margin:10px 4px 0;color:var(--muted);font-size:.85rem}.gradient{display:inline-block;width:105px;height:10px;border-radius:5px;background:linear-gradient(90deg,#440154,#21918c,#fde725);vertical-align:-1px;margin-right:5px}
    @media (max-width:850px){.layout{grid-template-columns:1fr}.detail{position:static}.map-card{padding:8px}header{padding-top:30px;padding-bottom:30px}}
  </style>
</head>
<body>
<header><h1>Music Library Embedding Explorer</h1><p>Click any recording to inspect its library membership, exploratory model output, nearest neighbors in the original MERT space, Spotify descriptors, and available 30-second preview.</p></header>
<main>
  <p class="notice"><strong>Canonical map, transparent diagnostics</strong><span id="canonical-note"></span> <span id="prediction-note"></span></p>
  <div class="controls">
    <label class="control">Find a song or artist<input id="search" type="search" placeholder="e.g., Dangerous Woman or Chelsea Cutler"></label>
    <label class="control">Color map by<select id="color-by"><option value="library">Library membership</option><option value="energy">Energy</option><option value="acousticness">Acousticness</option><option value="danceability">Danceability</option><option value="valence">Valence</option><option value="tempo">Tempo</option><option value="loudness">Loudness</option></select></label>
    <button id="clear" type="button">Clear selection</button>
  </div>
  <div id="legend" class="legend"><span><i class="dot" style="background:#57068c"></i>Jack-only</span><span><i class="triangle"></i>Sinclair-only</span></div>
  <div class="layout"><section class="map-card"><div id="map"></div><p class="caption">UMAP uses cosine distance, 20 neighbors, and a 0.15 minimum distance. Neighbor rankings in the detail panel use cosine similarity in the original embedding, not two-dimensional distance.</p></section><aside id="detail" class="detail" aria-live="polite"><p class="empty">Select a dot on the map to begin.</p></aside></div>
</main><div id="tooltip" class="tooltip" role="tooltip"></div>
<script type="module">
const label = ['Jack','Sinclair']; const color = ['#57068c','#00766f'];
const fmt = (x,d=2) => x == null ? 'Unavailable' : Number(x).toFixed(d);
const featureInfo = {energy:['Energy',0,1,''],acousticness:['Acousticness',0,1,''],danceability:['Danceability',0,1,''],valence:['Valence',0,1,''],tempo:['Tempo',45,225,' BPM'],loudness:['Loudness',-40,2,' dB']};
const state={selected:null,query:'',colorBy:'library'};
const data=await fetch('./data.json').then(r=>r.json());
document.querySelector('#canonical-note').textContent=data.canonical_note;
document.querySelector('#prediction-note').textContent=' '+data.prediction_note;
const map=d3.select('#map'), tooltip=d3.select('#tooltip');
const width=820,height=620,margin={top:20,right:24,bottom:56,left:62};
const x=d3.scaleLinear().domain(d3.extent(data.tracks,d=>d.x)).nice().range([margin.left,width-margin.right]);
const y=d3.scaleLinear().domain(d3.extent(data.tracks,d=>d.y)).nice().range([height-margin.bottom,margin.top]);
const svg=map.append('svg').attr('viewBox',`0 0 ${width} ${height}`).attr('aria-label','UMAP scatter plot of music embeddings');
svg.append('g').attr('class','grid').attr('transform',`translate(0,${height-margin.bottom})`).call(d3.axisBottom(x).ticks(7).tickSize(-(height-margin.top-margin.bottom)).tickFormat(''));
svg.append('g').attr('class','grid').attr('transform',`translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(7).tickSize(-(width-margin.left-margin.right)).tickFormat(''));
svg.append('g').attr('class','axis').attr('transform',`translate(0,${height-margin.bottom})`).call(d3.axisBottom(x).ticks(7));
svg.append('g').attr('class','axis').attr('transform',`translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(7));
svg.append('text').attr('x',(margin.left+width-margin.right)/2).attr('y',height-12).attr('text-anchor','middle').attr('fill','#62566e').text('UMAP dimension 1');
svg.append('text').attr('transform',`translate(16,${(margin.top+height-margin.bottom)/2}) rotate(-90)`).attr('text-anchor','middle').attr('fill','#62566e').text('UMAP dimension 2');
const layer=svg.append('g'); const overlays=svg.append('g');
function symbol(d){return d3.symbol().type(d.library===1?d3.symbolTriangle:d3.symbolCircle).size(30)()}
function matches(d){const q=state.query.trim().toLocaleLowerCase();return !q||(`${d.title} ${d.artist}`.toLocaleLowerCase().includes(q));}
function paint(){const f=featureInfo[state.colorBy];const scale=f&&d3.scaleSequential(d3.interpolateViridis).domain([f[1],f[2]]).clamp(true);document.querySelector('#legend').innerHTML=f?`<span><i class="gradient"></i>${f[0]} (${f[1]}–${f[2]}${f[3]})</span>`:'<span><i class="dot" style="background:#57068c"></i>Jack-only</span><span><i class="triangle"></i>Sinclair-only</span>';
 const marks=layer.selectAll('path.point').data(data.tracks).join('path').attr('class',d=>`point${d===state.selected?' selected':''}`).attr('d',symbol).attr('transform',d=>`translate(${x(d.x)},${y(d.y)})`).attr('fill',d=>f?(d.features[state.colorBy]==null?'#a199aa':scale(d.features[state.colorBy])):color[d.library]).style('display',d=>matches(d)?null:'none');
 marks.on('click',(event,d)=>select(d)).on('pointerenter',(event,d)=>showTip(event,d)).on('pointermove',(event,d)=>showTip(event,d)).on('pointerleave',()=>tooltip.style('opacity',0));
 overlays.selectAll('*').remove();if(state.selected){const d=state.selected;overlays.append('circle').attr('class','halo').attr('cx',x(d.x)).attr('cy',y(d.y)).attr('r',10);overlays.selectAll('path').data(d.neighbors).join('path').attr('class','neighbor').attr('d',d3.symbol().type(d3.symbolDiamond).size(70)).attr('transform',n=>`translate(${x(data.tracks[n[0]].x)},${y(data.tracks[n[0]].y)})`);}
}
function showTip(event,d){tooltip.html(`<strong>${escapeHtml(d.title)}</strong><span>${escapeHtml(d.artist)} · ${label[d.library]}-only</span>`).style('opacity',1).style('left',`${Math.min(event.clientX+12,innerWidth-275)}px`).style('top',`${event.clientY+12}px`)}
function escapeHtml(s){return s.replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]))}
function select(d){state.selected=d;paint();const actual=label[d.library];const predicted=d.exploratory_prediction;const correct=actual===predicted;const probability=d.exploratory_jack_probability;const predText=predicted==='Jack'?probability:1-probability;const features=['energy','acousticness','danceability','valence','tempo','loudness'].map(k=>`<div class="metric"><span>${featureInfo[k][0]}</span><strong>${fmt(d.features[k],k==='tempo'?0:2)}${featureInfo[k][3]}</strong></div>`).join('');
 const neighbors=d.neighbors.map(([i,score],rank)=>{const n=data.tracks[i];return `<li><button data-index="${i}">${rank+1}. ${escapeHtml(n.title)}</button><small>${escapeHtml(n.artist)} · ${label[n.library]}-only · cosine ${score.toFixed(3)}</small>${n.preview?`<audio controls preload="none" src="${n.preview}"></audio>`:''}</li>`}).join('');
 document.querySelector('#detail').innerHTML=`<h2>${escapeHtml(d.title)}</h2><p class="artist">${escapeHtml(d.artist)}</p><div class="metric"><span>Actual library</span><strong>${actual}-only</strong></div><div class="metric"><span>Exploratory prediction</span><strong class="${correct?'correct':'wrong'}">${predicted} (${(predText*100).toFixed(1)}%)</strong></div><div class="metric"><span>Exploratory fold</span><strong>${d.exploratory_fold}</strong></div>${d.preview?`<audio controls preload="none" src="${d.preview}"></audio>`:''}<p class="section-title">Spotify descriptors</p>${features}<p class="section-title">Five nearest MERT neighbors</p><ul class="neighbors">${neighbors}</ul>`;
 document.querySelectorAll('[data-index]').forEach(b=>b.addEventListener('click',()=>select(data.tracks[Number(b.dataset.index)])));document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',e=>document.querySelectorAll('audio').forEach(other=>{if(other!==e.target)other.pause()})));
}
document.querySelector('#search').addEventListener('input',e=>{state.query=e.target.value;paint()});document.querySelector('#color-by').addEventListener('change',e=>{state.colorBy=e.target.value;paint()});document.querySelector('#clear').addEventListener('click',()=>{state.selected=null;state.query='';document.querySelector('#search').value='';paint();document.querySelector('#detail').innerHTML='<p class="empty">Select a dot on the map to begin.</p>'});paint();
</script></body></html>'''
    (OUT / "index.html").write_text(page)


if __name__ == "__main__":
    build_data()
    build_page()
    print(f"Built {OUT / 'index.html'} and {OUT / 'data.json'}")
