"""Create a component-pair explorer for the music embedding PCA scores."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
OUTPUT = Path("/Users/jack/.codex/visualizations/2026/10/21/01a15f46-f0fe-7930-8f38-653948aa064a/pc-pair-explorer.html")


def main() -> None:
    with np.load(ROOT / "embeddings/song_embeddings.npz") as archive:
        isrcs = archive["isrc"].astype(str)
        embeddings = archive["embeddings"].astype(np.float64)
    with (ROOT / "embeddings/song_embedding_manifest.csv").open(encoding="utf-8", newline="") as source:
        catalog = {row["isrc"]: row for row in csv.DictReader(source)}
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ vectors[:20].T
    category = {"Jack": 0, "Sinclair": 1, "Shared": 2}
    points = [
        [category[catalog[isrc]["library_label"]], [round(float(value), 4) for value in row], catalog[isrc]["track_name"], catalog[isrc]["artist_name"]]
        for isrc, row in zip(isrcs, scores, strict=True)
    ]
    options = "".join(f'<option value="{index}">PC {index + 1}</option>' for index in range(20))
    html = '''<div id="pc-pair-explorer">
  <style>
    #pc-pair-explorer { width:100%; color:var(--foreground); }
    #pc-pair-explorer .pc-controls { display:flex; flex-wrap:wrap; align-items:end; gap:12px; margin:8px 0 10px; }
    #pc-pair-explorer .pc-controls label { display:grid; gap:4px; }
    #pc-pair-explorer .pc-controls select { min-width:120px; }
    #pc-pair-explorer .pc-legend { display:flex; flex-wrap:wrap; gap:12px; margin:0 0 10px; }
    #pc-pair-explorer .pc-legend button { appearance:none; background:transparent; border:0; color:var(--foreground); padding:2px 0; display:inline-flex; align-items:center; gap:6px; }
    #pc-pair-explorer .pc-legend button[aria-pressed="false"] { color:var(--muted-foreground); text-decoration:line-through; }
    #pc-pair-explorer .swatch { width:11px; height:11px; border-radius:50%; display:inline-block; }
    #pc-pair-explorer .plot { position:relative; }
    #pc-pair-explorer .frame { fill:none; stroke:var(--border); stroke-width:1; }
    #pc-pair-explorer .axis text { fill:var(--muted-foreground); font-size:12px; }
    #pc-pair-explorer .axis path { stroke:var(--border); }
    #pc-pair-explorer .axis-title { fill:var(--foreground); font-size:12px; }
    #pc-pair-explorer .point { opacity:.58; }
    #pc-pair-explorer .point.selected { opacity:1; stroke:var(--foreground); stroke-width:1.25; }
    #pc-pair-explorer .tooltip { position:absolute; pointer-events:none; display:none; background:var(--popover); color:var(--popover-foreground); border:1px solid var(--border); padding:8px 10px; max-width:260px; z-index:2; }
    #pc-pair-explorer .tooltip strong, #pc-pair-explorer .tooltip span { display:block; }
  </style>
  <h2>Principal component pair explorer</h2>
  <div class="pc-controls">
    <label class="form-label">X axis<select class="form-select" id="pc-x">__OPTIONS__</select></label>
    <label class="form-label">Y axis<select class="form-select" id="pc-y">__OPTIONS__</select></label>
  </div>
  <div class="pc-legend" aria-label="Library categories">
    <button type="button" class="cursor-interaction" data-label="0" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-1)"></span>Jack</button>
    <button type="button" class="cursor-interaction" data-label="1" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-2)"></span>Sinclair</button>
    <button type="button" class="cursor-interaction" data-label="2" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-3)"></span>Shared</button>
  </div>
  <div class="plot"></div>
  <div class="text-small text-muted" aria-live="polite">2,183 successfully embedded songs. Hover a point for its track and artist.</div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (()=>{
    const root=document.getElementById('pc-pair-explorer'), points=__POINTS__, visible=new Set([0,1,2]), colors=['var(--viz-series-1)','var(--viz-series-2)','var(--viz-series-3)'];
    const plot=root.querySelector('.plot'), xSelect=root.querySelector('#pc-x'), ySelect=root.querySelector('#pc-y'); ySelect.value='2';
    const tooltip=document.createElement('div'); tooltip.className='tooltip'; tooltip.setAttribute('role','tooltip'); plot.appendChild(tooltip);
    const extent=values=>{const e=d3.extent(values),p=Math.max((e[1]-e[0])*.05,.01);return[e[0]-p,e[1]+p];};
    function draw(){
      const xi=Number(xSelect.value), yi=Number(ySelect.value), width=Math.max(plot.clientWidth,320), height=Math.max(440,Math.min(600,width*.68)), m={top:18,right:22,bottom:62,left:76}, iw=width-m.left-m.right, ih=height-m.top-m.bottom;
      d3.select(plot).selectAll('svg').remove();
      const svg=d3.select(plot).append('svg').attr('viewBox',`0 0 ${width} ${height}`).attr('width','100%').attr('role','img').attr('aria-label',`Scatter plot of principal component ${xi+1} against principal component ${yi+1}`);
      svg.append('title').text(`PC ${xi+1} versus PC ${yi+1}`); svg.append('desc').text('Each point is one song embedding, colored by library category.');
      const x=d3.scaleLinear().domain(extent(points.map(d=>d[1][xi]))).range([m.left,m.left+iw]), y=d3.scaleLinear().domain(extent(points.map(d=>d[1][yi]))).range([m.top+ih,m.top]);
      svg.append('rect').attr('class','frame').attr('x',m.left).attr('y',m.top).attr('width',iw).attr('height',ih);
      svg.append('g').attr('class','axis').attr('transform',`translate(0,${m.top+ih})`).call(d3.axisBottom(x).ticks(width<460?4:7));
      svg.append('g').attr('class','axis').attr('transform',`translate(${m.left},0)`).call(d3.axisLeft(y).ticks(6));
      svg.append('text').attr('class','axis-title').attr('x',m.left+iw/2).attr('y',height-12).attr('text-anchor','middle').text(`Principal component ${xi+1}`);
      svg.append('text').attr('class','axis-title').attr('transform',`translate(18,${m.top+ih/2}) rotate(-90)`).attr('text-anchor','middle').text(`Principal component ${yi+1}`);
      const marks=svg.append('g').selectAll('circle').data(points).join('circle').attr('class','point').attr('cx',d=>x(d[1][xi])).attr('cy',d=>y(d[1][yi])).attr('r',d=>d[0]===2?4.2:2.8).attr('fill',d=>colors[d[0]]).style('display',d=>visible.has(d[0])?null:'none');
      const overlay=svg.append('rect').attr('x',m.left).attr('y',m.top).attr('width',iw).attr('height',ih).attr('fill','transparent').attr('data-chart-hit','').attr('data-chart-hover-overlay','cross-series');
      overlay.on('pointermove',event=>{const [px,py]=d3.pointer(event,svg.node());let best=null,dist=Infinity;points.forEach(d=>{if(!visible.has(d[0]))return;const z=(x(d[1][xi])-px)**2+(y(d[1][yi])-py)**2;if(z<dist){best=d;dist=z;}});if(!best)return;marks.classed('selected',d=>d===best);const title=document.createElement('strong');title.textContent=best[2];const artist=document.createElement('span');artist.textContent=best[3];const group=document.createElement('span');group.textContent=['Jack','Sinclair','Shared'][best[0]];tooltip.replaceChildren(title,artist,group);tooltip.style.display='block';const b=plot.getBoundingClientRect();tooltip.style.left=`${Math.min(event.clientX-b.left+12,b.width-270)}px`;tooltip.style.top=`${Math.max(event.clientY-b.top+12,0)}px`;}).on('pointerleave',()=>{marks.classed('selected',false);tooltip.style.display='none';});
    }
    xSelect.addEventListener('change',draw); ySelect.addEventListener('change',draw); root.querySelectorAll('button[data-label]').forEach(button=>button.addEventListener('click',()=>{const n=Number(button.dataset.label);if(visible.has(n))visible.delete(n);else visible.add(n);button.setAttribute('aria-pressed',String(visible.has(n)));draw();})); new ResizeObserver(draw).observe(plot); draw();
  })();
  </script>
</div>
'''.replace('__OPTIONS__', options).replace('__POINTS__', json.dumps(points, ensure_ascii=False, separators=(',', ':')))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == '__main__':
    main()
