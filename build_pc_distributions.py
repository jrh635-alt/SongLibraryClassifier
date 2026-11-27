"""Render distributions of the first 20 embedding principal components."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
OUTPUT = Path("/Users/jack/.codex/visualizations/2026/10/21/01a15f46-f0fe-7930-8f38-653948aa064a/pc-library-separation.html")


def auc_magnitude(values: np.ndarray, group: np.ndarray) -> float:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    positives = group == 1
    n_pos = positives.sum()
    n_neg = len(group) - n_pos
    auc = (ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return max(float(auc), float(1 - auc))


def main() -> None:
    with np.load(ROOT / "embeddings/song_embeddings.npz") as archive:
        isrcs = archive["isrc"].astype(str)
        embeddings = archive["embeddings"].astype(np.float64)
    with (ROOT / "embeddings/song_embedding_manifest.csv").open(encoding="utf-8", newline="") as source:
        category_for = {row["isrc"]: row["library_label"] for row in csv.DictReader(source)}

    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ vectors[:20].T
    category_map = {"Jack": 0, "Sinclair": 1, "Shared": 2}
    categories = np.array([category_map[category_for[isrc]] for isrc in isrcs])
    exclusive = categories < 2
    aucs = [auc_magnitude(scores[exclusive, index], categories[exclusive]) for index in range(20)]
    points = [[int(category), [round(float(value), 4) for value in row]] for category, row in zip(categories, scores, strict=True)]

    fragment = '''<div id="pc-library-separation">
  <style>
    #pc-library-separation { width:100%; color:var(--foreground); }
    #pc-library-separation .legend { display:flex; flex-wrap:wrap; gap:12px; margin:8px 0 10px; }
    #pc-library-separation .legend button { appearance:none; background:transparent; border:0; color:var(--foreground); padding:2px 0; display:inline-flex; align-items:center; gap:6px; }
    #pc-library-separation .legend button[aria-pressed="false"] { color:var(--muted-foreground); text-decoration:line-through; }
    #pc-library-separation .swatch { width:11px; height:11px; border-radius:50%; display:inline-block; }
    #pc-library-separation .grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; }
    #pc-library-separation .panel svg { width:100%; height:auto; display:block; }
    #pc-library-separation .title { fill:var(--foreground); font-size:12px; }
    #pc-library-separation .subtitle, #pc-library-separation .axis text { fill:var(--muted-foreground); font-size:11px; }
    #pc-library-separation .axis path, #pc-library-separation .frame { stroke:var(--border); fill:none; }
    @media (max-width:760px) { #pc-library-separation .grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    @media (max-width:420px) { #pc-library-separation .grid { grid-template-columns:1fr; } }
  </style>
  <h2>Principal components 1–20</h2>
  <div class="legend" aria-label="Library categories">
    <button type="button" class="cursor-interaction" data-label="0" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-1)"></span>Jack</button>
    <button type="button" class="cursor-interaction" data-label="1" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-2)"></span>Sinclair</button>
    <button type="button" class="cursor-interaction" data-label="2" aria-pressed="true"><span class="swatch" style="background:var(--viz-series-3)"></span>Shared</button>
  </div>
  <div class="grid" aria-live="polite"></div>
  <div class="text-small text-muted">AUC measures Jack-only vs. Sinclair-only separation. 0.50 means no separation; 1.00 means complete separation. Shared songs appear as baseline ticks.</div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {
    const root=document.getElementById('pc-library-separation');
    const points=__POINTS__;
    const aucs=__AUCS__;
    const visible=new Set([0,1,2]);
    const colors=['var(--viz-series-1)','var(--viz-series-2)','var(--viz-series-3)'];
    const grid=root.querySelector('.grid');
    const kernel=u=>Math.abs(u)<=1?.75*(1-u*u):0;
    function density(values,domain,bandwidth){const samples=d3.range(45).map(i=>domain[0]+i*(domain[1]-domain[0])/44);return samples.map(x=>[x,d3.mean(values,v=>kernel((x-v)/bandwidth))/bandwidth]);}
    function draw(){
      grid.replaceChildren();
      for(let i=0;i<20;i+=1){
        const panel=document.createElement('div'); panel.className='panel'; grid.appendChild(panel);
        const width=230,height=160,m={top:32,right:10,bottom:30,left:24};
        const all=points.map(d=>d[1][i]), extent=d3.extent(all), pad=Math.max((extent[1]-extent[0])*.08,.01), domain=[extent[0]-pad,extent[1]+pad];
        const x=d3.scaleLinear().domain(domain).range([m.left,width-m.right]);
        const groups=[0,1,2].map(label=>points.filter(d=>d[0]===label).map(d=>d[1][i]));
        const bw=Math.max((domain[1]-domain[0])/15,.01), curves=groups.map(values=>density(values,domain,bw));
        const maxY=Math.max(...curves.slice(0,2).flat().map(d=>d[1]),.01), y=d3.scaleLinear().domain([0,maxY*1.08]).range([height-m.bottom,m.top]);
        const svg=d3.select(panel).append('svg').attr('viewBox',`0 0 ${width} ${height}`).attr('role','img').attr('aria-label',`Distribution of principal component ${i+1} by music library`);
        svg.append('title').text(`Principal component ${i+1}`);
        svg.append('text').attr('class','title').attr('x',m.left).attr('y',14).text(`PC ${i+1}`);
        svg.append('text').attr('class','subtitle').attr('x',m.left).attr('y',27).text(`AUC ${aucs[i].toFixed(3)}`);
        svg.append('rect').attr('class','frame').attr('x',m.left).attr('y',m.top).attr('width',width-m.left-m.right).attr('height',height-m.top-m.bottom);
        [0,1].forEach(label=>{if(visible.has(label))svg.append('path').datum(curves[label]).attr('fill','none').attr('stroke',colors[label]).attr('stroke-width',2).attr('d',d3.line().x(d=>x(d[0])).y(d=>y(d[1])).curve(d3.curveBasis));});
        if(visible.has(2))svg.append('g').selectAll('line').data(groups[2]).join('line').attr('x1',d=>x(d)).attr('x2',d=>x(d)).attr('y1',height-m.bottom).attr('y2',height-m.bottom-7).attr('stroke',colors[2]).attr('stroke-width',1.5).attr('opacity',.8);
        svg.append('g').attr('class','axis').attr('transform',`translate(0,${height-m.bottom})`).call(d3.axisBottom(x).ticks(3).tickSizeOuter(0));
      }
    }
    root.querySelectorAll('button[data-label]').forEach(button=>button.addEventListener('click',()=>{const label=Number(button.dataset.label);if(visible.has(label))visible.delete(label);else visible.add(label);button.setAttribute('aria-pressed',String(visible.has(label)));draw();}));
    draw();
  })();
  </script>
</div>
'''.replace("__POINTS__", json.dumps(points, separators=(",", ":"))).replace(
        "__AUCS__", json.dumps([round(value, 3) for value in aucs])
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(fragment, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
