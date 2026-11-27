"""Build an interactive UMAP explorer for the four audio clusters in each library."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans


ROOT = Path(__file__).parent
UMAP_SOURCE = Path(
    "/Users/jack/.codex/visualizations/2026/10/21/01a15f46-f0fe-7930-8f38-653948aa064a/music-embedding-umap.html"
)
OUTPUT = UMAP_SOURCE.with_name("taste-cluster-map.html")


def load_umap_coordinates() -> dict[tuple[str, str], tuple[float, float]]:
    """Recover the stable UMAP positions from the prior exploration."""
    source = UMAP_SOURCE.read_text(encoding="utf-8")
    match = re.search(r"const points = (\[.*?\]);\n    const labels", source, re.S)
    if not match:
        raise RuntimeError("Could not read UMAP point positions.")
    return {(row[3], row[4]): (row[0], row[1]) for row in json.loads(match.group(1))}


def main() -> None:
    with np.load(ROOT / "embeddings/song_embeddings.npz") as archive:
        isrcs = archive["isrc"].astype(str)
        embeddings = archive["embeddings"].astype(np.float64)
    vectors = dict(zip(isrcs, embeddings, strict=True))
    with (ROOT / "embeddings/song_embedding_manifest.csv").open(encoding="utf-8", newline="") as source:
        catalog = list(csv.DictReader(source))
    coords = load_umap_coordinates()

    output: dict[str, list[dict[str, object]]] = {}
    for person in ("Jack", "Sinclair"):
        rows = [r for r in catalog if r["library_label"] == person and r["embedding_status"] == "embedded"]
        x = np.vstack([vectors[r["isrc"]] for r in rows])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        model = KMeans(n_clusters=4, random_state=42, n_init=10, algorithm="lloyd").fit(x)
        groups: list[dict[str, object]] = []
        for cluster in range(4):
            positions = np.flatnonzero(model.labels_ == cluster)
            center = model.cluster_centers_[cluster]
            center /= np.linalg.norm(center)
            ranked = positions[np.argsort(-(x[positions] @ center))]
            representatives = []
            seen_artists: set[str] = set()
            for i in ranked:
                artist = rows[i]["artist_name"]
                if artist.casefold() in seen_artists:
                    continue
                seen_artists.add(artist.casefold())
                representatives.append([rows[i]["track_name"], artist])
                if len(representatives) == 3:
                    break
            points = []
            for i in positions:
                row = rows[i]
                point = coords.get((row["track_name"], row["artist_name"]))
                if point:
                    points.append([round(point[0], 4), round(point[1], 4), row["track_name"], row["artist_name"]])
            groups.append({"id": cluster, "count": len(positions), "representatives": representatives, "points": points})
        groups.sort(key=lambda group: int(group["count"]), reverse=True)
        output[person] = groups

    data = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    fragment = f'''<div id="taste-cluster-map">
  <style>
    #taste-cluster-map {{ color: var(--foreground); }}
    #taste-cluster-map .cluster-controls {{ display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 12px; }}
    #taste-cluster-map .cluster-option {{ text-align:left; min-width:150px; }}
    #taste-cluster-map .cluster-option .small {{ display:block; color:var(--muted-foreground); margin-top:2px; }}
    #taste-cluster-map .cluster-option[aria-pressed="true"] {{ outline:2px solid var(--ring); outline-offset:2px; }}
    #taste-cluster-map .plot {{ position:relative; }}
    #taste-cluster-map .frame {{ fill:none; stroke:var(--border); }}
    #taste-cluster-map .grid line {{ stroke:var(--border); stroke-opacity:.6; }}
    #taste-cluster-map .axis text {{ fill:var(--muted-foreground); font-size:12px; }}
    #taste-cluster-map .axis path {{ stroke:var(--border); }}
    #taste-cluster-map .axis-title {{ fill:var(--foreground); font-size:12px; }}
    #taste-cluster-map .point {{ opacity:.44; }}
    #taste-cluster-map .point.highlight {{ opacity:1; stroke:var(--foreground); stroke-width:1.4px; }}
    #taste-cluster-map .tooltip {{ position:absolute; pointer-events:none; display:none; max-width:260px; padding:8px 10px; background:var(--popover); color:var(--popover-foreground); border:1px solid var(--border); z-index:2; }}
    #taste-cluster-map .tooltip strong, #taste-cluster-map .tooltip span {{ display:block; }}
    #taste-cluster-map .detail {{ min-height:40px; }}
  </style>
  <h2>Taste clusters</h2>
  <div class="nav nav-pills" role="tablist" aria-label="Music library">
    <button class="nav-link active" id="cluster-jack" role="tab" aria-controls="cluster-panel" aria-selected="true" type="button" data-person="Jack">Jack</button>
    <button class="nav-link" id="cluster-sinclair" role="tab" aria-controls="cluster-panel" aria-selected="false" type="button" data-person="Sinclair">Sinclair</button>
  </div>
  <div id="cluster-panel" role="tabpanel" aria-labelledby="cluster-jack">
    <div class="cluster-controls" aria-label="Cluster filter"></div>
    <div class="plot"></div>
    <div class="detail text-small" aria-live="polite"></div>
  </div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {{
    const root = document.getElementById('taste-cluster-map');
    const data = {data};
    const colors = ['var(--viz-series-1)','var(--viz-series-2)','var(--viz-series-3)','var(--viz-series-4)'];
    let person = 'Jack'; let active = null;
    const plot = root.querySelector('.plot');
    const controls = root.querySelector('.cluster-controls');
    const detail = root.querySelector('.detail');
    const tooltip = document.createElement('div'); tooltip.className = 'tooltip'; tooltip.setAttribute('role','tooltip'); plot.appendChild(tooltip);
    function allPoints() {{ return data[person].flatMap(group => group.points.map(point => ({{...point, cluster:group.id}}))); }}
    function extent(values) {{ const e=d3.extent(values); const p=Math.max((e[1]-e[0])*.05,.01); return [e[0]-p,e[1]+p]; }}
    function renderControls() {{
      controls.replaceChildren();
      const options = [{{id:null, name:'All clusters', sub:`${{allPoints().length}} songs`}}, ...data[person].map((g,i) => ({{id:g.id,name:`Cluster ${{i+1}}`,sub:`${{g.count}} songs · ${{g.representatives[0][0]}}`}}))];
      options.forEach(option => {{ const button=document.createElement('button'); button.type='button'; button.className='btn cluster-option cursor-interaction'; button.setAttribute('aria-pressed',String(active===option.id)); button.innerHTML=`<span>${{option.name}}</span><span class="small">${{option.sub}}</span>`; button.addEventListener('click',()=>{{active=option.id; renderControls(); draw();}}); controls.appendChild(button); }});
    }}
    function draw() {{
      const points=allPoints(); const shown=active===null?points:points.filter(p=>p.cluster===active);
      const group=active===null?null:data[person].find(g=>g.id===active);
      detail.textContent=group ? `Cluster representative: “${{group.representatives[0][0]}}” — ${{group.representatives[0][1]}}. Nearby anchors: ${{group.representatives.slice(1).map(r=>`“${{r[0]}}”`).join(', ')}}.` : `All four clusters in ${{person}}’s embedded library. Select a cluster to isolate its songs.`;
      const width=Math.max(plot.clientWidth,320), height=Math.max(410,Math.min(560,width*.64)); const margin={{top:18,right:24,bottom:58,left:72}}, iw=width-margin.left-margin.right, ih=height-margin.top-margin.bottom;
      d3.select(plot).selectAll('svg').remove();
      const svg=d3.select(plot).append('svg').attr('viewBox',`0 0 ${{width}} ${{height}}`).attr('width','100%').attr('role','img').attr('aria-label',`UMAP map of ${{person}}’s four audio clusters`);
      svg.append('title').text(`${{person}}’s taste clusters`); svg.append('desc').text('Each point is a song, colored by its audio cluster. Select a cluster to focus on it.');
      const x=d3.scaleLinear().domain(extent(points.map(d=>d[0]))).range([margin.left,margin.left+iw]); const y=d3.scaleLinear().domain(extent(points.map(d=>d[1]))).range([margin.top+ih,margin.top]);
      svg.append('g').attr('class','grid').attr('transform',`translate(0,${{margin.top+ih}})`).call(d3.axisBottom(x).ticks(width<460?4:7).tickSize(-ih).tickFormat(''));
      svg.append('g').attr('class','grid').attr('transform',`translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-iw).tickFormat(''));
      svg.append('rect').attr('class','frame').attr('x',margin.left).attr('y',margin.top).attr('width',iw).attr('height',ih);
      svg.append('g').attr('class','axis').attr('transform',`translate(0,${{margin.top+ih}})`).call(d3.axisBottom(x).ticks(width<460?4:7)); svg.append('g').attr('class','axis').attr('transform',`translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(6));
      svg.append('text').attr('class','axis-title').attr('x',margin.left+iw/2).attr('y',height-12).attr('text-anchor','middle').text('UMAP dimension 1'); svg.append('text').attr('class','axis-title').attr('transform',`translate(18,${{margin.top+ih/2}}) rotate(-90)`).attr('text-anchor','middle').text('UMAP dimension 2');
      const marks=svg.append('g').selectAll('circle').data(shown).join('circle').attr('class','point').attr('cx',d=>x(d[0])).attr('cy',d=>y(d[1])).attr('r',3).attr('fill',d=>colors[d.cluster]);
      const hit=svg.append('rect').attr('x',margin.left).attr('y',margin.top).attr('width',iw).attr('height',ih).attr('fill','transparent').attr('data-chart-hit','');
      hit.on('pointermove',event=>{{ const [px,py]=d3.pointer(event,svg.node()); let best=null,dist=Infinity; shown.forEach(d=>{{const q=(x(d[0])-px)**2+(y(d[1])-py)**2;if(q<dist){{best=d;dist=q;}}}}); if(!best)return; marks.classed('highlight',d=>d===best); const clusterNo=data[person].findIndex(g=>g.id===best.cluster)+1; tooltip.replaceChildren(Object.assign(document.createElement('strong'),{{textContent:best[2]}}),Object.assign(document.createElement('span'),{{textContent:best[3]}}),Object.assign(document.createElement('span'),{{textContent:`Cluster ${{clusterNo}}`}})); tooltip.style.display='block'; const bounds=plot.getBoundingClientRect(); tooltip.style.left=`${{Math.min(event.clientX-bounds.left+12,bounds.width-270)}}px`; tooltip.style.top=`${{Math.max(event.clientY-bounds.top+12,0)}}px`; }}).on('pointerleave',()=>{{marks.classed('highlight',false);tooltip.style.display='none';}});
    }}
    root.querySelectorAll('[data-person]').forEach(button=>button.addEventListener('click',()=>{{person=button.dataset.person;active=null;root.querySelectorAll('[data-person]').forEach(b=>{{const chosen=b===button;b.classList.toggle('active',chosen);b.setAttribute('aria-selected',String(chosen));}});root.querySelector('#cluster-panel').setAttribute('aria-labelledby',button.id);renderControls();draw();}}));
    new ResizeObserver(draw).observe(plot); renderControls(); draw();
  }})();
  </script>
</div>
'''
    OUTPUT.write_text(fragment, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
