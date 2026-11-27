"""Create an inline PCA or UMAP exploration of the completed song embeddings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent
VISUAL_PATH = Path(
    "/Users/jack/.codex/visualizations/2026/10/21/01a15f46-f0fe-7930-8f38-653948aa064a/music-embedding-pca.html"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--umap", action="store_true", help="Render a UMAP projection instead of PCA.")
    args = parser.parse_args()

    with np.load(ROOT / "embeddings/song_embeddings.npz") as archive:
        isrcs = archive["isrc"].astype(str)
        embeddings = archive["embeddings"].astype(np.float64)

    with (ROOT / "embeddings/song_embedding_manifest.csv").open(encoding="utf-8", newline="") as source:
        catalog = {row["isrc"]: row for row in csv.DictReader(source)}

    if args.umap:
        import umap

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=20,
            min_dist=0.15,
            metric="cosine",
            random_state=42,
        )
        coordinates = reducer.fit_transform(embeddings)
        root_id = "music-embedding-umap"
        visual_path = VISUAL_PATH.with_name("music-embedding-umap.html")
        map_title = "Music embedding UMAP"
        x_title = "UMAP dimension 1"
        y_title = "UMAP dimension 2"
        detail_text = f"{len(isrcs):,} songs. UMAP uses cosine similarity, 20 neighbors, and a 0.15 minimum distance."
    else:
        centered = embeddings - embeddings.mean(axis=0, keepdims=True)
        _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
        coordinates = centered @ components[:2].T
        explained = singular_values**2 / (embeddings.shape[0] - 1)
        explained_ratio = explained / explained.sum()
        root_id = "music-embedding-pca"
        visual_path = VISUAL_PATH
        map_title = "Music embedding PCA"
        x_title = "Principal component 1"
        y_title = "Principal component 2"
        detail_text = (
            f"{len(isrcs):,} songs. PC1 explains {explained_ratio[0] * 100:.1f}% and "
            f"PC2 explains {explained_ratio[1] * 100:.1f}% of embedding variation."
        )

    label_index = {"Jack": 0, "Sinclair": 1, "Shared": 2}
    points = []
    for isrc, (x, y) in zip(isrcs, coordinates, strict=True):
        row = catalog[isrc]
        points.append(
            [
                round(float(x), 4),
                round(float(y), 4),
                label_index[row["library_label"]],
                row["track_name"],
                row["artist_name"],
            ]
        )

    data_json = json.dumps(points, ensure_ascii=False, separators=(",", ":"))
    fragment = f'''<div id="music-embedding-pca">
  <style>
    #music-embedding-pca {{ width: 100%; color: var(--foreground); }}
    #music-embedding-pca .pca-legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 10px; }}
    #music-embedding-pca .pca-legend button {{ appearance: none; background: transparent; border: 0; color: var(--foreground); padding: 2px 0; display: inline-flex; align-items: center; gap: 6px; }}
    #music-embedding-pca .pca-legend button[aria-pressed="false"] {{ color: var(--muted-foreground); text-decoration: line-through; }}
    #music-embedding-pca .pca-swatch {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
    #music-embedding-pca .pca-tooltip {{ position: absolute; pointer-events: none; background: var(--popover); color: var(--popover-foreground); border: 1px solid var(--border); padding: 8px 10px; max-width: 260px; z-index: 2; display: none; }}
    #music-embedding-pca .pca-tooltip strong, #music-embedding-pca .pca-tooltip span {{ display: block; }}
    #music-embedding-pca .pca-detail {{ min-height: 20px; }}
    #music-embedding-pca .pca-frame {{ fill: none; stroke: var(--border); stroke-width: 1; }}
    #music-embedding-pca .pca-grid line {{ stroke: var(--border); stroke-opacity: .65; }}
    #music-embedding-pca .pca-axis text {{ fill: var(--muted-foreground); font-size: 12px; }}
    #music-embedding-pca .pca-axis path {{ stroke: var(--border); }}
    #music-embedding-pca .pca-axis-title {{ fill: var(--foreground); font-size: 12px; }}
    #music-embedding-pca .pca-point {{ opacity: .58; }}
    #music-embedding-pca .pca-point.is-highlighted {{ opacity: 1; stroke: var(--foreground); stroke-width: 1.25; }}
  </style>
  <h2>{map_title}</h2>
  <div class="pca-legend" aria-label="Library categories">
    <button type="button" class="cursor-interaction" data-label="0" aria-pressed="true"><span class="pca-swatch" style="background:var(--viz-series-1)"></span>Jack</button>
    <button type="button" class="cursor-interaction" data-label="1" aria-pressed="true"><span class="pca-swatch" style="background:var(--viz-series-2)"></span>Sinclair</button>
    <button type="button" class="cursor-interaction" data-label="2" aria-pressed="true"><span class="pca-swatch" style="background:var(--viz-series-3)"></span>Shared</button>
  </div>
  <div class="pca-plot" style="position:relative"></div>
  <div class="pca-detail text-small text-muted" aria-live="polite">{detail_text}</div>
  <script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
  <script>
  (() => {{
    const root = document.getElementById('music-embedding-pca');
    const points = {data_json};
    const labels = ['Jack', 'Sinclair', 'Shared'];
    const colors = ['var(--viz-series-1)', 'var(--viz-series-2)', 'var(--viz-series-3)'];
    const visible = new Set([0, 1, 2]);
    const plot = root.querySelector('.pca-plot');
    const detail = root.querySelector('.pca-detail');
    const tooltip = document.createElement('div');
    tooltip.className = 'pca-tooltip';
    tooltip.setAttribute('role', 'tooltip');
    plot.appendChild(tooltip);

    function paddedExtent(values) {{
      const extent = d3.extent(values);
      const pad = Math.max((extent[1] - extent[0]) * .05, .01);
      return [extent[0] - pad, extent[1] + pad];
    }}

    function draw() {{
      const width = Math.max(plot.clientWidth, 320);
      const height = Math.max(420, Math.min(560, width * .63));
      const margin = {{ top: 18, right: 22, bottom: 62, left: 76 }};
      const innerWidth = width - margin.left - margin.right;
      const innerHeight = height - margin.top - margin.bottom;
      d3.select(plot).selectAll('svg').remove();
      const svg = d3.select(plot).append('svg')
        .attr('viewBox', `0 0 ${{width}} ${{height}}`)
        .attr('width', '100%')
        .attr('role', 'img')
        .attr('aria-label', 'Scatter plot of song embeddings reduced to two principal components, colored by music library category.');
      svg.append('title').text('{map_title}');
      svg.append('desc').text('Each point is one song embedding. Color indicates whether the song belongs to Jack, Sinclair, or both libraries.');
      const x = d3.scaleLinear().domain(paddedExtent(points.map(d => d[0]))).range([margin.left, margin.left + innerWidth]);
      const y = d3.scaleLinear().domain(paddedExtent(points.map(d => d[1]))).range([margin.top + innerHeight, margin.top]);
      const xAxis = d3.axisBottom(x).ticks(width < 460 ? 4 : 7);
      const yAxis = d3.axisLeft(y).ticks(6);
      svg.append('g').attr('class', 'pca-grid').attr('transform', `translate(0,${{margin.top + innerHeight}})`).call(d3.axisBottom(x).ticks(width < 460 ? 4 : 7).tickSize(-innerHeight).tickFormat(''));
      svg.append('g').attr('class', 'pca-grid').attr('transform', `translate(${{margin.left}},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-innerWidth).tickFormat(''));
      svg.append('rect').attr('class', 'pca-frame').attr('x', margin.left).attr('y', margin.top).attr('width', innerWidth).attr('height', innerHeight);
      svg.append('g').attr('class', 'pca-axis').attr('transform', `translate(0,${{margin.top + innerHeight}})`).call(xAxis);
      svg.append('g').attr('class', 'pca-axis').attr('transform', `translate(${{margin.left}},0)`).call(yAxis);
      svg.append('text').attr('class', 'pca-axis-title').attr('x', margin.left + innerWidth / 2).attr('y', height - 12).attr('text-anchor', 'middle').text('{x_title}');
      svg.append('text').attr('class', 'pca-axis-title').attr('transform', `translate(18,${{margin.top + innerHeight / 2}}) rotate(-90)`).attr('text-anchor', 'middle').text('{y_title}');
      const layer = svg.append('g');
      const marks = layer.selectAll('circle').data(points).join('circle')
        .attr('class', 'pca-point')
        .attr('cx', d => x(d[0])).attr('cy', d => y(d[1])).attr('r', d => d[2] === 2 ? 4.2 : 2.8)
        .attr('fill', d => colors[d[2]])
        .style('display', d => visible.has(d[2]) ? null : 'none');
      const overlay = svg.append('rect').attr('x', margin.left).attr('y', margin.top).attr('width', innerWidth).attr('height', innerHeight).attr('fill', 'transparent').attr('data-chart-hit', '').attr('data-chart-hover-overlay', 'cross-series');
      function nearest(event) {{
        const [px, py] = d3.pointer(event, svg.node());
        let best = null; let bestDistance = Infinity;
        points.forEach(point => {{
          if (!visible.has(point[2])) return;
          const distance = (x(point[0]) - px) ** 2 + (y(point[1]) - py) ** 2;
          if (distance < bestDistance) {{ best = point; bestDistance = distance; }}
        }});
        return best;
      }}
      overlay.on('pointermove', event => {{
        const point = nearest(event); if (!point) return;
        marks.classed('is-highlighted', d => d === point);
        tooltip.style.display = 'block';
        const title = document.createElement('strong'); title.textContent = point[3];
        const artist = document.createElement('span'); artist.textContent = point[4];
        const category = document.createElement('span'); category.textContent = labels[point[2]];
        tooltip.replaceChildren(title, artist, category);
        const bounds = plot.getBoundingClientRect();
        tooltip.style.left = `${{Math.min(event.clientX - bounds.left + 12, bounds.width - 270)}}px`;
        tooltip.style.top = `${{Math.max(event.clientY - bounds.top + 12, 0)}}px`;
      }}).on('pointerleave', () => {{ marks.classed('is-highlighted', false); tooltip.style.display = 'none'; }});
    }}

    root.querySelectorAll('button[data-label]').forEach(button => {{
      button.addEventListener('click', () => {{
        const label = Number(button.dataset.label);
        if (visible.has(label)) visible.delete(label); else visible.add(label);
        button.setAttribute('aria-pressed', String(visible.has(label)));
        detail.textContent = `${{Array.from(visible).map(i => labels[i]).join(', ') || 'No categories'}} shown. {len(points):,} songs total.`;
        draw();
      }});
    }});
    new ResizeObserver(draw).observe(plot);
    draw();
  }})();
  </script>
</div>
'''
    fragment = fragment.replace("music-embedding-pca", root_id)
    visual_path.parent.mkdir(parents=True, exist_ok=True)
    visual_path.write_text(fragment, encoding="utf-8")
    print(f"Wrote {visual_path} ({visual_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
