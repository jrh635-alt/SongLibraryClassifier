"""Add Spotify features and held-out classifier errors to the existing UMAP."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("--d3", type=Path, help="Local D3 7.9.0 bundle for offline use")
parser.add_argument("--d3-license", type=Path, help="License to include with the offline D3 bundle")
args = parser.parse_args()
if args.d3 and not args.d3_license:
    parser.error("--d3 requires --d3-license")
output = Path(__file__).resolve().parent
source = (args.repo / "visuals/music-embedding-umap.html").read_text()
match = re.search(r"const points = (\[.*\]);", source)
points = json.loads(match[1])
with np.load(args.repo / "embeddings/song_embeddings.npz") as archive:
    ids, vectors = archive["isrc"], archive["embeddings"]
manifest = pd.read_csv(args.repo / "embeddings/song_embedding_manifest.csv").set_index("isrc")
catalog = pd.read_csv(args.repo / "combined_music_library.csv").set_index("isrc")
predictions = pd.read_csv(output / "logistic_held_out_predictions.csv").set_index("isrc")
labels = ["Jack", "Sinclair", "Shared"]
for point, isrc in zip(points, ids, strict=True):
    row = manifest.loc[isrc]
    assert point[2:] == [labels.index(row.library_label), row.track_name, row.artist_name]
    features = catalog.loc[isrc, ["energy", "tempo"]]
    point.extend([str(isrc), *(None if pd.isna(value) else float(value) for value in features)])

errors = predictions.loc[predictions.library_label.ne(predictions.mert_prediction)].copy()
errors["confidence"] = np.where(errors.mert_prediction.eq("Jack"),
                                errors.mert_jack_probability, 1 - errors.mert_jack_probability)
errors = errors.sort_values("confidence", ascending=False)
unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
indices = {isrc: i for i, isrc in enumerate(ids)}
cases = []
candidates = pd.concat([
    errors.loc[errors.library_label.eq("Jack")].head(1),
    errors.loc[errors.library_label.eq("Sinclair")],
    errors.sort_values("confidence"),
])
for isrc, row in candidates.iterrows():
    if len(cases) == 2 and row.confidence > 0.75:
        continue
    if any(case["artist_group"] == row.artist_group for case in cases):
        continue
    index = indices[isrc]
    scores = unit @ unit[index]
    scores[index] = -np.inf
    neighbors = scores.argsort()[-5:][::-1]
    cases.append(dict(index=index, artist_group=row.artist_group, predicted=row.mert_prediction,
                      confidence=row.confidence, fold=int(row.fold),
                      neighbors=[[int(i), float(scores[i])] for i in neighbors]))
    if len(cases) == 3:
        break
assert len(cases) == 3
def embed(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")

source = source[:match.start(1)] + embed(points) + source[match.end(1):]
source = source.replace('  <div class="pca-plot"', '''  <div class="controls">
    <label>Color by <select id="color-by"><option value="library">Library</option><option value="energy">Spotify energy</option><option value="tempo">Spotify tempo</option></select></label>
    <span id="scale-key" aria-live="polite"></span>
  </div>
  <div class="pca-plot"''')
source = source.replace('  <script src=', '''  <section aria-labelledby="error-heading">
    <h3 id="error-heading">Held-out MERT errors</h3>
    <p>Two confident errors in opposite directions and one closer to the decision threshold. The ring marks the song. Diamonds mark its closest tracks by cosine similarity in the original MERT embeddings.</p>
    <div id="case-buttons" class="controls"></div>
    <div id="case-detail" aria-live="polite"></div>
  </section>
  <script src=''', 1)
source = source.replace("    const plot =", f"    const cases = {embed(cases)};\n    const plot =")
source = source.replace("    function paddedExtent", '''    const select = root.querySelector('#color-by');
    const key = root.querySelector('#scale-key');
    const panel = root.querySelector('#case-detail');
    const caseButtons = root.querySelector('#case-buttons');
    const format = (value, digits) => value === null ? 'unavailable' : value.toFixed(digits);
    let activeCase = null;

    function selectCase(item) {
      activeCase = activeCase === item ? null : item;
      for (const [i, button] of Array.from(caseButtons.children).entries()) {
        button.setAttribute('aria-pressed', String(cases[i] === activeCase));
      }
      panel.replaceChildren();
      if (activeCase) {
        const point = points[item.index];
        const summary = document.createElement('p');
        summary.textContent = `${point[3]} · ${point[4]} | Actual ${labels[point[2]]} · Predicted ${item.predicted} (${item.confidence >= .9995 ? '>99.9' : (item.confidence * 100).toFixed(1)}%) · Fold ${item.fold} | Energy ${format(point[6], 2)} · Tempo ${format(point[7], 1)} BPM`;
        const list = document.createElement('ol');
        for (const [i, similarity] of item.neighbors) {
          const neighbor = points[i];
          const li = document.createElement('li');
          li.textContent = `${neighbor[3]} · ${neighbor[4]} · ${labels[neighbor[2]]} | Cosine ${similarity.toFixed(3)} · Energy ${format(neighbor[6], 2)} · Tempo ${format(neighbor[7], 1)} BPM`;
          list.append(li);
        }
        panel.append(summary, list);
      }
      draw();
    }

    for (const item of cases) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = points[item.index][3];
      button.setAttribute('aria-pressed', 'false');
      button.addEventListener('click', () => selectCase(item));
      caseButtons.append(button);
    }
    select.addEventListener('change', draw);

    function paddedExtent''')
source = source.replace("      const layer = svg.append('g');", '''      const feature = {energy: 6, tempo: 7}[select.value];
      const extent = feature === 6 ? [0, 1] : d3.extent(points.map(d => d[7]).filter(v => v !== null));
      const scale = d3.scaleSequential(d3.interpolateViridis).domain(extent);
      key.textContent = feature ? `${extent[0].toFixed(feature === 6 ? 1 : 0)} → ${extent[1].toFixed(feature === 6 ? 1 : 0)}${feature === 7 ? ' BPM' : ''} · Gray = unavailable` : '';
      key.classList.toggle('gradient', Boolean(feature));
      const layer = svg.append('g');''')
source = source.replace(".attr('fill', d => colors[d[2]])", ".attr('fill', d => feature ? (d[feature] === null ? '#64748b' : scale(d[feature])) : colors[d[2]])")
source = source.replace("      const overlay =", '''      if (activeCase) {
        const point = points[activeCase.index];
        svg.append('circle').attr('cx', x(point[0])).attr('cy', y(point[1]))
          .attr('r', 9).attr('fill', 'none').attr('stroke', '#fff').attr('stroke-width', 2.5);
        svg.append('g').selectAll('path').data(activeCase.neighbors).join('path')
          .attr('d', d3.symbol().type(d3.symbolDiamond).size(64))
          .attr('transform', ([i]) => `translate(${x(points[i][0])},${y(points[i][1])})`)
          .attr('fill', 'none').attr('stroke', '#ffdf74').attr('stroke-width', 2);
      }
      const overlay =''')
source = source.replace("        tooltip.replaceChildren(title, artist, category);", """        const features = document.createElement('span');
        features.textContent = `Energy ${format(point[6], 2)} · Tempo ${format(point[7], 1)} BPM`;
        tooltip.replaceChildren(title, artist, category, features);""")
source = source.replace("by music library category.", "by library or Spotify feature.").replace("Color indicates whether the song belongs to Jack, Sinclair, or both libraries.", "Use Color by to switch between library, Spotify energy, and Spotify tempo.")
if args.d3:
    script = args.d3.read_text().replace("</script", r"<\/script")
    license_text = args.d3_license.read_text().replace("--", "—")
    source = re.sub(r'<script src="https://cdn.jsdelivr.net/npm/d3[^"]+"></script>',
                    lambda _: f"<!--\n{license_text}-->\n<script>{script}</script>", source, count=1)
page = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Musical taste in embedding space</title>
<style>
:root{color-scheme:dark;--foreground:#f0f5fa;--muted-foreground:#aab8ca;--border:#314155;
--popover:#182637;--popover-foreground:#fff;--viz-series-1:#67b3ff;--viz-series-2:#ff9d73;--viz-series-3:#d2a6ff}
body{margin:0;background:#101925;color:var(--foreground);font:16px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:24px} h2,h3{margin:0 0 8px}
section{border-top:1px solid var(--border);margin-top:20px;padding-top:18px}
section p,.pca-detail{color:var(--muted-foreground)} .controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
button,select{font:inherit;color:inherit;background:#182637;border:1px solid #526579;border-radius:6px;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{border-color:#ffdf74;color:#ffdf74}
.gradient::before{content:"";display:inline-block;width:92px;height:10px;margin-right:8px;background:linear-gradient(90deg,#440154,#21918c,#fde725)}
</style><main>''' + source + '</main></html>'
(output / "music-embedding-demo.html").write_text(page)
for case in cases:
    print(points[case["index"]][3:6], "→", case["predicted"], round(case["confidence"], 3))
