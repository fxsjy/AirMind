"""Regenerate the release chart from the wall decode rows in README.md."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = (root / 'README.md').read_text().splitlines()
labels = {'python': 'Python', 'yaml': 'YAML', 'chinese': 'Chinese', 'csv': 'CSV',
          'primes': 'Primes', 'copy': 'Zig copy', 'plain': 'Python · no spec'}
svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 552" role="img" aria-labelledby="title">
<title id="title">AirMind v0.4.1: wall decode throughput by task</title>
<rect width="960" height="552" rx="18" fill="#101c2c"/>
<g font-family="system-ui,sans-serif" fill="#eff6ff">
<text x="32" y="46" font-size="26" font-weight="700">Decode · wall tokens per second</text>
<text x="32" y="78" font-size="17" fill="#bbccde">M4 Pro · 48 GiB · GSQ-RCO-IQ3_XXS · three-run medians</text>
<text x="638" y="46" fill="#a2b6db" font-size="18">■ ee333c3</text>
<text x="786" y="46" fill="#53e3c0" font-size="18">■ af07a5e</text>''']
for i, (key, label) in enumerate(labels.items()):
    row, = [r for r in rows if r.startswith(f'| `{key}` ') and 'decode' in r]
    values = row.split('|')[2:5]
    y = 115 + i * 62
    svg.append(f'<text x="32" y="{y+18}" font-size="18">{label}</text>')
    for v, color, top in [(values[0], '#a2b6db', y), (values[2], '#53e3c0', y+22)]:
        width = round(float(v) * 4)
        svg.append(f'<rect x="205" y="{top}" width="{width}" height="14" rx="3" fill="{color}"/>')
        svg.append(f'<text x="{217+width}" y="{top+13}" font-size="16" fill="{color}">{v.strip()}</text>')
svg.append('</g></svg>')
(root / 'assets/metal-performance.svg').write_text('\n'.join(svg) + '\n')
