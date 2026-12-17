"""Recompute the public synthetic measurements and render the README figure.

Run without arguments to check the committed figure, or use --write to regenerate.
Only the Python standard library is required.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parent / "docs/figures/wave.svg"
SECOND = 1_000_000
MINUTE = 60 * SECOND


def load():
    groups = defaultdict(list)
    with (HERE / "data/wave_timings.csv").open(newline="", encoding="ascii") as source:
        for row in csv.DictReader(source):
            key = (int(row["clients"]), row["profile"], int(row["batch"]))
            end, latency, wait = (int(row[name]) for name in ("end_us", "latency_us", "gate_wait_us"))
            if not 0 <= wait <= latency <= end or latency == 0 or (key[2] == 0 and wait):
                raise ValueError(f"Invalid timing in {key}")
            groups[key].append((end, latency, wait))
    expected = {(80, "continuous", 0): 3203, (80, "continuous", 6): 5126}
    for name, size in zip("ABC", [1683, 1214, 1220]):
        for batch in (0, 4, 6):
            expected[42, name, batch] = size
    if {k: len(v) for k, v in groups.items()} != expected:
        raise ValueError("Unexpected or incomplete set of runs")
    return groups


def p95(rows):
    times = sorted(latency for _, latency, _ in rows)
    return times[(95 * len(times) - 1) // 100] / SECOND


def change(after, before):
    return 100 * (after / before - 1)


def measure(groups):
    counts, tails, totals = {}, {}, {}
    for batch in (0, 6):
        series = groups[80, "continuous", batch]
        minutes = [[] for _ in range(10)]
        for row in series:
            minute = (row[0] - 10 * SECOND) // MINUTE
            if 0 <= minute < 10:
                minutes[minute].append(row)
        rows = [r for m in minutes for r in m]
        counts[batch] = list(map(len, minutes))
        tails[batch] = list(map(p95, minutes))
        totals[batch] = (len(rows) / 10, p95(rows), mean(counts[batch][-5:]))
        print(f"80 clients, batch {batch}: {len(rows)} valid, {len(rows)/10:.1f}/min, "
              f"P95 {p95(rows):.2f} s, last five {totals[batch][2]:.1f}/min")
    for batch in (0, 4, 6):
        pooled, duration = [], 0
        for profile in "ABC":
            rows = groups[42, profile, batch]
            elapsed = max(r[0] for r in rows)
            pooled.extend(rows)
            duration += elapsed
            print(f"42 clients, batch {batch}, {profile}: {len(rows)*MINUTE/elapsed:.2f}/min, "
                  f"P95 {p95(rows):.2f} s")
        print(f"42 clients, batch {batch}, pooled: {len(pooled)*MINUTE/duration:.1f}/min, "
              f"P95 {p95(pooled):.2f} s, mean wait {mean(r[2] for r in pooled)/1000:.1f} ms")
    return counts, tails, totals


def render(counts, tails, totals):
    # Opaque canvas and inline presentation attributes for light and dark README themes.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="510" '
           'viewBox="0 0 1200 510" role="img" aria-labelledby="title desc">',
           '<title id="title">Ten minutes of synthetic serving on two Ascend 910B3 NPUs</title>',
           '<desc id="desc">Completed requests per minute and the 95th percentile of '
           'response time for 80 clients, with coalescing off and on.</desc>',
           '<rect width="1200" height="510" rx="18" fill="#f6f8fb"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#152c41">']
    ink, muted, teal, clay = "#152c41", "#526378", "#00796b", "#b34a23"

    def text(x, y, value, size=17, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def path(d, color, width, dashed=False):
        dash = ' stroke-dasharray="8 6"' if dashed else ""
        svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                   f'stroke-linejoin="round"{dash}/>')

    text(36, 44, "2 × TP1    /    Ascend 910B3    /    80 concurrent clients", 23, ink, 700)
    for x, label, color, dashed in [(809, "Off", clay, True), (937, "Coalescing on", teal, False)]:
        path(f"M{x} 37h44", color, 4, dashed)
        text(x + 55, 44, label, 19, color, 700)
    for panel, (label, series, low, step, unit, precision) in enumerate([
        ("Valid completions per minute", counts, 200, 100, "/min", 1),
        ("End-to-end latency · P95", tails, 8, 4, "s", 2),
    ]):
        x = 24 + panel * 586
        svg.append(f'<rect x="{x}" y="72" width="566" height="374" rx="13" '
                   'fill="#fff" stroke="#dae2ec"/>')
        text(x + 22, 108, label, 21, ink, 700)
        old, new = totals[0][panel], totals[6][panel]
        text(x + 22, 151, f"{old:.{precision}f} → {new:.{precision}f} {unit}", 29, ink, 700)
        text(x + 540, 151, f"{change(new,old):+.1f}%", 28, teal, 700, "end")
        left = x + 65
        for tick in range(5):
            y = 388 - 50 * tick
            path(f"M{left} {y}h468", "#dee6ed", 1)
            text(left - 13, y + 6, low + step * tick, 16, muted, anchor="end")
        for minute in range(10):
            text(left + minute * 52, 418, minute + 1, 16, muted, anchor="middle")
        for batch, color in ((0, clay), (6, teal)):
            pts = [(left + i * 52, 388 - (v - low) * 50 / step) for i, v in enumerate(series[batch])]
            path("M" + " L".join(f"{px} {py:.2f}" for px, py in pts), color, 3.5, batch == 0)
            for px, py in pts:
                svg.append(f'<circle cx="{px}" cy="{py:.2f}" r="5" fill="{color}" '
                           'stroke="white" stroke-width="1.5"/>')
    text(36, 485, "Synthetic traffic · Each point covers one minute. Headlines use the full 600-second window.", 18, muted)
    text(1164, 485, "v1.5", 18, muted, 700, "end")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the SVG")
    args = parser.parse_args()
    image = render(*measure(load()))
    if args.write:
        FIGURE.write_text(image, encoding="utf-8")
    elif FIGURE.read_text(encoding="utf-8") != image:
        raise SystemExit("Figure differs from the CSV. Check source data before running --write.")
