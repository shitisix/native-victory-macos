#!/usr/bin/env python3
"""Summary of a VICTORY_PROFILE=1 frame timeline over a range of rows.

    frames.py profile-frames.tsv [--from N] [--to M] [--world]

Medians and p95 of the numeric columns, the bounding lanes, and the median of each part of the
name=ms columns (locks, render_waits, busiest_title, host_other_top). --world starts at the first
row with draws above 1000 (the world's frames).
"""
import argparse, collections, re, statistics

def quantile(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, round((len(v) - 1) * q))] if v else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tsv')
    ap.add_argument('--from', dest='start', type=int, default=0)
    ap.add_argument('--to', type=int, default=None)
    ap.add_argument('--world', action='store_true')
    a = ap.parse_args()
    lines = [l.rstrip('\n').split('\t') for l in open(a.tsv)]
    head, rows = lines[0], lines[1:]
    if a.world:
        d = head.index('n_draw')
        a.start = next((i for i, r in enumerate(rows) if float(r[d]) > 1000), len(rows))
    rows = rows[a.start:a.to]
    print(f'rows {a.start}..{a.start + len(rows)} ({len(rows)} frames)')
    text = {'critical', 'locks', 'render_waits', 'busiest_title', 'host_other_top', 'chain', 'host_threads'}
    for i, h in enumerate(head[2:], 2):
        if h in text:
            continue
        v = [float(r[i]) for r in rows]
        if any(v):
            print(f'{h}\t{statistics.median(v):.2f}\t{quantile(v, 0.95):.2f}')
    print('\ncritical path')
    for k, n in collections.Counter(r[head.index('critical')] for r in rows).most_common():
        print(f'{k}\t{n}\t{100 * n / max(1, len(rows)):.0f}%')
    for col in ['locks', 'render_waits', 'host_other_top']:
        i = head.index(col)
        acc = collections.defaultdict(float)
        per = collections.defaultdict(list)
        for r in rows:
            for kv in r[i].split(','):
                if '=' in kv:
                    k, v = kv.rsplit('=', 1)
                    per[k].append(float(v))
        print(f'\n{col} (median ms a frame)')
        for k, v in sorted(per.items(), key=lambda x: -sum(x[1]))[:8]:
            v = v + [0.0] * (len(rows) - len(v))
            print(f'  {k}\t{statistics.median(v):.1f}')
    i = head.index('busiest_title')
    names = collections.Counter(r[i].split(':')[0] for r in rows)
    per = collections.defaultdict(list)
    for r in rows:
        p = r[i].split(':', 2)
        if len(p) == 3:
            per['cpu'].append(float(p[1].split('=')[1]))
            for kv in p[2].split(','):
                if '=' in kv:
                    k, v = kv.rsplit('=', 1)
                    per[k].append(float(v))
    print(f'\nbusiest title thread {names.most_common(3)}')
    for k, v in sorted(per.items(), key=lambda x: -sum(x[1]))[:8]:
        v = v + [0.0] * (len(rows) - len(v))
        print(f'  {k}\t{statistics.median(v):.1f}')

    if 'chain' in head:
        i = head.index('chain')
        shapes = collections.defaultdict(list)
        for r in rows:
            parts = r[i].split('>')
            if len(parts) < 2:
                continue
            # thread[cpu] > wait@obj=ms > thread[cpu] ...: the shape is the threads and waits.
            shape = tuple(p.split('[')[0] if k % 2 == 0 else re.sub(r'\(held \d+\)', '', p.split('=')[0]) for k, p in enumerate(parts))
            shapes[shape].append(parts)
        print('\nwait-for chain of the presenting thread (frames, then median ms per link)')
        for shape, frames in sorted(shapes.items(), key=lambda x: -len(x[1]))[:4]:
            print(f'  {len(frames)} frames')
            for k, name in enumerate(shape):
                vals = []
                for p in frames:
                    try:
                        vals.append(float(p[k].split('[')[1].rstrip(']')) if k % 2 == 0 else float(p[k].rsplit('=', 1)[1]))
                    except (IndexError, ValueError):
                        pass
                kind = 'cpu' if k % 2 == 0 else 'wait'
                held = [float(m.group(1)) for p in frames if k < len(p) for m in [re.search(r'\(held (\d+)\)', p[k])] if m]
                extra = f' (signaller held it {statistics.median(held):.0f})' if held else ''
                print(f'    {name}\t{kind} {statistics.median(vals) if vals else 0:.1f}{extra}')

    if 'host_threads' in head:
        i = head.index('host_threads')
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            for t in r[i].split(';'):
                p = t.split(':', 2)
                if len(p) < 3:
                    continue
                per[p[0]]['cpu'].append(float(p[1].split('=')[1]))
                for kv in p[2].split(','):
                    if '=' in kv:
                        k, v = kv.rsplit('=', 1)
                        per[p[0]][k].append(float(v))
        print('\nhost threads (median ms a frame)')
        for name, cols in sorted(per.items(), key=lambda x: -statistics.median(x[1]['cpu'] or [0])):
            parts = []
            for k, v in sorted(cols.items(), key=lambda x: -sum(x[1])):
                v = v + [0.0] * (len(rows) - len(v))
                parts.append(f'{k} {statistics.median(v):.1f}')
            print(f'  {name}: ' + ', '.join(parts[:9]))

main()
