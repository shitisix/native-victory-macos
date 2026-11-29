#!/usr/bin/env python3
"""Publish gate over snapshot-judge results (one <hash>.tsv per shader; rows: hash nth mode verdict detail).
usage: gate.py [--names names.tsv] DIR [DIR...]   (later DIRs override earlier ones per hash)
Interval mode (judge flag JUDGE_INTERVAL, default on) appends '; interval PASS|FAIL' to an APPROX row;\nthe 'interval' gate also passes APPROX > 2 ulp rows marked PASS (temporal ones still fail). Both gates print.
Gate: MATCH, MATCH-UNORDERED pass; MISMATCH-APPROX passes if 'maxulp N' <= 2, unless the shader is
temporal/accumulating (name regex below), which must be bit-exact (APPROX fails); UNCAPTURED, HARNESS, CRASH
are judge issues; RACE separate; everything else fails. A hash takes its worst verdict over both modes."""
import sys, os, re, collections
TEMPORAL = re.compile(r'temporal|taa|history|accumulat|reproject|disocclusion', re.I)
args = sys.argv[1:]; names = {}
if args and args[0] == '--names':
    for l in open(args[1]):
        f = l.rstrip('\n').split('\t')
        if len(f) > 2: names[f[0]] = f[1] + ':' + f[2]
    args = args[2:]
rows = {}
for d in args:
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.tsv'): continue
        h = fn[:-4]; cur = []
        for l in open(os.path.join(d, fn)):
            f = l.rstrip('\n').split('\t')
            if len(f) >= 5 and f[3] not in ('RAN', 'READ'): cur.append(f)
        if cur: rows[h] = cur
def classify(h, f, interval=False):
    v, detail = f[3], f[4]
    if v in ('MATCH', 'MATCH-UNORDERED'): return ('pass', v)
    if v == 'MISMATCH-APPROX':
        m = re.search(r'maxulp (\d+)', detail)
        if not m: return ('fail', 'APPROX-unmeasured')
        if TEMPORAL.search(names.get(h, '')): return ('fail', 'APPROX-temporal')
        if int(m.group(1)) <= 2: return ('pass', 'APPROX<=2ulp')
        if interval and 'interval PASS' in detail: return ('pass', 'APPROX-interval')
        return ('fail', 'APPROX>2ulp')
    if v in ('UNCAPTURED', 'HARNESS', 'CRASH'): return ('judge', v)
    if v == 'RACE': return ('race', v)
    return ('fail', v)
rank = {'pass': 0, 'judge': 1, 'race': 2, 'fail': 3}
def summarize(label, interval):
    res = {}
    for h, fs in rows.items():
        cs = [classify(h, f, interval) for f in fs]
        res[h] = max(cs, key=lambda c: rank[c[0]])
    tot = collections.Counter(c[0] for c in res.values())
    by = collections.Counter(c[1] for c in res.values() if c[0] == 'fail')
    jb = collections.Counter(c[1] for c in res.values() if c[0] == 'judge')
    for h, c in sorted(res.items()):
        if c[0] == 'fail': print('FAIL', label, c[1], h, names.get(h, '?'))
    print('GATE %s: pass %d / fail %d (%s) / judge-issue %d (%s) / race %d  [of %d shaders]' % (
        label, tot['pass'], tot['fail'], ', '.join('%s %d' % kv for kv in sorted(by.items())),
        tot['judge'], ', '.join('%s %d' % kv for kv in sorted(jb.items())), tot['race'], len(res)))
summarize('strict', False)
summarize('interval', True)
