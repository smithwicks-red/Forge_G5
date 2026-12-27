#!/usr/bin/env python3
"""Rough PowerPC 7450-family cycle model for a compiled inner loop.

  cycle_model.py file.s FUNCTION_REGEX...

Takes the largest single-block loop of each matching function and repeats it.
Rules (MPC7450UM): dispatch 3 per cycle in order, at most 2 vector and 1
load/store; the vector queue (4) issues 2 per cycle in order, one per unit; the
integer queue 3 per cycle; completion queue 16, 3 per cycle. All data is
assumed to be in the L1, so real code is slower. A model, not a measurement."""
import collections, re, sys

VIU2 = re.compile(r'^(vmsum|vsum|vmul|vmladd|vmhadd)')
VFPU = re.compile(r'^(vmaddfp|vnmsubfp|vaddfp|vsubfp|vcfsx|vcfux|vctsxs|vctuxs|vrefp|vrfi)')
VPER = re.compile(r'^(vperm|vsplt|vsldoi|vmrg|vpk|vupk|vslo|vsro)')
LSU = re.compile(r'^(lvx|lvewx|lvehx|lvebx|lvsl|lvsr|lvxl|stv|lwz|lbz|lhz|lha|lfs|lfd|stw|stb|sth|stfs|stfd|dcbt|dcbz|dst|lmw|stmw)')

def unit(op):
    if VIU2.match(op): return 'VIU2', 4
    if VFPU.match(op): return 'VFPU', 4
    if VPER.match(op): return 'VPU', 2
    if op.startswith('v'): return 'VIU1', 1
    if LSU.match(op): return 'LSU', 3
    if op.startswith('b'): return 'BR', 0
    return 'IU', 1

def regs(op, args):
    r = re.findall(r'\b([rfv]\d+|cr\d|ctr)\b', args)
    if op.startswith(('stv', 'stw', 'stb', 'sth', 'stf', 'dcb', 'dst', 'cmp', 'mtctr', 'b')):
        return [], [x for x in r if x != 'r0' or op.startswith('st')]
    d, s = r[:1], r[1:]
    if op in ('lwzu', 'lvxu'): d = d + s[-1:]
    return d, s

def loops(lines):
    out, block, label = [], [], None
    for l in lines:
        m = re.match(r'^([L_]\w*):', l)
        if m:
            if m.group(1).startswith(('LFB', 'LFE', 'LVL', 'LBB', 'LBE', 'LCF')): continue
            label, block = m.group(1), []
            continue
        t = l.split(';')[0].split(None, 1)
        if not t or t[0].startswith('.'): continue
        op, args = t[0].rstrip('+-'), t[1] if len(t) > 1 else ''
        block.append((op, args))
        if op.startswith('b') and op not in ('bl', 'blr', 'bcl'):
            tgt = args.split(',')[-1].strip()
            if tgt == label: out.append(block)
            label, block = None, []
    return out

def simulate(block, n=40):
    # Register renaming: every instruction waits for the instructions that made
    # its inputs, not for register names.
    stream, last = [], {}
    for _ in range(n):
        for op, args in block:
            u, lat = unit(op)
            if u == 'BR': continue
            d, s = regs(op, args)
            deps = [last[x] for x in s if x in last]
            for x in d: last[x] = len(stream)
            stream.append((u, lat, deps))
    per = len(stream) // n
    done = [None] * len(stream)
    queues = {'V': [], 'I': [], 'L': []}
    width, cap = {'V': 2, 'I': 3, 'L': 1}, {'V': 4, 'I': 6, 'L': 3}
    kind = lambda u: 'L' if u == 'LSU' else 'I' if u == 'IU' else 'V'
    head = i = cyc = 0
    marks = {}
    while head < len(stream):
        k = 0
        while head < i and k < 3 and done[head] is not None and done[head] <= cyc:
            head += 1; k += 1
        for q in 'VIL':
            used, k = set(), 0
            while queues[q] and k < width[q]:
                j = queues[q][0]
                u, lat, deps = stream[j]
                if q == 'V' and u in used: break
                if any(done[x] is None or done[x] > cyc for x in deps): break
                done[j] = cyc + lat
                used.add(u); queues[q].pop(0); k += 1
        k = v = l = 0
        while i < len(stream) and k < 3 and i - head < 16:
            q = kind(stream[i][0])
            if len(queues[q]) >= cap[q] or (q == 'V' and v == 2) or (q == 'L' and l == 1): break
            queues[q].append(i)
            v += q == 'V'; l += q == 'L'; k += 1
            if i % per == 0: marks[i // per] = cyc
            i += 1
        cyc += 1
    a, b = n // 2, n - 5
    return (marks[b] - marks[a]) / (b - a)

def main():
    lines = open(sys.argv[1]).read().split('\n')
    for pat in sys.argv[2:]:
        name, body = None, []
        found = {}
        for l in lines:
            m = re.match(r'^(_[\w.]+):', l)
            if m: name = m.group(1)
            elif name and re.search(pat, name): pass
            if name and re.search(pat, name): found.setdefault(name, []).append(l)
        for name, body in found.items():
            ls = loops(body)
            if not ls: continue
            b = max(ls, key=len)
            c = collections.Counter(unit(o)[0] for o, _ in b)
            print('%6.0f cycles  %4d instructions (%s)  stvx %d  %s' % (simulate(b), len(b),
                  ' '.join('%s %d' % x for x in sorted(c.items())), sum(o == 'stvx' for o, _ in b), name[:90]))

if __name__ == '__main__':
    main()
