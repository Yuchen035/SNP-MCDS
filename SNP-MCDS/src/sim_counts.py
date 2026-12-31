"""accept one or two spikes. Sparse synchronous clock. Only declared guards, multiplicities and edges are used."""
from collections import defaultdict


def run(g, rows, fit, log=False):
    d, stride = g.d, g.stride
    assert 0 < fit < len(rows) and all(len(row)==d for row in rows)
    times = [i*stride + 2*(i>=fit) for i in range(len(rows))]
    todo = defaultdict(list)
    for ix,row in enumerate(rows):
        for j,q in enumerate(row):
            todo[times[ix]].append((f'IN_{j}',g.vocab[j,q,int(ix>=fit)]))
    # Mark the phase between the last training input and the first query.
    if g.marker:
        for j in range(d):
            todo[times[fit]-1].append((f'IN_{j}',g.marker))
    state = dict(g.init)
    active = set()
    moves = []
    peak = max(state.values())
    raw,outputs = {},{}
    fires = sent = 0
    input_total = sum(p for bag in todo.values() for _,p in bag)
    until = times[-1]+g.lag+3*stride+2
    for t in range(until+1):
        # The rule phase uses the state at step entry only.
        changed = set()
        for n in active:
            k = state[n]
            r = g.choose(n,k)
            if r is None: continue
            if n=='MISS': raw[t] = k
            fires += 1
            state[n] -= r.consume
            assert state[n]>=0
            changed.add(n)
            if log: moves.append((t,n,k,r.consume,r.produce,r.channel,state[n]))
            if r.produce:
                for b,delay in g.arcs[n,r.channel]:
                    todo[t+delay].append((b,r.produce))
                    sent += r.produce
        # Zero-delay arrivals are committed now and tested on the next step.
        for n,count in todo.pop(t,()):
            if n=='ENV':
                outputs[t] = outputs.get(t,0)+count
            else:
                state[n] += count
                peak = max(peak,state[n])
                changed.add(n)
        active = changed
    assert not todo and all(g.choose(n,k) is None for n,k in state.items())
    series = [(raw.get(t+g.obs,0),int(t+g.obs in raw),outputs.get(t+g.lag,0)) for t in times]
    assert sum(a for a,_,_ in series)==sum(raw.values())
    assert sum(c for _,_,c in series)==sum(outputs.values()) and all(v in (1,2) for v in outputs.values())
    assert not any(any(r) for r in series[:fit])
    return dict(series=series, final=state, moves=moves, times=times, outputs=outputs,
                stats=dict(peak_node=peak,rule_applications=fires,spikes_on_edges=sent,
                           external_spikes=input_total,first_env=min(outputs,default=None)))
