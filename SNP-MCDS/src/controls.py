"""Graph for the A17 control. No observations are used to build the graph."""
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict


@dataclass(frozen=True, slots=True)
class Rule:
    src: str
    lo: int
    consume: int
    produce: int
    channel: str
    # singleton unless span>1; then [lo,lo+span) with a periodic guard.
    span: int = 1
    period: int = 1
    residue: int = 0
    width: int = 1

    def enabled(self, k):
        u = k - self.lo
        return 0 <= u < self.span and self.residue <= u % self.period < self.residue + self.width


class Graph:
    def __init__(self, name, d, Q, stride=1, lag=7):
        assert d >= 1 and Q >= 1
        self.name, self.d, self.Q = name, d, Q
        self.stride, self.lag = stride, lag
        self.init = {}
        self.rules, self.edges = [], []
        self.book, self.arcs, self.pairs = defaultdict(dict), defaultdict(list), set()
        self.group = {}
        self.vocab = {}
        self.marker = 0
        self.maps = {}
        self.obs = 3  # tick reading MISS relative to record input

    def node(self, n, count=0):
        assert n not in self.init and n != 'ENV' and count >= 0
        self.init[n] = count
        return n

    def connect(self, a, b, label, delay=0):
        assert a in self.init and (b == 'ENV' or b in self.init)
        assert a != b and (a,b) not in self.pairs and delay >= 0 and label
        self.pairs.add((a,b))
        self.edges.append((a,b,label,delay))
        self.arcs[a,label].append((b,delay))

    def rule(self, n, k, c, p=0, ch='', span=1, period=1, residue=0, width=1):
        r = Rule(n,k,c,p,ch,span,period,residue,width)
        assert n in self.init and 0 < c <= k+residue and 0 <= p <= c
        assert bool(ch) == bool(p) and k > 0
        assert k % span == 0 and span % period == 0 and 0 <= residue < residue+width <= period
        assert self.group.setdefault(n,span) == span
        # Disjoint ranges or complementary halves of the same period.
        bucket = self.book[n].setdefault(k//span,[])
        for b in bucket:
            assert period == b.period and (residue+width <= b.residue or b.residue+b.width <= residue)
        self.rules.append(r)
        bucket.append(r)

    def choose(self, n, k):
        if k == 0: return None
        bucket = self.book[n].get(k//self.group[n])
        if bucket:
            for r in bucket:
                if r.enabled(k): return r
        return None

    def finish(self):
        assert self.book.keys() == self.init.keys()
        assert {(r.src,r.channel) for r in self.rules if r.produce} == self.arcs.keys()
        assert all(not self.choose(n,k) for n,k in self.init.items() if k)
        return self

    def info(self):
        return dict(model=self.name, d=self.d, levels=self.Q, neurons=len(self.init),
                    rules=len(self.rules), edges_inc_env=len(self.edges),
                    channel_labels=len({e[2] for e in self.edges}),
                    max_rules=max(Counter(r.src for r in self.rules).values()),
                    max_delay=max(e[3] for e in self.edges), lag=self.lag, stride=self.stride,
                    max_in_degree=max(Counter(e[1] for e in self.edges).values()),
                    max_rule_output=max(r.produce for r in self.rules),
                    max_guard=max(r.lo+r.span-1 for r in self.rules),
                    max_data_word=max(self.vocab.values()), marker=self.marker)

    def export(self):
        return dict(meta=self.info(), initial=self.init, rules=[asdict(r) for r in self.rules],
                    edges=self.edges, data_words=[[j,q,ph,u] for (j,q,ph),u in self.vocab.items()],
                    membership_addresses=[[j,q,*m] for (j,q),m in self.maps.items()])


def tail(g):
    g.node('MISS')
    for h in range(1,g.d+1):
        g.rule('MISS',h,h,1,'hit')
    g.node('COINCIDENCE')
    for h in (1,2,3):
        n = g.node(f'SHIFT_{h}')
        g.connect('MISS',n,'hit',g.stride*h)
        g.rule(n,1,1,1,'relay')
        g.connect(n,'COINCIDENCE','relay')
    g.rule('COINCIDENCE',1,1)
    g.rule('COINCIDENCE',2,2)
    g.rule('COINCIDENCE',3,3,1,'alarm')
    g.node('OUT')
    g.connect('COINCIDENCE','OUT','alarm')
    g.rule('OUT',1,1,1,'out')
    g.connect('OUT','ENV','out')


def front(g, routes, base=0, teacher=False):
    # Keep q information separate from phase. A single boundary row increments
    # the persistent IN state in the default version. No phase queries at runtime.
    g.marker = 0 if teacher else (base+g.Q if base else 2*g.Q+1)
    for j in range(g.d):
        n = g.node(f'IN_{j}',10)
        for q in range(1,g.Q+1):
            dst,label,delay,train,test = routes[j,q]
            if (n,dst) not in g.pairs: g.connect(n,dst,label,delay)
            assert g.arcs[n,label] == [(dst,delay)]
            raw = base+q-1 if base else q*2
            for phase,p in enumerate((train,test)):
                c = 2*g.Q+q if teacher and phase else raw
                g.vocab[j,q,phase] = c
                g.rule(n,10+phase*g.marker+c,c,p,label)


def separate(d=4,Q=100,teacher=True):
    """One memory cell per (channel, code). P2m uses 2q in both phases."""
    g = Graph('P2' if teacher else 'P2m',d,Q)
    tail(g)
    routes = {}
    for j in range(d):
        for q in range(1,Q+1):
            n = g.node(f'CELL_{j}_{q}')
            g.maps[j,q] = (n,2)
            routes[j,q] = n,f'q{q}',0,2,1
            g.connect(n,'MISS','miss')
            # An initial training pair is silent. A repeated pair restores the state to 2.
            g.rule(n,4,2)
            g.rule(n,3,1)  # Seen at test: consume just the query.
            g.rule(n,1,1,1,'miss')  # An unseen query sends one miss and leaves no memory.
    front(g,routes,teacher=teacher)
    return g.finish()
