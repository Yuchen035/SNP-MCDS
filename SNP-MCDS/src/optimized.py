"""Figure 10: stepwise SNP-MCDS simulation for four or fourteen sensor channels.

Shared read-only rule tables do not share neuron states. Synapses use compact
target identifiers. Table A18 uses 32-record batches and disables audit logging.
"""

import numpy as np

def iter_codes(train,test,mode,batch,quantize):
    """Batch only the input conversion; preserve the network state across batches."""
    d=train.shape[1]
    if mode=='packed':
        # Optional whole-fold buffer: one byte per code, filled in small batches.
        packed=bytearray((len(train)+len(test))*d)
        offset=0
        for x in (train,test):
            for start in range(0,len(x),batch):
                block=quantize(x[start:start+batch]).tobytes()
                packed[offset:offset+len(block)]=block
                offset+=len(block)
        for pos in range(0,offset,d):
            yield packed[pos:pos+d]
        return
    for x,limit in ((train,32),(test,batch)):
        # Training always uses the earlier batch size; vary test only.
        for start in range(0,len(x),limit):
            if mode=='lists':
                yield from quantize(x[start:start+limit]).tolist()
            elif mode=='bytes':
                block=quantize(x[start:start+limit]).tobytes()
                for pos in range(0,len(block),d):
                    yield block[pos:pos+d]
            else:
                raise ValueError(mode)


def input_step(f, index, length):
    """Map a zero-based test index to its input step, with three empty steps between sequences."""
    return f + 3 + index + 3*(index//length)


def shared_rules(d):
    # Each entry is (consume, emit, label) or None, indexed by the initial
    # spike count of the step. IN starts at 10 and switches to 21 after training.
    inp=[None]*32
    for q in range(1,6):
        inp[10+2*q]=(2*q,2,q)
        inp[21+2*q]=(2*q,1,q)
    # M[j,q] stores two spikes for a learned code. Only an unseen code signals MISS.
    mem=(None,(1,1,'m'),None,(1,0,None),(2,0,None))
    # MISS emits min(k, 2) on each h synapse; SHIFT relays preserve this intensity.
    miss=(None,)+tuple((k,min(k,2),'h') for k in range(1,d+1))
    shift=(None,(1,1,'i'),(2,2,'i'))
    # COINCIDENCE tests the three-record sum. OUT combines its one-bit
    # confirmation with the direct intensity and warns at a total of two or three.
    coin=(None,(1,0,None),(2,0,None),(3,1,'x'),(4,1,'x'),(5,1,'x'),(6,1,'x'))
    out=(None,(1,0,None),(2,1,'v'),(3,1,'v'))
    return (tuple(inp),)*d+(mem,)*(5*d)+(miss,shift,shift,shift,coin,out)

def compact_edges(d):
    # IN selects M[j,q] by label. Other neurons have one output label each.
    # Only MISS has delayed edges: SHIFT1, SHIFT2, SHIFT3 and OUT, in order.
    # The direct delay of three aligns the two inputs to OUT at step end t+6.
    miss=6*d
    coin=miss+4
    out=miss+5
    # Each input has five byte-sized target indices addressed by q - 1.
    if out>=255: raise ValueError("Target index exceeds the supported byte range.")
    targets=tuple(bytes(range(d+5*j,d+5*j+5)) for j in range(d))
    branches=((miss+1,1),(miss+2,2),(miss+3,3),(out,3))
    return targets+(miss,)*(5*d)+(branches,coin,coin,coin,out,-1)

def simulate(train, test, length, *, mode='bytes', batch=32, quantize=None, audit=None):
    """Start from normalized arrays; include quantization, construction and warning output."""
    if quantize is None:
        from dataflow import quantize
    f,d=train.shape
    if not f or not d or not len(test) or length<1 or len(test)%length or test.shape[1]!=d or batch<1:
        raise ValueError("Expected complete nonempty sequences with the same channel count in training and detection.")
    rows = iter_codes(train, test, mode, batch, quantize)
    rules = shared_rules(d)
    edges = compact_edges(d)
    miss = 6*d
    state = [10]*d + [0]*(len(rules)-d)
    # Separate current and next frontiers preserve synchronous rule selection.
    active, changed = [], []
    # Circular queue for this step and the next three; do not preload the fold.
    # Interleave targets and spike counts to avoid a tuple per transmission.
    queue = [[], [], [], []]
    warnings = np.zeros(len(test), dtype=np.bool_)
    last = input_step(f,len(test)-1,length)
    index, next_test = 0, f+3
    # The last result is due at last + 7. Later relay arrivals may still
    # activate forgetting rules. Drain them without injecting dummy records.
    last_output = last + 7
    t = 0
    while t <= last_output or active or any(queue):
        changed.clear()
        env = 0
        due = queue[t%4]
        for n in active:
            rule = rules[n][state[n]]
            if rule is None:
                continue
            consume, emit, label = rule
            state[n] -= consume
            if emit:
                if n == miss:
                    for dest, delay in edges[n]:
                        slot = queue[(t+delay)%4]
                        slot.append(dest)
                        slot.append(emit)
                else:
                    dest = edges[n][label-1] if n < d else edges[n]
                    due.append(dest)
                    due.append(emit)
        # Deliver after rule selection. Even zero-delay arrivals wait until the next step.
        events = iter(due)
        for dest in events:
            amount = next(events)
            if dest == -1:
                # Read OUT at input + 7 and skip the three empty steps between sequences.
                seq, pos = divmod(t - f - 10, length + 3)
                if seq < 0 or pos >= length or t > last_output:
                    raise RuntimeError("Warning outside a scheduled record output step.")
                warnings[seq*length + pos] = True
                env += amount
            else:
                state[dest] += amount
                # A memory neuron has one incoming synapse. At shared targets
                # count every arrival but schedule rule selection only once.
                if dest < miss or dest not in changed:
                    changed.append(dest)
        due.clear()
        # A single 11-spike signal per input changes the phase, not the memory.
        if t == f+1:
            for j in range(d):
                state[j] += 11
                changed.append(j)  # IN has no internal incoming edges.
        elif t < f or (index < len(test) and t == next_test):
            row = next(rows)
            if t >= f:
                index += 1
                next_test += 4 if index%length == 0 else 1
            for j,q in enumerate(row):
                state[j] += 2*q
                changed.append(j)
        active, changed = changed, active
        if audit is not None:
            audit[t] = (state[miss], state[miss+5], env)  # Evaluation only, outside A18.
        t += 1
    return warnings
