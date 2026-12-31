# Reference for the three-consecutive-record control in extra.py, not the
# Figure 10 decision rule. A hit in any channel extends the current streak.
def oracle(rows,fit):
    seen = [set(a) for a in zip(*rows[:fit])]
    out = [(0,0,0)]*fit
    chain = 0
    for row in rows[fit:]:
        s = sum(x not in seen[j] for j,x in enumerate(row))
        chain = chain+1 if s else 0
        # Trace fields: unseen-channel count, hit indicator, warning.
        out.append((s,int(s>0),int(chain>=3)))
    return out,seen
