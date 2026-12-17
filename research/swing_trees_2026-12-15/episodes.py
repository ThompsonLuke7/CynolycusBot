"""Retrospective opportunity coverage, disjoint 20-session entry windows per security life."""
import numpy as np
from judge import (N, START, CUT, END, panel, scores, outcomes, top, membership, pools,
                   momentum_candidate_mask, rank, paired)


def disjoint(cal, ids, hits):
    last=np.full(ids.max()+1,-20,dtype=int)
    for i in range(len(cal)):
        cols=np.flatnonzero(hits[i] & (last[ids[i]]+20<=cal[i]))
        last[ids[i,cols]]=cal[i]
        for j in cols:
            yield i,j


def random_first(ids, cal, entry, i, entity, ref, day_hit, size=250):
    # New uniform subset each day, independent across dates. Only count the first fill.
    survival=np.ones(len(i))
    early=np.zeros(len(i))
    index=np.full((len(cal),ids.max()+1),-1,dtype=np.int32)
    index[np.arange(len(cal))[:,None],ids]=np.arange(N)
    for gap in range(20):
        r=np.minimum(i+gap,len(cal)-1)
        col=index[r,entity]
        px=entry[r,col]
        eligible=(i+gap<len(cal))&(cal[r]<day_hit)&(col>=0)&np.isfinite(px)&(px>0)
        prob=eligible*(size/N)
        early+=survival*prob*(px<=ref*(1+.2/3))
        survival*=1-prob
    return (1-survival).sum(),early.sum()


def recheck(ids,cal,m,gate):
    # A past top-250 name that failed continuation may compete once on new confirmation.
    parked=membership(m,250)&~gate
    prior=np.zeros_like(gate)
    for i in range(1,len(m)):
        if cal[i]==cal[i-1]+1:
            prior[i]=np.isin(ids[i],ids[i-1,parked[i-1]])
    return prior&gate


def run(d,c,days,cal,ids,s,start,end):
    ix=np.flatnonzero((days>=start)&(cal+20<c.index.searchsorted(end)))
    y=outcomes(d,c,cal,ids,ix)
    print("period",start)
    baseline=y[:,:,0].mean(1)
    lists={k:v[ix] for k,v in pools(d).items()}
    for k,mask in lists.items():
        net=(y[:,:,0]*mask).sum(1)/250
        print(k,"positive basket, beat broad, beat broad minus 50% paired",round((net>0).mean(),5),
              round((net>baseline).mean(),5),np.round(paired((net>baseline)*1.-.5),5))
    i,j=np.array(list(disjoint(cal[ix],ids[ix],y[:,:,1]>0))).T
    entity=ids[ix[i],j]
    entry=d.entry_px.to_numpy().reshape(-1,N)[ix]
    ref=entry[i,j]
    paths=c.to_numpy()[cal[ix[i],None]+np.arange(1,21),entity[:,None]]
    assert ((paths/ref[:,None]-1).max(1)>=.20).all()
    day_hit=cal[ix[i]]+1+np.argmax(paths/ref[:,None]-1>=.20,axis=1)
    print("episodes",len(i),"unique",len(np.unique(entity)),"median days",np.median(day_hit-cal[ix[i]]))
    m,p,q,u=[s[k][ix] for k in "MPQU"]
    gate=momentum_candidate_mask(d).to_numpy().reshape(-1,N)[ix]
    retry=recheck(ids[ix],cal[ix],m,gate)
    for size in (10,50,250):
        print("random",size,"daily redraw expected any, early",np.round(random_first(ids[ix],cal[ix],entry,i,entity,ref,day_hit,size),2))
    ordinary=top(np.where(gate,m,-np.inf),10)
    # Reserve two seats, backfill from today's usual ranking when there is no retry.
    bonus=membership(np.where(retry,m,-np.inf),2)
    revised=top(np.where(gate,m+bonus*2,-np.inf),10)
    rows=np.arange(len(ix))[:,None]
    assert gate[rows,revised].all() and gate[rows,ordinary].all()
    change=(y[rows,revised]-y[rows,ordinary]).mean(1)
    displaced=(~membership(np.where(gate,m,-np.inf),10)[rows,revised]).sum()
    print("two recheck slots displaced",displaced,"net, hit, early loss paired vs gate")
    for k in range(3):
        print(np.round(paired(change[:,k]),6))
    flags={**lists,"gate":gate,"M250":membership(m,250),"M50":membership(m,50),
           "M":membership(m,10),"P":membership(p,10),"Q":membership(q,10),"U":membership(u,10),
           "split":membership(np.where(membership(m,5),2.,p),10),
           "combo":membership(rank(q)+rank(u),10),
           "Mliq":membership(np.where(lists["liq"],m,-np.inf),10),
           "Mgate":membership(np.where(gate,m,-np.inf),10),
           "retry":membership(np.where(gate,m+bonus*2,-np.inf),10)}
    # Only the first flag counts. Fill no later than the first +20% close.
    print("name,anchor day,any available before hit,first fill <= 6.67%,median sessions after anchor")
    for name,mask in flags.items():
        selected=np.nonzero(mask & np.isfinite(entry) & (entry>0))
        t,r=selected
        z=ids[ix[t],r]
        # Sorted by security life then decision day. No recovering price gaps with a late signal.
        stride=cal[-1]+1
        key=z*stride+cal[ix[t]]
        order=np.argsort(key)
        idx=np.searchsorted(key[order],entity*stride+cal[ix[i]])
        loc=order[np.minimum(idx,len(order)-1)]
        when=cal[ix[t[loc]]]
        ok=(z[loc]==entity)&(when<day_hit)&(when>=cal[ix[i]])
        delta=when-cal[ix[i]]
        early=ok&(entry[t[loc],r[loc]]<=ref*(1+.2/3))
        print(name,int((ok&(delta==0)).sum()),int(ok.sum()),int(early.sum()),np.median(delta[ok]))


if __name__=="__main__":
    args=panel()
    s=scores(args[0],list("MPQU"))
    for a,b in [(START,CUT),(CUT,END)]:
        run(*args,s,a,b)
