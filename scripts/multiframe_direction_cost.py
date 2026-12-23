"""Offline walk-forward spot audit on local pre-lock BTC/SOL/JUP minute archives.

Run from checkout: python -B scripts/multiframe_direction_cost.py
No trading or live updates. No threshold selection from scored folds.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PAIRS=("BTCUSDT","SOLUSDT","JUPUSDT")
FRAMES={"1m":1,"5m":5,"15m":15,"1h":60,"4h":240,"1d":1440}
UTC=lambda s: pd.Timestamp(s,tz="UTC")
STOP=UTC("2026-02-14")
FOLDS=tuple(map(UTC,("2025-01-01","2025-07-01","2026-01-01","2026-02-14")))
COST=24.
ALT_COST=40.
L2=.03
ROOT=Path("data/minutes")

def read(pair):
    start="2024-01-01" if pair=="JUPUSDT" else "2021-01-01"
    starts=[(d,d+pd.offsets.MonthBegin(),d.strftime("%Y-%m"))
            for d in pd.date_range(UTC(start),UTC("2026-01-01"),freq="MS")]
    starts+=[(d,d+pd.Timedelta(days=1),d.strftime("%Y-%m-%d"))
             for d in pd.date_range(UTC("2026-02-01"),UTC("2026-02-13"),freq="D")]
    blocks=[]
    for d,end,key in starts:
        f=ROOT/f"{pair}-1m-{key}.zip"
        if not f.is_file() or f.is_symlink() or end>STOP:
            raise ValueError(f"Unapproved archive {f}")
        raw=pd.read_csv(f,header=None,usecols=[0,1,2,3,4,7,10])
        i=pd.DatetimeIndex(pd.to_datetime(raw.pop(0),unit="us" if d.year>=2025 else "ms",utc=True))
        v=raw.to_numpy(dtype=float)
        if (i.hasnans or not i.is_monotonic_increasing or not i.is_unique or
            i.min()<d or i.max()>=end or not i.floor("min").equals(i) or
            not np.isfinite(v).all() or (v[:,:4]<=0).any() or (v[:,4:]<0).any() or
            (v[:,5]>v[:,4]+.01).any()):
            raise ValueError(f"Invalid archive {f}")
        blocks.append(pd.DataFrame(v,index=i,columns=["o","hi","lo","c","q","buy"]))
    data=pd.concat(blocks)
    if not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Bad combined timestamps")
    return data

def features(data,m):
    freq=f"{m}min"; t=pd.Timedelta(minutes=m)
    bars=data.resample(freq).agg(o=("o","first"),hi=("hi","max"),lo=("lo","min"),
        c=("c","last"),q=("q","sum"),buy=("buy","sum"),n=("c","count"))
    bars=bars.drop(columns="n").where(bars.n.eq(m),axis=0)
    bars.index=bars.index+t
    # Trade at the next minute open, plus one additional minute of latency
    # for all horizons except 1m (where that would consume the entire horizon).
    delay=pd.Timedelta(minutes=int(m>1))
    entry=data.o.reindex(bars.index+delay).to_numpy()
    r=np.log(bars.c).diff(); p=r.gt(0).astype(float).where(r.notna())
    window=90 if m==1440 else 720
    prev=p.shift(); count=prev.rolling(window).sum(); hit=(prev*p).rolling(window).sum()
    prob=(hit.where(p==1,p.rolling(window).sum()-hit)+(10 if m==1440 else 50))/(count.where(p==1,window-count)+(20 if m==1440 else 100))
    vol=r.rolling(24).std().clip(lower=1e-5)
    signed=(2*bars.buy-bars.q)/bars.q.where(bars.q>0)
    # A complete no-trade bar is neutral flow, not missing; incomplete bars stay missing.
    signed=signed.mask(bars.q.eq(0),0)
    turn=np.log1p(bars.q)
    span=np.log(bars.hi/bars.lo)
    result=pd.DataFrame({
        "r1":r/vol, "r3":r.rolling(3).sum()/vol, "r12":r.rolling(12).sum()/vol,
        "relvol":np.log(vol/vol.rolling(24).mean()),
        "span":span/vol, "body":np.log(bars.c/bars.o)/vol,
        "flow":signed, "flow3":signed.rolling(3).mean(),
        "flowdiv":signed-np.sign(r)*np.minimum(abs(r/vol),1),
        "qsurprise":turn-turn.rolling(24).median(),
        "utc_sin":np.sin(2*np.pi*(bars.index.hour+bars.index.minute/60)/24),
        "utc_cos":np.cos(2*np.pi*(bars.index.hour+bars.index.minute/60)/24),
        "weekend":(bars.index.day_of_week>=5).astype(float),
        "reference":prob,"last":r,"scale":vol,"target":bars.index+t,
        "direction":np.sign(bars.c.shift(-1)-bars.c),
        "gross":np.log(bars.c.shift(-1)/entry)*10000,
    },index=bars.index).replace([np.inf,-np.inf],np.nan)
    result=result.loc[result.target<STOP].dropna()
    return result

PRICE=["r1","r3","r12","relvol","span","body"]
SETS={"price":PRICE,"pressure":PRICE+["flow","flow3","flowdiv","qsurprise"],
      "time":PRICE+["utc_sin","utc_cos","weekend"]}

def predict(train,test,cols):
    a=np.clip(train[cols].to_numpy(),-8,8); b=np.clip(test[cols].to_numpy(),-8,8)
    mean=a.mean(0); std=np.maximum(a.std(0),1e-7)
    a=(a-mean)/std; b=(b-mean)/std
    # Fits are independent: hit rate does not optimize or decide the dollar return.
    direction=train.direction.gt(0).to_numpy(dtype=float)-.5
    gross=np.clip(train.gross.to_numpy()/(10000*train.scale.to_numpy()),-8,8)
    y=np.column_stack((direction,gross)); bias=y.mean(0)
    gram=a.T@a/len(a)+L2*np.eye(a.shape[1])
    w=np.linalg.solve(gram,a.T@y/len(a))
    p=b@w+bias
    return p[:,0]>.0,p[:,1]*test.scale.to_numpy()*10000

def week_ci(values,index,stage):
    w=index.normalize()-pd.to_timedelta(index.day_of_week,unit="D")
    agg=pd.Series(values,index=index).groupby(w).agg(["sum","size"]).to_numpy()
    gen=np.random.default_rng(381)
    pick=agg[gen.integers(len(agg),size=(4000,len(agg)))].sum(axis=1)
    return np.quantile(pick[:,0]/pick[:,1],stage).tolist()

def run(pair,name,m,data):
    g=features(data,m)
    n=sum(max(0,int((b-a)/pd.Timedelta(minutes=m))-1) for a,b in zip(FOLDS[:-1],FOLDS[1:]))
    chunks=[]
    for a,b in zip(FOLDS[:-1],FOLDS[1:]):
        fit=g.loc[g.target<a]
        test=g.loc[(g.index>=a)&(g.target<b)]
        if len(fit)<(120 if m==1440 else 200) or test.empty: raise ValueError(f"Insufficient data {pair} {name} {a}")
        row=test[["direction","gross"]].copy()
        row["reference"]=test.reference>.5
        row["rev"]=test["last"]<=0
        for key,cols in SETS.items():
            row[key],row["ret_"+key]=predict(fit,test,cols)
        chunks.append(row)
    z=pd.concat(chunks)
    actual=z.direction.to_numpy(); fl=actual!=0
    hit=lambda signal: np.where(signal,actual==1,actual==-1)
    baseline=hit(z.reference); reversal=hit(z.rev)
    out={"pair":pair,"frame":name,"n":len(z),"scheduled":n,"flat":int((~fl).sum()),
         "baseline":float(baseline.mean()*100),"reversal":float(reversal.mean()*100),
         "always_long_net_bp_per_bar":float(z.gross.mean()-COST), "reference_up_rule_net_bp_per_bar":float(np.where(z.reference,z.gross-COST,0.).mean())}
    for k in SETS:
        a=hit(z[k]); gross=z.gross.to_numpy()
        # Same executions when stress-testing costs; changing costs does not change picks.
        trade=(z["ret_"+k].to_numpy()>COST)&z[k].to_numpy()
        costs=np.where(trade,gross-COST,0.)
        stress=np.where(trade,gross-ALT_COST,0.)
        out[k]={"accuracy":float(a.mean()*100),"delta_pp":float((a.mean()-baseline.mean())*100),
                "vs_rev_pp":float((a.mean()-reversal.mean())*100),
                "delta_ci_pp":week_ci(100*(a.astype(float)-baseline),z.index,(.0014,.9986)),
                "net_bp_per_bar":float(costs.mean()),"stress_bp_per_bar":float(stress.mean()),
                "net_ci_bp_per_bar":week_ci(costs,z.index,(.0014,.9986)),
                "trades":int(trade.sum()),
                "net_bp_per_trade":float(costs.sum()/trade.sum()) if trade.any() else None}
    return out

def self_test():
    i=pd.date_range(UTC("2024-06-01"),periods=1600,freq="min")
    p=100+np.sin(np.arange(len(i))/17)+np.arange(len(i))/200.
    d=pd.DataFrame(dict(o=p,hi=p+.02,lo=p-.02,c=p+.01,q=100.,buy=60.),index=i)
    a=features(d,1); t=i[1200]
    if t not in a.index: raise AssertionError("clock guard vacuous")
    altered=d.copy(); altered.loc[t,["hi","lo","c"]]*=.9
    b=features(altered,1)
    np.testing.assert_allclose(a.loc[t,SETS["pressure"]].to_numpy(dtype=float),
                               b.loc[t,SETS["pressure"]].to_numpy(dtype=float))
    assert a.loc[t,"gross"]!=b.loc[t,"gross"] or a.loc[t,"direction"]!=b.loc[t,"direction"]
    assert t not in features(d.drop(i[1199]),1).index
    assert (a.target<STOP).all()
    print("Synthetic guards passed: feature time, future change, missing candle and stop.",flush=True)

if __name__=="__main__":
    self_test()
    for pair in PAIRS:
        data=read(pair)
        for name,m in FRAMES.items():
            if "--daily-only" in sys.argv and name!="1d": continue
            print(json.dumps(run(pair,name,m,data),allow_nan=False),flush=True)
