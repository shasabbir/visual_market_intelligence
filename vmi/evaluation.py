import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, classification_report, confusion_matrix
from scipy.optimize import minimize_scalar
from scipy.special import softmax

def metrics(y,prob):
    y=np.asarray(y,dtype=int); prob=np.asarray(prob,dtype=float)
    pred=prob.argmax(1); confidence=prob.max(1); correct=pred==y
    ece=0.
    bins=np.minimum((confidence*10).astype(int),9)
    for index in range(10):
        mask=bins==index
        if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    return dict(macro_f1=float(f1_score(y,pred,labels=[0,1,2],average="macro",zero_division=0)),
        mcc=float(matthews_corrcoef(y,pred)),accuracy=float(correct.mean()),ece=float(ece),
        nll=float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-12,1)).mean()),
        brier=float(((prob-np.eye(3)[y])**2).sum(1).mean()),
        classwise=classification_report(y,pred,labels=[0,1,2],target_names=["down","flat","up"],zero_division=0,output_dict=True),
        confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist())

def calibrate(logits,y):
    def nll(log_t):
        p=softmax(logits/np.exp(log_t),axis=1)
        return -np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()
    fit=minimize_scalar(nll,bounds=(-3,3),method="bounded")
    return float(np.exp(fit.x))

def trading(predictions,threshold=.6,cost_bps=5,vol_threshold=None,universe=None):
    """Fixed hourly entry anchors: issue indices 2,6,10,...; entries 4,8,12,... ."""
    frame=predictions[predictions.bar_index.ge(2)&((predictions.bar_index-2)%4==0)].copy()
    if frame.empty: return {},pd.DataFrame()
    frame["trade"]=(frame.p_up>=threshold)&(frame.p_up>frame[["p_down","p_flat"]].max(axis=1))
    gross=frame.exit/frame.entry
    cost=cost_bps/10000
    frame["net_return"]=np.where(frame.trade,gross*(1-cost)/(1+cost)-1,0.)
    # Every instrument slot keeps an equal allocation; missing slots remain cash.
    symbols=sorted(universe if universe is not None else predictions.symbol.unique())
    if not set(predictions.symbol).issubset(set(symbols)): raise ValueError("Predictions outside the fixed economic universe")
    sessions=sorted(predictions.session.unique())
    slots=frame.pivot_table(index=["session","bar_index"],columns="symbol",values="net_return").reindex(columns=symbols).fillna(0)
    slot_return=slots.mean(axis=1)
    daily=slot_return.groupby(level=0).apply(lambda x:float(np.prod(1+x)-1)).reindex(sessions,fill_value=0)
    equity=(1+daily).cumprod(); drawdown=equity/equity.cummax().clip(lower=1)-1
    std=float(daily.std(ddof=1)); downside=np.sqrt(np.mean(np.minimum(daily,0)**2))
    stats=dict(net_return=float(equity.iloc[-1]-1),sharpe=float(np.sqrt(252)*daily.mean()/std) if std>0 else None,
        sortino=float(np.sqrt(252)*daily.mean()/downside) if downside>0 else None,
        max_drawdown=float(drawdown.min()),coverage=float(frame.trade.mean()),trades=int(frame.trade.sum()),
        turnover=float(2*frame.trade.sum()/len(symbols)),cost_bps_per_side=cost_bps)
    return stats,pd.DataFrame({"session":daily.index,"return":daily.values,"equity":equity.values})

def select_policy(predictions,universe=None):
    candidates=[]
    for q in [.50,.55,.60,.65,.70,.75]:
        stats,_=trading(predictions,q,5,universe=universe)
        if stats.get("coverage",0)>=.2: candidates.append((stats["net_return"],-q,q))
    # No feasible threshold is a real outcome: abstain rather than relax coverage on test.
    return max(candidates)[2] if candidates else None

def paired_bootstrap(a,b,repetitions=2000,block=5,seed=17):
    keys=["symbol","timestamp"] + (["seed"] if "seed" in a and "seed" in b else [])
    joined=a.merge(b,on=keys,suffixes=("_a","_b"),validate="one_to_one")
    if len(joined)!=len(a) or len(joined)!=len(b): raise ValueError("Paired bootstrap requires identical sample keys")
    if not np.array_equal(joined.y_a,joined.y_b): raise ValueError("Paired labels disagree")
    dates=np.array(sorted(joined.session_a.unique()))
    if len(dates)<block: raise ValueError("Insufficient days for block bootstrap")
    # F1 is a function of pooled counts. Pre-aggregate by session and seed to
    # preserve the original paired resampling unit without copying each bar.
    day_ids=np.searchsorted(dates,joined.session_a.to_numpy())
    pred_a=joined[["p_down_a","p_flat_a","p_up_a"]].to_numpy().argmax(1)
    pred_b=joined[["p_down_b","p_flat_b","p_up_b"]].to_numpy().argmax(1)
    y=joined.y_a.to_numpy()
    seeds=joined.seed.to_numpy() if "seed" in joined else np.zeros(len(joined))
    ids, seed_ids=np.unique(seeds,return_inverse=True)
    counts=np.zeros((len(dates),len(ids),2,3,3),dtype=np.int64)
    for side,prediction in enumerate((pred_a,pred_b)):
        np.add.at(counts,(day_ids,seed_ids,side,y,prediction),1)
    def score(indices):
        cm=counts[indices].sum(axis=0)
        denom=cm.sum(axis=-2)+cm.sum(axis=-1)
        diag=2*cm.diagonal(axis1=-2,axis2=-1)
        f1=np.divide(diag,denom,out=np.zeros_like(diag,dtype=float),where=denom!=0).mean(axis=-1)
        return float((f1[:,0]-f1[:,1]).mean())
    observed=score(np.arange(len(dates))); rng=np.random.default_rng(seed); samples=[]
    for _ in range(repetitions):
        days=[]
        while len(days)<len(dates):
            start=int(rng.integers(0,len(dates)-block+1)); days.extend(dates[start:start+block])
        samples.append(score(np.searchsorted(dates,days[:len(dates)])))
    samples=np.array(samples)
    # Centered bootstrap two-sided null test, not a raw sign-count 'p-value'.
    p=(1+np.sum(np.abs(samples-observed)>=abs(observed)))/(repetitions+1)
    return dict(delta=float(observed),ci95=np.quantile(samples,[.025,.975]).tolist(),p=float(p),block_days=block,
                repetitions=repetitions,unit="calendar trading day; instruments jointly resampled")

def holm(p_values):
    values=np.asarray(p_values); order=np.argsort(values); adjusted=np.empty(len(values))
    previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1,float(values[index])*(len(values)-rank))); adjusted[index]=previous
    return adjusted.tolist()

def risk_coverage(predictions):
    prob=predictions[["p_down","p_flat","p_up"]].to_numpy(); order=np.argsort(-prob.max(1))
    result=[]
    for q in np.linspace(.1,1,10):
        indices=order[:max(1,int(q*len(order)))]
        result.append(dict(coverage=float(q),risk=float((prob[indices].argmax(1)!=predictions.y.to_numpy()[indices]).mean())))
    return result
