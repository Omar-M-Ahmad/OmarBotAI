"""Raw-market feature construction; deliberately avoids conventional indicators."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import math

@dataclass(frozen=True)
class Bar:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float

FEATURE_NAMES = ("ret_1","ret_2","ret_4","ret_8","body","upper_wick","lower_wick","range_pct","gap","volume_change","volume_pressure","close_location","path_efficiency","compression","expansion","higher_high_count","lower_low_count","drawdown_from_peak","rebound_from_trough","time_sin","time_cos")

def _safe_div(a:float,b:float)->float:
    return a/b if abs(b)>1e-12 else 0.0

def build_features(bars:list[Bar])->list[dict[str,float]]:
    out=[]; closes=[b.close for b in bars]
    for i,b in enumerate(bars):
        prev=bars[i-1] if i else b
        def ret(n:int)->float:
            return _safe_div(b.close-closes[i-n],closes[i-n]) if i>=n else 0.0
        window=bars[max(0,i-8):i+1]
        path=sum(abs(window[j].close-window[j-1].close) for j in range(1,len(window)))
        net=abs(window[-1].close-window[0].close) if len(window)>1 else 0.0
        ranges=[_safe_div(x.high-x.low,x.close) for x in window]
        avg_range=sum(ranges)/len(ranges) if ranges else 0.0
        prior=bars[max(0,i-8):i]
        hh=sum(1 for x in prior if b.high>x.high); ll=sum(1 for x in prior if b.low<x.low)
        peak=max(closes[max(0,i-20):i+1]); trough=min(closes[max(0,i-20):i+1])
        angle=(i%24)/24*2*math.pi
        f={"ret_1":ret(1),"ret_2":ret(2),"ret_4":ret(4),"ret_8":ret(8),
        "body":_safe_div(b.close-b.open,b.open),"upper_wick":_safe_div(b.high-max(b.open,b.close),b.close),
        "lower_wick":_safe_div(min(b.open,b.close)-b.low,b.close),"range_pct":_safe_div(b.high-b.low,b.close),
        "gap":_safe_div(b.open-prev.close,prev.close),"volume_change":_safe_div(b.volume-prev.volume,prev.volume) if i else 0.0,
        "volume_pressure":_safe_div(b.volume,sum(x.volume for x in window)/len(window))-1.0,
        "close_location":_safe_div(b.close-b.low,max(b.high-b.low,1e-12))*2-1,"path_efficiency":_safe_div(net,path),
        "compression":_safe_div(avg_range,max(ranges) if ranges else 0.0),
        "expansion":_safe_div(ranges[-1],avg_range)-1.0 if avg_range else 0.0,
        "higher_high_count":hh/8.0,"lower_low_count":ll/8.0,"drawdown_from_peak":_safe_div(b.close-peak,peak),
        "rebound_from_trough":_safe_div(b.close-trough,trough),"time_sin":math.sin(angle),"time_cos":math.cos(angle)}
        out.append({k:max(-10.0,min(10.0,v if isfinite(v) else 0.0)) for k,v in f.items()})
    return out

def load_csv(path:str)->list[Bar]:
    import csv
    bars=[]
    with open(path,newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f); required={"open","high","low","close","volume"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}; timestamp is optional")
        for i,row in enumerate(reader):
            vals={k:float(row[k]) for k in required}
            if min(vals["open"],vals["high"],vals["low"],vals["close"])<=0 or vals["volume"]<0:
                raise ValueError(f"Invalid OHLCV values on CSV row {i+2}")
            if vals["high"]<max(vals["open"],vals["close"],vals["low"]) or vals["low"]>min(vals["open"],vals["close"]):
                raise ValueError(f"Invalid OHLC bounds on CSV row {i+2}")
            bars.append(Bar(str(row.get("timestamp",i)),**vals))
    if len(bars)<100: raise ValueError("At least 100 bars are required")
    return bars
