"""Conservative long-only spot backtester."""
from __future__ import annotations
from dataclasses import dataclass
from math import sqrt
from .market import Bar
from .genetics import Genome
@dataclass
class Result:
    initial_cash:float
    final_equity:float
    total_return_pct:float
    max_drawdown_pct:float
    sharpe_ratio:float
    trades:int
    wins:int
    win_rate_pct:float
    fees_paid:float
    exposure_pct:float
    fitness:float=0.0

def run_backtest(bars:list[Bar],features:list[dict[str,float]],genome:Genome,initial_cash:float=1000.0,fee_rate:float=.001,slippage:float=.0005)->Result:
    cash,qty,entry_price,entry_i=initial_cash,0.0,0.0,-1
    stop,target,fees,wins,trades=0.0,0.0,0.0,0,0
    curve=[]; invested=0
    for i,bar in enumerate(bars):
        if qty:
            invested+=1; exit_price=None
            if bar.low<=stop: exit_price=stop*(1-slippage)
            elif bar.high>=target: exit_price=target*(1-slippage)
            elif bool(genome.exit.evaluate(features[i])) or i-entry_i>=genome.max_hold: exit_price=bar.close*(1-slippage)
            if exit_price is not None:
                proceeds=qty*exit_price; fee=proceeds*fee_rate; cash+=proceeds-fee; fees+=fee
                wins+=int(proceeds-fee-qty*entry_price>0); trades+=1; qty,entry_price,entry_i=0.0,0.0,-1
        elif i>0 and cash>0 and bool(genome.entry.evaluate(features[i])):
            px=bar.close*(1+slippage); budget=min(cash,cash*genome.risk_fraction/max(genome.stop_loss,.003))
            spend=min(cash,max(0.0,budget)); fee=spend*fee_rate; qty=max(0.0,(spend-fee)/px)
            cash-=spend; fees+=fee; entry_price,entry_i=px,i; stop,target=px*(1-genome.stop_loss),px*(1+genome.take_profit)
        curve.append(cash+qty*bar.close)
    if qty:
        proceeds=qty*bars[-1].close*(1-slippage); fee=proceeds*fee_rate; cash+=proceeds-fee; fees+=fee
        wins+=int(proceeds-fee-qty*entry_price>0); trades+=1; curve[-1]=cash
    peak=initial_cash; dd=0.0
    for eq in curve:
        peak=max(peak,eq)
        if peak: dd=max(dd,(peak-eq)/peak)
    rets=[y/x-1 if x else 0.0 for x,y in zip(curve,curve[1:])]
    if len(rets)>1:
        mean=sum(rets)/len(rets); var=sum((x-mean)**2 for x in rets)/(len(rets)-1)
        sharpe=mean/sqrt(var)*sqrt(365*24) if var>1e-16 else 0.0
    else: sharpe=0.0
    final=curve[-1] if curve else initial_cash
    return Result(initial_cash,final,(final/initial_cash-1)*100,dd*100,sharpe,trades,wins,wins/trades*100 if trades else 0.0,fees,invested/max(1,len(bars))*100)

def score(r:Result)->float:
    if r.trades<3: return -100.0+r.trades
    return r.total_return_pct-1.35*r.max_drawdown_pct+min(max(r.sharpe_ratio,-2),4)*2.0-max(0,8-r.trades)*1.5
