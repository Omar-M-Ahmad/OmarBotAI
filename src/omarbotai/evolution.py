"""Population evolution, elitism and chronological validation."""
from __future__ import annotations
import random
from dataclasses import asdict
from .genetics import Genome,mutate,crossover,species_signature
from .market import Bar,build_features
from .backtest import run_backtest,score

def evaluate(g:Genome,bars:list[Bar],cash:float,fee:float,slippage:float,features:list[dict[str,float]]|None=None)->dict:
    feature_rows=features if features is not None else build_features(bars)
    r=run_backtest(bars,feature_rows,g,cash,fee,slippage); r.fitness=score(r)
    return asdict(r)

def evolve(bars:list[Bar],population_size:int=1000,generations:int=20,seed:int=42,initial_cash:float=1000.0,fee:float=.001,slippage:float=.0005,elite_fraction:float=.08,tournament_size:int=5)->dict:
    if population_size<10 or generations<1: raise ValueError("population_size must be >=10 and generations >=1")
    if len(bars)<300: raise ValueError("At least 300 bars are required")
    rng=random.Random(seed); split=int(len(bars)*.70); train,valid=bars[:split],bars[split:]
    if len(valid)<50: raise ValueError("Need at least 50 validation bars")
    train_features=build_features(train); validation_features=build_features(valid)
    pop=[Genome.random(rng,i) for i in range(population_size)]; history=[]; next_id=population_size
    for gen in range(generations):
        ranked=[( (m:=evaluate(g,train,initial_cash,fee,slippage,train_features))["fitness"],g,m) for g in pop]
        ranked.sort(key=lambda x:x[0],reverse=True); elite_n=max(2,int(population_size*elite_fraction))
        species={}
        for item in ranked:
            species.setdefault(species_signature(item[1]),[]).append(item)
        # Preserve the strongest representative from each niche before filling elite slots.
        niche_champions=[members[0] for members in species.values()]
        niche_champions.sort(key=lambda x:x[0],reverse=True)
        elites=niche_champions[:elite_n]
        if len(elites)<elite_n:
            elite_ids={id(x[1]) for x in elites}
            elites.extend(x for x in ranked if id(x[1]) not in elite_ids and len(elites)<elite_n)
        history.append({"generation":gen+1,"best_fitness":ranked[0][0],"median_fitness":ranked[len(ranked)//2][0],"best_train_return_pct":ranked[0][2]["total_return_pct"],"best_train_drawdown_pct":ranked[0][2]["max_drawdown_pct"],"unique_genomes":len({repr(x[1].to_dict()) for x in ranked}),"species_count":len(species)})
        pool=ranked[:max(elite_n,population_size//2)]; new=[x[1] for x in elites]
        while len(new)<population_size:
            p1=max(rng.sample(pool,min(tournament_size,len(pool))),key=lambda x:x[0])[1]
            if rng.random()<.7:
                p2=max(rng.sample(pool,min(tournament_size,len(pool))),key=lambda x:x[0])[1]; child=crossover(p1,p2,rng,next_id)
            else: child=mutate(p1,rng,next_id)
            next_id+=1; new.append(child)
        pop=new
    final=sorted(((evaluate(g,train,initial_cash,fee,slippage)["fitness"],g) for g in pop),key=lambda x:x[0],reverse=True)
    finalists=[{"genome":g.to_dict(),"train_fitness":fit,"validation":evaluate(g,valid,initial_cash,fee,slippage,validation_features)} for fit,g in final[:min(50,len(final))]]
    finalists.sort(key=lambda x:x["validation"]["fitness"],reverse=True)
    return {"config":{"population_size":population_size,"generations":generations,"seed":seed,"initial_cash":initial_cash,"fee_rate":fee,"slippage":slippage,"train_fraction":.70,"validation_fraction":.30},"bars":{"total":len(bars),"train":len(train),"validation":len(valid)},"history":history,"winner":finalists[0],"finalists":finalists,"warning":"Validation is not a fully untouched test set if repeatedly used for tuning. Reserve a later chronological holdout before claiming out-of-sample performance."}
