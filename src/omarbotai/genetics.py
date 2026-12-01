"""Typed expression genomes and evolutionary operators."""
from __future__ import annotations
from dataclasses import dataclass
import random
from typing import Any
FEATURES=("ret_1","ret_2","ret_4","ret_8","body","upper_wick","lower_wick","range_pct","gap","volume_change","volume_pressure","close_location","path_efficiency","compression","expansion","higher_high_count","lower_low_count","drawdown_from_peak","rebound_from_trough","time_sin","time_cos")
NUM_OPS=("add","sub","mul","min","max","absdiff")
CMP_OPS=("gt","lt")
BOOL_OPS=("and","or")

@dataclass
class Node:
    op:str
    value:Any=None
    children:tuple["Node",...]=()
    def evaluate(self,features:dict[str,float])->float|bool:
        if self.op=="feature": return float(features.get(self.value,0.0))
        if self.op=="const": return float(self.value)
        v=[c.evaluate(features) for c in self.children]
        if self.op=="add": return _clip(float(v[0])+float(v[1]))
        if self.op=="sub": return _clip(float(v[0])-float(v[1]))
        if self.op=="mul": return _clip(float(v[0])*float(v[1]))
        if self.op=="min": return min(float(v[0]),float(v[1]))
        if self.op=="max": return max(float(v[0]),float(v[1]))
        if self.op=="absdiff": return abs(float(v[0])-float(v[1]))
        if self.op=="gt": return float(v[0])>float(v[1])
        if self.op=="lt": return float(v[0])<float(v[1])
        if self.op=="and": return bool(v[0]) and bool(v[1])
        if self.op=="or": return bool(v[0]) or bool(v[1])
        if self.op=="not": return not bool(v[0])
        return False
    def to_dict(self)->dict:
        return {"op":self.op,"value":self.value,"children":[c.to_dict() for c in self.children]}
    @classmethod
    def from_dict(cls,d:dict)->"Node":
        return cls(d["op"],d.get("value"),tuple(cls.from_dict(x) for x in d.get("children",[])))
    def size(self)->int: return 1+sum(c.size() for c in self.children)

def _clip(x:float)->float: return max(-10.0,min(10.0,x))
def random_num(rng:random.Random,depth:int)->Node:
    if depth<=0 or rng.random()<.35:
        return Node("feature",rng.choice(FEATURES)) if rng.random()<.75 else Node("const",round(rng.uniform(-1,1),3))
    return Node(rng.choice(NUM_OPS),children=(random_num(rng,depth-1),random_num(rng,depth-1)))
def random_bool(rng:random.Random,depth:int)->Node:
    if depth<=0 or rng.random()<.25:
        return Node(rng.choice(CMP_OPS),children=(random_num(rng,2),random_num(rng,2)))
    if rng.random()<.15: return Node("not",children=(random_bool(rng,depth-1),))
    return Node(rng.choice(BOOL_OPS),children=(random_bool(rng,depth-1),random_bool(rng,depth-1)))

@dataclass
class Genome:
    entry:Node
    exit:Node
    stop_loss:float
    take_profit:float
    max_hold:int
    risk_fraction:float
    lineage:tuple[int,...]=()
    @classmethod
    def random(cls,rng:random.Random,brain_id:int)->"Genome":
        return cls(random_bool(rng,2),random_bool(rng,2),rng.uniform(.008,.06),rng.uniform(.012,.15),rng.randint(4,96),rng.uniform(.05,.25),(brain_id,))
    def to_dict(self)->dict:
        return {"entry":self.entry.to_dict(),"exit":self.exit.to_dict(),"stop_loss":self.stop_loss,"take_profit":self.take_profit,"max_hold":self.max_hold,"risk_fraction":self.risk_fraction,"lineage":list(self.lineage)}
    @classmethod
    def from_dict(cls,d:dict)->"Genome":
        return cls(Node.from_dict(d["entry"]),Node.from_dict(d["exit"]),float(d["stop_loss"]),float(d["take_profit"]),int(d["max_hold"]),float(d["risk_fraction"]),tuple(d.get("lineage",[])))

def mutate(g:Genome,rng:random.Random,child_id:int)->Genome:
    en=g.entry if rng.random()>=.65 else random_bool(rng,rng.randint(1,3))
    ex=g.exit if rng.random()>=.65 else random_bool(rng,rng.randint(1,3))
    return Genome(en,ex,max(.003,min(.12,g.stop_loss*rng.uniform(.65,1.45))),max(.005,min(.30,g.take_profit*rng.uniform(.65,1.45))),max(2,min(240,int(g.max_hold*rng.uniform(.65,1.45)))),max(.01,min(.30,g.risk_fraction*rng.uniform(.7,1.3))),g.lineage+(child_id,))
def crossover(a:Genome,b:Genome,rng:random.Random,child_id:int)->Genome:
    return Genome(rng.choice([a.entry,b.entry]),rng.choice([a.exit,b.exit]),rng.choice([a.stop_loss,b.stop_loss]),rng.choice([a.take_profit,b.take_profit]),rng.choice([a.max_hold,b.max_hold]),rng.choice([a.risk_fraction,b.risk_fraction]),a.lineage[-2:]+b.lineage[-2:]+(child_id,))

def species_signature(g:Genome)->tuple:
    """Coarse structural niche key to discourage a single strategy family taking over."""
    features=set(); operators=set()
    def walk(node:Node)->None:
        operators.add(node.op)
        if node.op=="feature": features.add(str(node.value))
        for child in node.children: walk(child)
    walk(g.entry); walk(g.exit)
    risk_bucket=round(g.risk_fraction/.05)
    stop_bucket=round(g.stop_loss/.01)
    return tuple(sorted(features)),tuple(sorted(operators)),risk_bucket,stop_bucket
