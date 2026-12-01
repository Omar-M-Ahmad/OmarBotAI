import random
from omarbotai.genetics import Genome,mutate,crossover

def test_genome_roundtrip_and_evolution():
    rng=random.Random(3); a=Genome.random(rng,1); restored=Genome.from_dict(a.to_dict())
    assert restored.entry.to_dict()==a.entry.to_dict()
    b=mutate(a,rng,2); c=crossover(a,b,rng,3)
    assert c.stop_loss>0 and c.take_profit>0
    assert c.entry.evaluate({"ret_1":.01}) in (True,False)
