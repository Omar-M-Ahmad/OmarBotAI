from omarbotai.market import Bar,build_features
from omarbotai.genetics import Genome,Node
from omarbotai.backtest import run_backtest

def test_backtest_returns_finite_metrics():
    bars=[]; p=100.0
    for i in range(150):
        q=p*(1.002 if i%3 else .997)
        bars.append(Bar(str(i),p,max(p,q)*1.002,min(p,q)*.998,q,100+i)); p=q
    g=Genome(Node("gt",children=(Node("feature","ret_1"),Node("const",-1))),Node("gt",children=(Node("feature","ret_1"),Node("const",10))),.02,.04,20,.1)
    r=run_backtest(bars,build_features(bars),g)
    assert r.final_equity>0 and 0<=r.max_drawdown_pct<=100 and r.fees_paid>=0
