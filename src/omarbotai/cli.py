from __future__ import annotations
import argparse,json,random,sys
from .market import load_csv,Bar
from .evolution import evolve
from .report import write_report

def synthetic_bars(n:int=1800,seed:int=7)->list[Bar]:
    rng=random.Random(seed); price=100.0; out=[]
    for i in range(n):
        regime=.00025 if (i//180)%2==0 else -.00012
        shock=rng.gauss(regime,.008); op=price; close=max(1,op*(1+shock))
        high=max(op,close)*(1+rng.random()*.004); low=min(op,close)*(1-rng.random()*.004)
        vol=max(1,rng.lognormvariate(5,.5)*(1+abs(shock)*30))
        out.append(Bar(str(i),op,high,low,close,vol)); price=close
    return out

def main()->None:
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        from .data_downloader import main as download_main
        download_main(sys.argv[2:])
        return
    ap=argparse.ArgumentParser(prog="omarbotai",description="Evolve original spot-trading logic from raw OHLCV data")
    ap.add_argument("--data",help="CSV with timestamp (optional), open, high, low, close, volume")
    ap.add_argument("--population",type=int,default=1000); ap.add_argument("--generations",type=int,default=20)
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--cash",type=float,default=1000.0)
    ap.add_argument("--fee",type=float,default=.001); ap.add_argument("--slippage",type=float,default=.0005)
    ap.add_argument("--out",default="reports"); ap.add_argument("--demo-data",action="store_true",help="Synthetic data smoke test only")
    args=ap.parse_args()
    bars=load_csv(args.data) if args.data else synthetic_bars() if args.demo_data else None
    if bars is None: ap.error("Provide --data path/to/ohlcv.csv or --demo-data for a synthetic smoke test")
    result=evolve(bars,args.population,args.generations,args.seed,args.cash,args.fee,args.slippage)
    jp,hp=write_report(result,args.out)
    print(json.dumps({"winner_validation":result["winner"]["validation"],"json_report":str(jp),"html_report":str(hp)},indent=2))

if __name__=="__main__": main()
