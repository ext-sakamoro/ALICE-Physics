"""Prove (or not) that a killed child leaves the cut profile.
usage: prove_cut.py <instrumented lib test binary> <llvm-profdata> <out dir> [--runs 300] [--jobs 4]
Runs ONLY the suspect test, one directory per run, profile name %p-%m, so every file names its process.
In that test the processes are the harness (pid known here) and the broker's two children, nothing else.
PROOF  = at least one unreadable profile, and every unreadable one belongs to a child, never the harness.
exit 0 proof / 3 no cut file seen (not a disproof) / 1 invalid run (nothing compared, a cut harness file, a test not run)."""
import argparse,os,pathlib,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
T="eulerian_grid::multigrid_decomposed::tests::a_rank_that_exits_before_reaching_the_broker_is_an_error_within_the_deadline"
a=argparse.ArgumentParser(); a.add_argument("bin"); a.add_argument("profdata"); a.add_argument("out")
a.add_argument("--runs",type=int,default=300); a.add_argument("--jobs",type=int,default=4)
a.add_argument("--load",type=int,default=0,help="busy processes beside the runs"); a=a.parse_args()
out=pathlib.Path(a.out); out.mkdir(parents=True)   # must be new
def readable(f): return subprocess.run([a.profdata,"show",str(f)],capture_output=True).returncode==0
def env(d): return dict(os.environ,LLVM_PROFILE_FILE=str(d/"%p-%m.profraw"))
def one(i):
    d=out/f"{i:04}"; d.mkdir()
    p=subprocess.Popen([a.bin,"--exact",T,"--test-threads=1"],env=env(d),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    o=p.communicate()[0]
    if "1 passed" not in o: return i,None,o[-600:]
    rows=[(int(f.name.split("-")[0]),f.stat().st_size,readable(f)) for f in sorted(d.glob("*.profraw"))]
    if all(r[2] for r in rows): shutil.rmtree(d)     # keep only the evidence
    return i,(p.pid,rows),""
# life of a child that is never killed: an upper bound of its profile write time, for the broker's limit
d=out/"life"; d.mkdir(); life=[]
def child(_):
    t=time.monotonic(); subprocess.run([a.bin,"--exact","no_test_has_this_name","--test-threads=1"],env=env(d),stdout=subprocess.DEVNULL); return time.monotonic()-t
with ThreadPoolExecutor(a.jobs) as ex: life=sorted(ex.map(child,range(40)))
good=sorted(d.glob("*.profraw")); assert len(good)==40 and all(map(readable,good)),"unkilled children must all leave a readable profile"
cutcopy=out/"selfcheck.profraw"; cutcopy.write_bytes(good[0].read_bytes()[:4096*190]); assert not readable(cutcopy),"the reader must refuse a cut file"
full=good[0].stat().st_size
print(f"unkilled child: {len(good)} readable profiles of {full} bytes, life median {life[20]:.3f} s max {life[-1]:.3f} s"); shutil.rmtree(d)
busy=[subprocess.Popen([sys.executable,"-c","while True: pass"]) for _ in range(a.load)]
files=missing=0; cut=[]; bad=0
with ThreadPoolExecutor(a.jobs) as ex:
    for i,r,err in ex.map(one,range(a.runs)):
        if r is None: bad+=1; print("run",i,"did not pass:",err); continue
        pid,rows=r; files+=len(rows); missing+=3-len(rows)
        cut+=[(i,q,s,"harness" if q==pid else "child") for q,s,ok in rows if not ok]
for b in busy: b.kill(); b.wait()
for c in cut: print("CUT run %d pid %d %d bytes %s"%c)
print(f"runs {a.runs}, not passed {bad}, profiles read {files}, processes without a profile {missing}, cut {len(cut)}, load {a.load}")
if not cut: print(f"no cut seen: a rate of {1-0.05**(1/a.runs):.2%} per run or more would have shown with 95% probability; a lower rate is not excluded")
sys.exit(1 if bad or not files or any(c[3]=="harness" for c in cut) else 0 if cut else 3)
