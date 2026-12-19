"""Run several scripts over several simulated matches and tabulate the results."""
import ast
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

DROPOUT = 0.0

def one(job):
    script, seed, latency = job
    out = subprocess.run([sys.executable, "sim/harness.py", script, "--seed", str(seed),
                          "--seconds", "100", "--latency", str(latency),
                          "--dropout", str(DROPOUT)],
                         capture_output=True, text=True, timeout=900)
    out = out.stdout.strip().splitlines()[-1]
    return job, ast.literal_eval(out)

if __name__ == "__main__":
    scripts = sys.argv[1].split(",")
    seeds = range(int(sys.argv[2]))
    latency = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    DROPOUT = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    jobs = [(s, seed, latency) for s in scripts for seed in seeds]
    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(one, jobs))
    for script in scripts:
        rows = [r for (s, _, _), r in results if s == script]
        got = sum(int(r["collected"].split("/")[0]) for r in rows)
        total = sum(int(r["collected"].split("/")[1]) for r in rows)
        zone = sum(r["in_zone"] for r in rows)
        print(f"\n{script}  (latency {latency} frames, marker dropout {DROPOUT:.0%})")
        print(f"  cubes {got}/{total}   in zone {zone}/{len(rows)}   "
              f"cmds/match {sum(r['cmds_sent'] for r in rows)/len(rows):.0f}   "
              f"L<->R flips/match {sum(r['L<->R'] for r in rows)/len(rows):.0f}   "
              f"S mid-match {sum(r['S_mid_match'] for r in rows)/len(rows):.1f}   "
              f"last cube avg {sum(r['last_cube_s'] or 0 for r in rows)/len(rows):.1f}s")
        for (s, seed, _), r in results:
            if s == script:
                print(f"    seed {seed}: {r}")
