"""Re-measure all three target_spaces under the corrected shoot-level split + permanent V7 gate.
Evaluation only — no model/loss/target_space code changed. Writes a run manifest per the task."""
import warnings, json, subprocess, time; warnings.simplefilter("ignore")
from pathlib import Path
from wb_x10.config import X10Config
from wb_x10.evaluation.benchmark import run_benchmark
from wb_x10.evaluation.stratified import format_stratified, stratified_metrics

BASE = "/Volumes/Work/aftershoot training catalog/kishor"
TRAIN = [f"{BASE}/kishor test 1/kishor test 1.lrcat", f"{BASE}/kishor test 2/kishor test 2.lrcat"]
TEST = [f"{BASE}/kishor test 3/kishor test 3.lrcat"]

def git_sha():
    try:
        return subprocess.run(["git","rev-parse","HEAD"], capture_output=True, text=True,
                              cwd="/Volumes/Work/CULL&EDIT").stdout.strip() or "n/a (not a git repo)"
    except Exception:
        return "n/a (not a git repo)"

results = {}
for ts in ("kelvin_delta", "mired", "mired_residual"):
    cfg = X10Config(); cfg.target_space = ts
    out = Path(f"data/wb_x10/harness_{ts}")
    print(f"\n{'='*70}\nTARGET_SPACE = {ts}  (grouped split, seed={cfg.train.seed})\n{'='*70}")
    t0 = time.time()
    res = run_benchmark(TRAIN, TEST, cfg=cfg, sample_per_catalog=3000, out_dir=out)
    m = res.metrics
    results[ts] = {
        "temp_median": round(m["temp_median"],1),
        "shrinkage_temp": round(m.get("shrinkage",{}).get("shrinkage_temp",float("nan")),3),
        "stratified": m.get("stratified"),
        "elapsed_s": round(time.time()-t0,1),
    }
    print(f"[{ts}] temp_median={results[ts]['temp_median']}K  "
          f"shrinkage={results[ts]['shrinkage_temp']}  "
          f"V7 spread={m['stratified']['bucket_spread_K']}K  sign_flip={m['stratified']['sign_flip']}")

manifest = {"git_sha": git_sha(), "seed": X10Config().train.seed,
            "split": "shoot-level grouped on cluster_key", "sample_per_catalog": 3000,
            "train": TRAIN, "test": TEST, "results": results}
Path("data/wb_x10/harness_manifest.json").write_text(json.dumps(manifest, indent=2, default=float))

print("\n\n" + "#"*78 + "\nCONSOLIDATED — corrected shoot-level split, V7 gate\n" + "#"*78)
print(f"{'target_space':16s} {'median':>7s} {'shrink':>7s} {'spread':>7s} {'flip':>5s}   per-stratum signed(medABS)")
for ts, r in results.items():
    st = r["stratified"]["strata"]
    cells = "  ".join(f"{s[:3]}:{st[s]['signed_mean_K']:+.0f}({st[s]['median_abs_K']:.0f})" for s in ("indoor","mixed","outdoor") if s in st)
    print(f"{ts:16s} {r['temp_median']:7.0f} {r['shrinkage_temp']:7.3f} "
          f"{r['stratified']['bucket_spread_K']:7.0f} {str(r['stratified']['sign_flip']):>5s}   {cells}")
print("\nBaselines per stratum (median abs K) — from the mired_residual run:")
st = results["mired_residual"]["stratified"]["strata"]
for s in ("indoor","mixed","outdoor"):
    if s in st:
        print(f"  {s:8s} n={st[s]['n']:5d}  model={st[s]['median_abs_K']:.0f}  "
              f"as-shot={st[s]['baseline_asshot_median_abs_K']:.0f}  mean={st[s]['baseline_mean_median_abs_K']:.0f}  "
              f"beats(as-shot/mean)={st[s]['beats_asshot']}/{st[s]['beats_mean']}")
print("\nmanifest -> data/wb_x10/harness_manifest.json")
