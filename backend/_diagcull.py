import warnings, time, logging, traceback; warnings.simplefilter("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
from pathlib import Path
from app.ingest.service import discover_raws, _process_chunk
from app.ingest.job_model import Job
from app.culling.service import cull_job
folder = Path("/Volumes/Work/eternal/Thuva & Aneitha_s Pre-Shoot")
raws = discover_raws(folder)[:8]
import tempfile; cache=Path(tempfile.mkdtemp())
print("EXTRACTING previews...", flush=True)
frames=_process_chunk(raws, cache, extract_previews=True)
job = Job(id="diag-cull2", name="diag", source_folder=str(folder), kind="cull")
job.frames = frames
print(f"PREPARED {len(frames)} frames; starting cull_job at {time.strftime('%H:%M:%S')}", flush=True)
def prog(stage, done, total, msg=""):
    print(f"  PROG [{stage}] {done}/{total} {msg}", flush=True)
try:
    t=time.time(); cull_job(job, delivery_cap=0, progress_cb=prog)
    print(f"CULL OK in {time.time()-t:.1f}s state={job.state}", flush=True)
    from collections import Counter; print("buckets:", Counter(getattr(f,'bucket',None) for f in job.frames), flush=True)
except Exception as e:
    print("CULL FAILED:", repr(e), flush=True); traceback.print_exc()
