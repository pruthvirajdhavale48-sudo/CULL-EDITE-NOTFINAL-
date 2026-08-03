"""wb_x10 evaluation (spec §10, §12). The benchmark is the source of truth: wb_x10 graduates to
production ONLY if it beats the shipping WB V4 held-out median (the measured ~325 K temp error).
Nothing here modifies WB V4."""
from .benchmark import compare_to_v4, run_benchmark

__all__ = ["run_benchmark", "compare_to_v4"]
