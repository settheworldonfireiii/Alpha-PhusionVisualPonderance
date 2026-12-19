# copied from /scratch.global/radke149/seg_viz/stubs/mpi4py/__init__.py on 2026-12-18
# Single-process stand-in for mpi4py (BiomedParse imports it at module level; inference is 1 process).
class _Comm:
    def Get_rank(self): return 0
    def Get_size(self): return 1
    def bcast(self, obj, root=0): return obj
    def Barrier(self): pass
    def Abort(self, code=1): raise SystemExit(code)
class MPI:
    COMM_WORLD = _Comm()
