# copied from /scratch.global/radke149/data/region_ds/hf_verify.py on 2026-12-18
# usage: hf_verify.py repo local_dir [revision] -> prints "OK" or "MISSING n bytes"; exit 0 only if complete
import sys, os
from huggingface_hub import HfApi
repo, loc = sys.argv[1], sys.argv[2]; rev = sys.argv[3] if len(sys.argv) > 3 else None
files = [f for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True, revision=rev) if hasattr(f, "size") and f.__class__.__name__ == "RepoFile"]
miss = [f for f in files if not (os.path.exists(os.path.join(loc, f.path)) and os.path.getsize(os.path.join(loc, f.path)) == f.size)]
tot = sum(f.size for f in files); mb = sum(f.size for f in miss)
print(f"{repo}: {len(files)-len(miss)}/{len(files)} files, missing {mb/1e9:.1f} of {tot/1e9:.1f} GB")
sys.exit(0 if not miss else 1)
