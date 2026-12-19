#!/bin/bash
#SBATCH -J samed2d-extract
#SBATCH -p agsmall,msismall,preempt
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o /scratch.global/radke149/mask_protocol/logs/region_extract_%j.out
# User 09/12: extract only the SA-Med2D images/masks needed by the test-6 runs on MeCoVQA-Region and MedRegInstruct.
# 1) 7-Zip reading the spanned archive directly; 2) fallback: merge the split archive (zip -s 0, ~353 GB) then extract by name.
set -u
RAW=/scratch.global/radke149/data/region_ds/samed2d/SA-Med2D-20M/raw
EXT=/scratch.global/radke149/data/region_ds/samed2d/extracted
L=/scratch.global/radke149/mask_protocol/data/maskq/region_extract_list.txt
mkdir -p $EXT; cd $RAW
echo "=== $(date '+%F %T') 7za, $(wc -l < $L) patterns"
7za x SA-Med2D-16M.zip -o$EXT -i@$L -r -y -bd > /scratch.global/radke149/mask_protocol/logs/region_extract_7za.log 2>&1
rc=$?; echo "7za rc=$rc; extracted files: $(find $EXT -type f | wc -l)"
if [ $(find $EXT -type f | wc -l) -lt 10000 ]; then
  echo "=== $(date '+%F %T') fallback: zip -s 0 merge"
  M=$RAW/../merged_SA-Med2D-16M.zip
  [ -s $M ] || zip -s 0 SA-Med2D-16M.zip --out $M || { echo "MERGE FAILED"; exit 1; }
  /scratch.global/radke149/envs/slake-vllm/bin/python - "$M" "$L" "$EXT" <<'PY'
import sys, zipfile, fnmatch, os
m, l, ext = sys.argv[1:]
want = {p.strip().split("/")[-1] for p in open(l) if p.strip()}
z = zipfile.ZipFile(m); n = 0
for info in z.infolist():
    if info.filename.split("/")[-1] in want:
        z.extract(info, ext); n += 1
print("extracted", n)
PY
fi
echo "=== $(date '+%F %T') done: $(find $EXT -type f | wc -l) files"
echo EXTRACT_DONE
