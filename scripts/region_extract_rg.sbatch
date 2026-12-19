#!/bin/bash
#SBATCH -J rg-masks
#SBATCH -p msismall
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o /scratch.global/radke149/mask_protocol/logs/region_extract_rg_%j.out
# User 09/12: RadGenome region masks (only the volumes sampled by region_prep.py lists) for the test-6 run.
set -u
RG=/scratch.global/radke149/data/region_ds/radgenome/RadGenome-ChestCT/dataset
OUT=/scratch.global/radke149/data/region_ds/radgenome/region_masks
P=/scratch.global/radke149/mask_protocol/data/maskq/radgenome_mask_patterns.txt
mkdir -p $OUT
for t in valid train; do
  echo "=== $(date '+%F %T') $t"
  tar xzf $RG/${t}_region_mask.tar.gz -C $OUT --strip-components=1 --wildcards -T $P 2>&1 | grep -v "Not found in archive" | tail -3
done
echo "=== $(date '+%F %T') $(ls $OUT | wc -l) volume folders"
echo RG_EXTRACT_DONE
