# copied from /scratch.global/radke149/seg_viz/gt_dl.sbatch on 2026-12-18
#!/bin/bash
#SBATCH -J segviz-gt
#SBATCH -p msismall
#SBATCH -A boleydl
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 8:00:00
#SBATCH -o /scratch.global/radke149/seg_viz/logs/gt_dl_%j.out
# GT datasets (not SLAKE) for the box/mask models, user order 04/12. Public, no credentials.
set -x
G=/scratch.global/radke149/seg_viz/gt; cd $G
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
# Chest X-ray lungs (NLM Montgomery, masks included)
wget -q -nc https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet.zip || echo FAIL montgomery
# CT liver + liver tumour, CT lung tumour, MRI brain tumour (Medical Segmentation Decathlon, public S3)
for t in Task03_Liver Task06_Lung Task01_BrainTumour; do wget -q -nc https://msd-for-monai.s3-us-west-2.amazonaws.com/$t.tar || echo FAIL $t; done
# Pathology: PanNuke (nuclei), GlaS (glands), MoNuSeg (nuclei) from HF mirrors if present
python3 - <<'PY'
import json,urllib.request
for q in ["pannuke","glas","monuseg"]:
    try:
        d=json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets?search={q}&limit=10"))
        print("HF", q, [x["id"] for x in d])
    except Exception as e: print("HF search fail", q, e)
PY
ls -la $G; echo GT DL DONE
