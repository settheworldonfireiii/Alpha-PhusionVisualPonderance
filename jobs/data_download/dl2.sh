# copied from /scratch.global/radke149/data/region_ds/dl2.sh on 2026-12-18
#!/bin/bash
# usage: dl.sh <name>   — downloads one dataset into /scratch.global/radke149/data/region_ds/<name>
set -uo pipefail
D=/scratch.global/radke149/data/region_ds; E=/scratch.global/radke149/envs/slake-clinfusion/bin
HF=/scratch.global/radke149/envs/slake-vllm/bin/hf; unset HF_HUB_ENABLE_HF_TRANSFER; export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1; PYV="/scratch.global/radke149/envs/slake-vllm/bin/python -W ignore"
n=$1; mkdir -p $D/$n; cd $D/$n
hfd(){ # repo [extra args]  — retry up to 20 times (resumable)
  r=$1; shift; REV=""; [ "${1:-}" = --revision ] && REV=$2; for i in $(seq 1 200); do $HF download "$r" --repo-type dataset --local-dir "$D/$n/$(basename $r)" --max-workers 4 "$@"; $PYV $D/hf_verify.py "$r" "$D/$n/$(basename $r)" $REV && return 0; echo "retry $i $r"; sleep 120; done; echo "FAILED $r"; return 1; }
cur(){ for i in $(seq 1 20); do curl -fL -C - -o "$2" "$1" && return 0; sleep 60; done; echo "FAILED $1"; return 1; }
ok=0
case $n in
 mecovqa)    [ -s MeCoVQA_gdrive.zip ] || { $E/gdown 1zIZJ5OBmV3OPc41H_Iaz9mdEh7wHmHqv -O MeCoVQA_gdrive.zip || { echo "FAILED gdrive MeCoVQA"; ok=1; }; }
             hfd jdh-algo/MeCoVQA-G-Plus || ok=1 ;;
 samed2d)    hfd OpenGVLab/SA-Med2D-20M || ok=1 ;;
 gemex)      hfd BoKelvin/GEMeX-VQA || ok=1; hfd BoKelvin/GEMeX-ThinkVG || ok=1 ;;
 medtrinity) hfd UCSC-VLAA/MedTrinity-25M || ok=1 ;;
 medreginstruct) hfd Luxuriant16/MedRegInstruct || ok=1 ;;
 radgenome)  hfd RadGenome/RadGenome-ChestCT || ok=1 ;;
 kvasir)     hfd SimulaMet-HOST/Kvasir-VQA || ok=1; hfd SimulaMet/Kvasir-VQA-x1 || ok=1
             cur https://datasets.simula.no/downloads/kvasir-seg.zip kvasir-seg.zip || ok=1 ;;
 m3d)        hfd GoodBaiBai88/M3D-RefSeg || ok=1; hfd GoodBaiBai88/M3D-Seg || ok=1 ;;
 chestxdet)  cur http://resource.deepwise.com/ChestX-Det/train_data.zip train_data.zip || ok=1
             cur http://resource.deepwise.com/ChestX-Det/test_data.zip test_data.zip || ok=1
             for f in ChestX_Det_train.json ChestX_Det_test.json; do cur https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/main/$f $f || ok=1; done
             hfd Lin-Mars/ChestX_Det || ok=1 ;;
 nih14)      hfd alkzar90/NIH-Chest-X-ray-dataset || ok=1 ;;
 rsna)       hfd Baldezo313/rsna-pneumonia-dataset || ok=1 ;;
 siim)       hfd Tekrondo/SIIMACR || ok=1 ;;
 cbis)       hfd FLARE25-Agent-Xray/CBIS-DDSM-SEG || ok=1; hfd MinhHuy1304/CBIS-DDSM || ok=1 ;;
 deeplesion) hfd farrell236/DeepLesion || ok=1; hfd farrell236/DeepLesion --revision Images_zip || ok=1; hfd farrell236/DeepLesion --revision Images_mask || ok=1 ;;
 *) echo "unknown $n"; exit 2 ;;
esac
du -sh $D/$n; [ $ok = 0 ] && echo "DL_DONE $n" || { echo "DL_FAILED $n"; exit 1; }
