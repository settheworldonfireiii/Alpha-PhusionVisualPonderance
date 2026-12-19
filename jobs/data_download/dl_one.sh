# copied from /scratch.global/radke149/data/vindr_cxr/dl_one.sh on 2026-12-18
#!/bin/bash
# download one train DICOM of the VinBigData competition (token comes from the caller's environment, never written to disk)
id=$1; D=/scratch.global/radke149/data/vindr_cxr/train
[ -s "$D/$id.dicom" ] && exit 0
for t in 1 2 3; do
  /scratch.global/radke149/envs/kaggle_cli/bin/kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection -f "train/$id.dicom" -p /scratch.global/radke149/data/vindr_cxr -q >/dev/null 2>&1
  [ -f "$D/$id.dicom.zip" ] && { unzip -oq "$D/$id.dicom.zip" -d "$D" && rm -f "$D/$id.dicom.zip"; }
  [ -s "$D/$id.dicom" ] && exit 0; sleep 5
done; echo "FAIL $id" >&2
