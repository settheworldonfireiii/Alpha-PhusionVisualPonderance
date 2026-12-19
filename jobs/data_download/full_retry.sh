# copied from /scratch.global/radke149/data/vindr_cxr/full_retry.sh on 2026-12-18
#!/bin/bash
# retry the full competition archive until the Kaggle rate limit lifts (token from caller env, never on disk)
cd /scratch.global/radke149/data/vindr_cxr
for i in $(seq 1 48); do
  /scratch.global/radke149/envs/kaggle_cli/bin/kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection -p full > full_dl.log 2>&1
  grep -q "429" full_dl.log || { echo "$(date '+%F %T') try $i: ended"; tail -c 300 full_dl.log; ls -l full; exit 0; }
  echo "$(date '+%F %T') try $i: rate limited"; sleep 1800
done; exit 1
