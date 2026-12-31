#!/usr/bin/env bash
# Full 4,096-token matrices for Tables 2 and 4. One evaluation at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/matrix
for training in base dense static random rotate; do
  checkpoint="runs/$training/final"
  if [[ "$training" = base ]]; then checkpoint=local/base; fi
  test -f "$checkpoint/model.safetensors" || { echo "Missing $checkpoint" >&2; exit 1; }
done

for training in base dense static random rotate; do
  checkpoint="runs/$training/final"
  if [[ "$training" = base ]]; then checkpoint=local/base; fi
  for task in a1 retrieval; do
    for cell in dense:0 recent:0 static:32 random:32 rotate:32 random:128 rotate:128; do
      policy=$(echo "$cell" | cut -d: -f1)
      size=$(echo "$cell" | cut -d: -f2)
      out="runs/matrix/$training-$task-$policy-$size.json"
      if [[ -e "$out" ]]; then
        python - "$out" "$checkpoint" "$task" "$policy" "$size" <<'PY'
from pathlib import Path
import json,sys
from grace_lm.data import digest
out,path,task,policy,n=sys.argv[1:]
r=json.loads(Path(out).read_text())
if (r["weights_sha256"]!=digest(Path(path)/"model.safetensors") or
    r["policy"]!={"policy":policy,"prefix":512,"window":64,"budget":int(n)} or
    r["task"]!=task or r["limit"] is not None or
    len(r["records"])!=(128 if task=="a1" else 200) or
    r["seeds"]!=([0] if int(n)==0 else [101,102,103])):
    raise SystemExit(f"Existing result does not match this cell: {out}")
print("Verified",out)
PY
        continue
      fi
      if [[ "$size" = 0 ]]; then size=32; fi
      python -m grace_lm.evaluate "$checkpoint" --policy "$policy" --task "$task" \
        --budget "$size" --out "$out"
    done
  done
done
