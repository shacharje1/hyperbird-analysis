#!/bin/zsh
# Exp5: look for raw cubes that were missing on 2026-11-26 and are now on the NAS (full size, not still copying).
# Prints: batch running?, list of usable cubes not yet in batch_v1/cubes, and cubes still growing.
cd /path/to/analysis/Exp5_analysis
ROOT=/path/to/raw_data/Exp5_11102026
export HB_NAME_RE='^(?P<id>\d+)_(?P<group>[^_]+)_(?P<rep>\d+)_(?P<cond>[^_]+)$'
if pgrep -f "batch_spectra.py" >/dev/null; then echo "BATCH_RUNNING=yes"; else echo "BATCH_RUNNING=no"; fi
# size snapshot to detect files still being copied
S1=$(ls -l $ROOT/*dpi/raw/*.raw | awk '{print $5, $NF}')
sleep 60
S2=$(ls -l $ROOT/*dpi/raw/*.raw | awk '{print $5, $NF}')
GROWING=$(diff <(echo "$S1") <(echo "$S2") | grep '^>' | awk '{print $3}')
echo "GROWING: ${GROWING:-none}"
~/.venvs/hb/bin/python inventory.py $ROOT inventory_latest.csv >/dev/null 2>&1
~/.venvs/hb/bin/python - "$GROWING" <<'EOF'
import sys, pandas as pd
from pathlib import Path
growing = set(sys.argv[1].split())
i = pd.read_csv('inventory_latest.csv')
i = i[i.folder.str.endswith('raw') & ~i.name.str.contains('white|black') & i.has_raw]
full = 9029560000
i = i[(i.raw_bytes == full)]
done = {p.stem for p in Path('batch_v1/cubes').glob('*.json')}
i['key'] = i.folder.str.replace('/', '__') + '__' + i.name
todo = i[~i.key.isin(done)]
todo = todo[~todo.apply(lambda r: any(g.endswith(f"{r.folder}/{r['name']}.raw") for g in growing), axis=1)]
b = pd.read_csv('inventory_2026-11-26.csv')
b = b[b.folder.str.endswith('raw') & (b.raw_bytes == full)]
new = i[~(i.folder + '/' + i.name).isin(b.folder + '/' + b.name)]
print('USABLE_TOTAL', len(i), 'PROCESSED', len(i) - len(todo), 'NOT_PROCESSED', len(todo))
print('NOT_PROCESSED by folder:', todo.groupby('folder').size().to_dict() if len(todo) else {})
print('NEW_SINCE_2026-11-26', len(new), ' '.join(new.folder.str.extract(r'_(\d+dpi)')[0] + ':' + new.name))
hdrless = i[~i.has_hdr.astype(bool)]
print('NO_HDR', ' '.join(hdrless.folder.str.extract(r'_(\d+dpi)')[0] + ':' + hdrless.name))
EOF
