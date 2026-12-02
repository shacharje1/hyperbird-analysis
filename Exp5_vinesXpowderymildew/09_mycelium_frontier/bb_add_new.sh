#!/bin/zsh
# Exp5: add HyperBird cubes that arrived after the first alignment run (1 dpi 238-291, 2 dpi 045, disks 285-303 on 0-3 dpi)
cd /path/to/analysis/Exp5_analysis
ROOT=/path/to/raw_data/Exp5_11102026; PY=~/.venvs/hb/bin/python
export HB_NAME_RE='^(?P<id>\d+)_(?P<group>[^_]+)_(?P<rep>\d+)_(?P<cond>[^_]+)$'
$PY inventory.py $ROOT inventory_bb.csv >/dev/null 2>&1
$PY - <<'EOF'
import pandas as pd, os
i = pd.read_csv('inventory_bb.csv'); i = i[i.folder.str.endswith('raw') & i.id.notna() & (i.raw_bytes == 9029560000) & ~i.folder.str.contains('10dpi')]
key = i.folder.str.replace('/', '__') + '__' + i.name
masks = {f[:-4] for f in os.listdir('batch_v1/masks')}; px = {f[:-4] for f in os.listdir('bb_align/pixels')}
open('bb_align/todo_batch.txt', 'w').write(';'.join((i.folder + '/' + i.name)[~key.isin(masks)]))
t = (i.folder + '/' + i.name)[~key.isin(px)].tolist()
for k in range(3): open(f'bb_align/todo_px{k}.txt', 'w').write(';'.join(t[k::3]))
print('batch', (~key.isin(masks)).sum(), 'export', len(t))
EOF
if [ -s bb_align/todo_batch.txt ]; then $PY batch_spectra.py $ROOT inventory_bb.csv batch_v1 --only "$(cat bb_align/todo_batch.txt)"; fi
for k in 0 1 2; do $PY pixel_export.py $ROOT inventory_bb.csv batch_v1 bb_align/pixels --only "$(cat bb_align/todo_px$k.txt)" & done; wait
$PY -W ignore bb_hb_register.py bb_align/pixels bb_align 6
echo ADD DONE
