#!/bin/bash
# Supervised 24h p25_live run: starts the capture process and the processing pool, restarts either
# if it crashes, logs to ~/p25_24h/, and stops after DURATION. Launch detached:
#   setsid nohup ~/flexdec/p25_run24.sh > ~/p25_24h/supervisor.log 2>&1 < /dev/null &
DUR=${1:-86400}
cd ~/flexdec || exit 1
export UHD_IMAGES_DIR=$(ls -d /usr/share/uhd/*/images 2>/dev/null | head -1)
LOG=~/p25_24h; mkdir -p $LOG
END=$(( $(date +%s) + DUR ))
# fresh outputs for this run (archive any prior)
ts=$(date +%Y%m%d_%H%M%S)
for f in ~/p25_live_results.jsonl ~/p25_live_events.jsonl ~/p25_discovered_tgs.json; do
  [ -f "$f" ] && mv "$f" "$LOG/$(basename $f).$ts.bak"
done
rm -f ~/p25spool/*.npz
echo "$(date) SUPERVISOR start, run until $(date -d @$END 2>/dev/null || echo +${DUR}s)" | tee -a $LOG/supervisor.log

# processing pool (restart loop), in background
( while [ $(date +%s) -lt $END ]; do
    ~/wh-venv/bin/python -u p25_live_proc.py --workers 4 >> $LOG/proc.log 2>&1
    echo "$(date) proc exited rc=$? -- restart" >> $LOG/proc.log; sleep 3
  done ) &
POOL=$!

# disk guard (background): if home free < 5G, log loud (we have 57G, calls are MBs, unlikely)
( while [ $(date +%s) -lt $END ]; do
    free=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
    [ "${free:-99}" -lt 5 ] && echo "$(date) WARN low disk: ${free}G free" >> $LOG/supervisor.log
    sleep 300
  done ) &
GUARD=$!

# capture (restart loop, foreground)
while [ $(date +%s) -lt $END ]; do
    left=$(( END - $(date +%s) )); [ $left -le 0 ] && break
    timeout $left python3 -u p25_live.py --minutes $(( left/60 + 1 )) >> $LOG/capture.log 2>&1
    echo "$(date) capture exited rc=$? -- restart" >> $LOG/capture.log; sleep 3
done
kill $POOL $GUARD 2>/dev/null
echo "$(date) SUPERVISOR done" | tee -a $LOG/supervisor.log
