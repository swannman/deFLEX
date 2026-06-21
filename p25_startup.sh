#!/bin/bash
# P25 PSERN pipeline startup (idempotent): rebuild the ephemeral AMBE vocoder, then (re)launch the
# capture, processing pool, and Grafana metrics pusher if they aren't already running.
# Reboot-durable via:  (crontab -l; echo "@reboot $HOME/flexdec/p25_startup.sh") | crontab -
export UHD_IMAGES_DIR=$(ls -d /usr/share/uhd/*/images 2>/dev/null | head -1)
H=$HOME; cd "$H/flexdec" || exit 1; mkdir -p "$H/p25_24h"; LOG="$H/p25_24h/startup.log"

# 1) AMBE vocoder -> /tmp (ephemeral; rebuild if missing)
if [ ! -x /tmp/p25vocode ]; then
  LIB="$H/op25/op25/gr-op25_repeater/lib"
  OBJ=$(dirname "$(find "$H/op25/build" -name mbelib.c.o 2>/dev/null | head -1)")
  [ -n "$OBJ" ] && g++ -O2 -I"$LIB" -o /tmp/p25vocode "$H/flexdec/p25p2_vocode.cc" \
    "$OBJ/p25p2_vf.cc.o" "$OBJ/mbelib.c.o" "$OBJ/ambe.c.o" "$OBJ/golay2087.cc.o" "$OBJ/rs.cc.o" -lm 2>>"$LOG" \
    && echo "$(date) built vocoder" >>"$LOG"
fi

# 1b) genuine DVSI vocoder: native libunicorn host (the production vocoder, P25_VOCODER=md380).
# Self-contained native x86 binary -- no qemu/ARM toolchain at runtime, just libunicorn + the
# persistent D002.032 firmware + SRAM core in ~/md380tools. Ephemeral (/tmp); rebuild if missing.
if [ ! -x /tmp/p25_md380_native ]; then
  gcc -O2 -o /tmp/p25_md380_native "$H/flexdec/p25_md380_native.c" $(pkg-config --cflags --libs unicorn) 2>>"$LOG" \
    && echo "$(date) built md380 native vocoder" >>"$LOG"
fi

# 2) capture supervisor (1 SDR consumer)
if ! pgrep -f "[p]ython3 -u p25_live.py" >/dev/null; then
  setsid bash -c "while true; do python3 -u p25_live.py --minutes 9999 >> $H/p25_24h/capture.log 2>&1; sleep 3; done" </dev/null >/dev/null 2>&1 &
  echo "$(date) launched capture" >>"$LOG"
fi
# 3) processing pool supervisor
if ! pgrep -f "[p]25_live_proc" >/dev/null; then
  setsid bash -c "while true; do $H/wh-venv/bin/python -u p25_live_proc.py --workers 4 >> $H/p25_24h/proc.log 2>&1; sleep 3; done" </dev/null >/dev/null 2>&1 &
  echo "$(date) launched pool" >>"$LOG"
fi
# 4) Grafana metrics pusher
if ! pgrep -f "[p]25_grafana_push" >/dev/null; then
  setsid bash -c "set -a; . $H/.p25_grafana_env 2>/dev/null; set +a; while true; do python3 $H/flexdec/p25_grafana_push.py >> $H/p25_24h/metrics_push.log 2>&1; sleep 30; done" </dev/null >/dev/null 2>&1 &
  echo "$(date) launched metrics pusher" >>"$LOG"
fi
echo "$(date) p25_startup ran" >>"$LOG"
