#!/bin/bash
# Waits for xguard-full-K, fetches its small outputs, and pushes session K+1 if runs remain (max session 4).
cd ~/dev/CVPR-Prohabited-Item
k=${1:-1}
while [ $k -le 4 ]; do
  slug=kishormorol/xguard-full-$k
  while true; do
    s=$(kaggle kernels status $slug 2>&1 | tail -1)
    case "$s" in
      *RUNNING*|*QUEUED*) sleep 120;;
      *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date) $slug: $s"; break;;
      *) echo "$(date) status check problem (login?): $s"; sleep 300;;
    esac
  done
  out=results/kaggle/full-$k; mkdir -p $out
  until kaggle kernels output $slug -p $out --file-pattern '.*(log_g.\.txt|\.json|\.csv|DONE|\.log)$' >/dev/null 2>&1; do echo "$(date) fetch failed (login?)"; sleep 300; done
  left=$(grep -h "selected runs still to do" $out/log_g*.txt 2>/dev/null | sed -E 's/.*to do: ([0-9]+).*/\1/' | paste -sd+ - | bc)
  echo "$(date) session $k done; runs left: ${left:-unknown}; DONE dirs: $(find $out -name DONE | wc -l)"
  case "$s" in *COMPLETE*) ;; *) echo "session $k did not COMPLETE -> stopping chain for a look"; exit 2;; esac
  [ "${left:-1}" = "0" ] && { echo "ALL RUNS DONE"; exit 0; }
  k=$((k+1)); [ $k -gt 4 ] && { echo "4 sessions used, stopping"; exit 3; }
  kaggle kernels push -p kaggle/full-s$k --accelerator NvidiaTeslaT4 2>&1 | tail -1
  echo "$(date) pushed session $k"
done
