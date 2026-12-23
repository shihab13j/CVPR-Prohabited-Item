#!/bin/bash
# Chain one line of sessions. Usage: chain2.sh "slug1 slug2 ..." "dir-for-slug2 dir-for-slug3 ..."
# Waits for slug i, fetches its small outputs, and pushes the folder for slug i+1 if its runs remain.
cd ~/dev/CVPR-Prohabited-Item
slugs=($1); dirs=($2)
for i in "${!slugs[@]}"; do
  slug=kishormorol/${slugs[$i]}
  while true; do
    s=$(kaggle kernels status $slug 2>&1 | tail -1)
    case "$s" in
      *RUNNING*|*QUEUED*) sleep 120;;
      *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date) $slug: $s"; break;;
      *) echo "$(date) status check problem (login?): $s"; sleep 300;;
    esac
  done
  out=results/kaggle/${slugs[$i]#xguard-}; mkdir -p $out
  until kaggle kernels output $slug -p $out --file-pattern '.*(log_g.\.txt|\.json|\.csv|DONE|\.log)$' >/dev/null 2>&1; do echo "$(date) fetch failed (login?)"; sleep 300; done
  left=$(grep -h "selected runs still to do" $out/log_g*.txt 2>/dev/null | tail -2 | sed -E 's/.*to do: ([0-9]+).*/\1/' | paste -sd+ - | bc)
  echo "$(date) $slug done; runs left in this line: ${left:-unknown}"
  case "$s" in *COMPLETE*) ;; *) echo "$slug did not COMPLETE -> stopping this line for a look"; exit 2;; esac
  [ "${left:-1}" = "0" ] && { echo "LINE DONE"; exit 0; }
  next=${dirs[$i]}; [ -z "$next" ] && { echo "no more sessions in this line, stopping"; exit 3; }
  until kaggle kernels push -p kaggle/$next --accelerator NvidiaTeslaT4 2>&1 | tee /dev/stderr | grep -qi "pushed\|successfully"; do echo "$(date) push failed, retry"; sleep 300; done
  echo "$(date) pushed $next"
done
