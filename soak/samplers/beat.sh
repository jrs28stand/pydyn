#!/bin/bash
# keeps two workers on jobs.txt, prints one line, sleeps (argument: seconds, default 200)
cd /home/claude/obc/pydyn; . ../env.sh; export PYDYN_CKERNEL=1 PYTHONPATH=$PWD:$PWD/soak/recovery2:$PWD/soak/joint
D=soak/samplers/data; mkdir -p $D/lock
if [ "$1" = worker ]; then
  for pass in 1 2; do while read -r l; do t=$(echo $l | tr ' ' '_'); [ -e $D/lock/$t.done ] && continue
    ( flock -n 9 || exit 0; [ -e $D/lock/$t.done ] && exit 0
      timeout 14400 python -W ignore soak/samplers/$l > $D/log2_$t.txt 2>&1; r=$?
      if [ $r = 0 ]; then touch $D/lock/$t.done; else echo "$(date +%T) exit $r $l" >> $D/crash2.txt; [ $pass = 2 ] && [ $r != 143 ] && touch $D/lock/$t.done; fi ) 9> $D/lock/$t
  done < soak/samplers/jobs.txt; done; exit; fi
for i in 1 2; do setsid nohup flock -n /tmp/sampler_slot$i bash soak/samplers/beat.sh worker > /dev/null 2>&1 & done; sleep 2
echo "$(date +%T) $(uptime -p); workers $(pgrep -fc 'flock -n /tmp/sampler_slot'); done $(ls $D/lock/*.done 2>/dev/null | wc -l) of $(wc -l < soak/samplers/jobs.txt); crashes $(cat $D/crash2.txt 2>/dev/null | wc -l); now: $(pgrep -af 'samplers/(run2|online).py' | grep -v timeout | sed 's/.*samplers.//' | tr '\n' ';')"
sleep ${1:-200}
