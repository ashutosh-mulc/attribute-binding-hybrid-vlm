#!/bin/sh
# sequential job queue: each line of ../queue.txt is a command; done lines recorded in ../queue.done
cd /home/claude/bind/code
touch ../queue.txt ../queue.done
while true; do
  next=$(grep -v -x -F -f ../queue.done ../queue.txt | head -1)
  if [ -z "$next" ]; then sleep 20; continue; fi
  echo "$(date +%H:%M) START $next" >> ../queue.log
  sh -c "$next" >> ../queue_out.log 2>&1
  echo "$next" >> ../queue.done
  echo "$(date +%H:%M) END $next" >> ../queue.log
done
