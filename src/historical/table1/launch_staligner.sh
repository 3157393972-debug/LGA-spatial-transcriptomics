#!/bin/bash
kill $(pgrep -f run_staligner) 2>/dev/null
nohup python3 -u /root/autodl-tmp/run_staligner.py > /root/autodl-tmp/staligner_stdout.log 2>&1 &
echo launched
