#!/bin/sh
set -e
cd "$(dirname "$0")"
PY=~/miniconda3/envs/greenai/bin/python
C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
$PY src/build_report.py
for pair in "report.html:Green_AI_Final_Report_Dogan"; do
  "$C" --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files --print-to-pdf="$PWD/report/${pair#*:}.pdf" "file://$PWD/report/${pair%%:*}" >/dev/null 2>&1
done
