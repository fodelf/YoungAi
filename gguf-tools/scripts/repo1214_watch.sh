#!/usr/bin/env bash
# repo1214_watch.sh — daily probe of the two project repos for a new 1214 artifact.
# Why: the 1214 release landed 12-14; the YoungAi HF repo (-1017) and GitHub repo
# have no 1214 model yet.  Watch file list, model metadata, repo sha/updated_at,
# and recent commits; record one JSON-ish line per run in the night trace dir.
set -uo pipefail
ROOT=/home/david/Develop/YoungAi
LOG="$ROOT/gguf/v41/night/trace/repo1214_watch.txt"
HF1017="wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017"
HF1214="deepseek-ai/DeepSeek-V4.1-Flash-1214"
GH="fodelf/YoungAi"
now() { date '+%Y-%m-%dT%H:%M:%S%z'; }
json() {
  curl -m 25 -sS --noproxy '*' "$1" -o /tmp/repo1214_watch_$2.json
  [ -s /tmp/repo1214_watch_$2.json ] || { echo "★curl empty for $1★" | tee -a "$LOG"; return; }
  python3 - /tmp/repo1214_watch_$2.json "$2" <<'PY'
import sys,json
d=json.load(open(sys.argv[1])); kind=sys.argv[2]
if kind=='hf':
  print('sha',d.get('sha'),'lastModified',d.get('lastModified'),'siblings',len(d.get('siblings') or []))
  print('base',[t for t in (d.get('tags') or []) if '1214' in t.lower()])
  print('1214_files',[s.get('rfilename') for s in (d.get('siblings') or []) if '1214' in s.get('rfilename','').lower()])
elif kind=='hf1214':
  print('sha',d.get('sha'),'lastModified',d.get('lastModified'),'files',len(d.get('siblings') or []))
elif kind=='gh':
  print('pushed_at',d.get('pushed_at'),'updated_at',d.get('updated_at'))
PY
}
run_once() {
  echo "[watch $(now)] ---" | tee -a "$LOG"
  json "https://huggingface.co/api/models/$HF1017?full=true" hf | tee -a "$LOG"
  json "https://huggingface.co/api/models/$HF1214?full=true" hf1214 | tee -a "$LOG"
  json "https://api.github.com/repos/$GH" gh | tee -a "$LOG"
  curl -m 25 -sS --noproxy '*' "https://api.github.com/repos/$GH/commits?per_page=15" -o /tmp/repo1214_watch_ghcommits.json
  [ -s /tmp/repo1214_watch_ghcommits.json ] && python3 - /tmp/repo1214_watch_ghcommits.json <<'PY' | tee -a "$LOG"
import sys,json
for c in json.load(open(sys.argv[1])):
    m=c['commit']['message'].split('\n')[0]
    if '1214' in m.lower() or 'V4.1-Flash-1214' in m:
        print('commit_hit', c['sha'][:10], c['commit']['author']['date'], m)
PY
}
run_once
