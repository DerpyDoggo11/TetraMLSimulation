#!/usr/bin/env bash
# Commit runs/<TAG>-* and push to main:   TAG=crawl bash vast/save.sh
# truss.sh calls this when it ends, also after a crash. Needs a deploy key with write access, see TRUSS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_AUTHOR_NAME=vast-bot GIT_AUTHOR_EMAIL=bot@tetra.local GIT_COMMITTER_NAME=vast-bot GIT_COMMITTER_EMAIL=bot@tetra.local
git add -f runs/"${TAG:-truss}"-*                 # -f: runs/ is in .gitignore
git diff --cached --quiet || git commit -qm "Results: ${TAG:-truss}"
git pull -q --rebase --autostash
git push -q origin HEAD:main
echo "results pushed to GitHub"
