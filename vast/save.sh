#!/usr/bin/env bash
# Commit runs/<TAG>-* and push them to branch results/<TAG>-<box>, never to main. Turn that into a pull request on GitHub.
#   TAG=crawl bash vast/save.sh          bash vast/save.sh --check   (can this box push? changes nothing)
# truss.sh calls this when it ends, also after a crash. No GitHub login: uses the repo's deploy key, see TRUSS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE="${REMOTE:-git@github.com:DerpyDoggo11/TetraMLSimulation.git}"
KEY="${KEY:-/root/.ssh/tetra_deploy}"
TAG="${TAG:-truss}"
BRANCH="results/$TAG-$(hostname)"
[ ! -f "$KEY" ] || chmod 600 "$KEY"
export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
if [ "${1:-}" = --check ]; then
  git push -q --dry-run "$REMOTE" "HEAD:refs/heads/$BRANCH" && echo "GitHub push OK, results will go to $BRANCH"
  exit
fi
export GIT_AUTHOR_NAME=vast-bot GIT_AUTHOR_EMAIL=bot@tetra.local GIT_COMMITTER_NAME=vast-bot GIT_COMMITTER_EMAIL=bot@tetra.local
git add -f runs/"$TAG"-*                          # -f: runs/ is in .gitignore
git diff --cached --quiet || git commit -qm "Results: $TAG"
git push -q "$REMOTE" "HEAD:refs/heads/$BRANCH"
echo "results pushed: https://github.com/DerpyDoggo11/TetraMLSimulation/compare/main...$BRANCH"
