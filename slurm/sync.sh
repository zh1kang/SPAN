#!/bin/bash
# Copy the git-tracked files of the current commit to the Della repository $SPAN_REPO. Run it
# on the development machine, from anywhere in the repository:
#     bash slurm/sync.sh [HOST]      (HOST is an ssh host or alias; default della)
# A working tree with any change, staged, unstaged, or untracked, is refused, so the copy is the
# commit. The commit hash goes to $SPAN_REPO/.span_git_commit, which env.sh exports as
# SPAN_GIT_COMMIT for the run manifest (the copy has no .git). The old hash file is removed
# before the copy and written again only after it, so an interrupted sync leaves no hash and
# scripts/train.py stops before training. Nothing is deleted on Della except that file: a file
# removed from git stays in $SPAN_REPO until it is removed by hand.
set -euo pipefail

dest=/scratch/gpfs/JORDANAT/caleb/span/span
host=${1:-della}

top=$(git rev-parse --show-toplevel)
cd "$top"
if [ -n "$(git status --porcelain)" ]; then
    echo "sync.sh: the working tree has changes; commit them or remove them first:" >&2
    git status --short >&2
    exit 1
fi
commit=$(git rev-parse HEAD)

list=$(mktemp)
trap 'rm -f -- "$list"' EXIT
git ls-files -z >"$list"

ssh -n "$host" "mkdir -p -- $dest && rm -f -- $dest/.span_git_commit"
rsync -a --from0 --files-from="$list" ./ "$host:$dest/"
printf '%s\n' "$commit" |
    ssh "$host" "cat >$dest/.span_git_commit.tmp && mv -f -- $dest/.span_git_commit.tmp $dest/.span_git_commit"
echo "synced $commit to $host:$dest"
