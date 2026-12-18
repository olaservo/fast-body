#!/usr/bin/env bash
# Name the fast-agent update pull request that is due to merge: opened by the
# repository owner from an update/fast-agent-<tag> branch here, open for
# WAIT_HOURS, mergeable, with every check passing. Closing the pull request
# before then stops the merge. Only the newest open update is considered.
# Older open updates are named as superseded, to be closed once it merges.
set -euo pipefail

repo=${GITHUB_REPOSITORY:?}
out=${GITHUB_OUTPUT:-/dev/stdout}
cutoff=$(date -u -d "${WAIT_HOURS:-24} hours ago" +%Y-%m-%dT%H:%M:%SZ)

newest=$(gh pr list --repo "$repo" --state open --base main --author "${repo%%/*}" --limit 100 \
  --json number,headRefName,headRefOid,createdAt,isDraft,isCrossRepository,mergeable,statusCheckRollup \
  --jq '[.[]
      | select(.isCrossRepository | not)
      | select(.headRefName | test("^update/fast-agent-v[0-9]+(\\.[0-9]+)*$"))]
    | sort_by(.headRefName | ltrimstr("update/fast-agent-v") | split(".") | map(tonumber))
    | select(length > 0)
    | (.[:-1] | map(.number | tostring) | join(" ")) as $older
    | last
    | [.number, .headRefOid, .createdAt, .isDraft, .mergeable,
       (.statusCheckRollup | length > 0 and all(.[]; (.conclusion // .state) == "SUCCESS")), $older]
    | @tsv')

if [ -z "$newest" ]; then
  echo "No update pull request is open."
  exit 0
fi
IFS=$'\t' read -r number sha created draft mergeable passing older <<< "$newest"

if [[ "$created" > "$cutoff" ]]; then
  echo "#$number was opened $created. It is due once it is older than $cutoff."
elif [ "$draft" = true ]; then
  echo "#$number is a draft."
elif [ "$mergeable" != MERGEABLE ]; then
  echo "#$number is $mergeable."
elif [ "$passing" != true ]; then
  echo "#$number does not have every check passing."
else
  echo "#$number is due at $sha.${older:+ Superseded: $older.}"
  echo "number=$number" >> "$out"
  echo "sha=$sha" >> "$out"
  echo "superseded=$older" >> "$out"
fi
