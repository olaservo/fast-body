#!/usr/bin/env bash
# Publish a tested candidate: push its fast-agent commit to the fork and open a
# fast-body pull request that pins it. Merging the pull request deploys, and
# merge-fast-agent-update.yml merges it after a day.
# Runs in a fast-body checkout of the commit the candidate was tested on.
set -euo pipefail

review=${REVIEW_DIR:?}
tag=${REVIEW_TAG:?}
[[ "$tag" =~ ^v[0-9][0-9.]*$ ]]
branch="update/fast-agent-$tag"
fork_url=${FORK_URL:-https://x-access-token:${GH_TOKEN}@github.com/olaservo/fast-agent.git}
body_url=${BODY_URL:-https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git}

# The upstream release notes, with mentions and pull request links in code
# spans so the pull request notifies no one and adds no backlinks upstream.
release_notes() {
  gh release view "$1" --repo evalstate/fast-agent --json body --jq .body |
    sed -E -e 's/(^|[^`[:alnum:]])@([[:alnum:]][[:alnum:]-]*)/\1`@\2`/g' \
      -e 's#https://github\.com/evalstate/fast-agent/(pull|issues)/([0-9]+)#`fast-agent\#\2`#g'
}
field() { sed -n "s/^$1: //p" "$review/revisions.txt"; }
candidate=$(field "Hub compatibility commit")
base=$(field "Fast-body base")
upstream=$(field "Upstream base" | cut -d' ' -f2)

if [ -z "${DRY_RUN:-}" ]; then
  existing=$(gh pr list --repo "$GITHUB_REPOSITORY" --head "$branch" --state all --json url --jq '.[0].url // empty')
  if [ -n "$existing" ]; then
    echo "A pull request for $tag already exists: $existing"
    echo "pr_url=$existing" >> "$GITHUB_OUTPUT"
    exit 0
  fi
fi

agent=$(mktemp -d)
git -C "$agent" init -q
git -C "$agent" fetch -q --depth=1 https://github.com/evalstate/fast-agent "$upstream"
git -C "$agent" fetch -q "$review/fast-agent.bundle" refs/heads/fast-body-candidate:refs/heads/candidate
[ "$(git -C "$agent" rev-parse candidate)" = "$candidate" ]
git -C "$agent" push -q "$fork_url" "candidate:refs/heads/compat/fast-body-hub1-$tag"

git checkout -q -b "$branch" "$base"
git apply --index "$review/fast-body.patch"
git -c user.name="fast-body update check" -c user.email=fast-body-update@users.noreply.github.com \
  commit -q -m "Update fast-agent to $tag" \
  -m "Pins olaservo/fast-agent ${candidate:0:7}, which is upstream release $tag plus a Hugging Face Hub 1.x range that Reachy Mini needs."
git push -q "$body_url" "$branch"
if [ -n "${DRY_RUN:-}" ]; then
  release_notes "$tag"
  exit 0
fi

run="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
body=$(mktemp)
{
  echo "fast-agent [$tag](https://github.com/evalstate/fast-agent/releases/tag/$tag) passed the fast-body checks in [this run]($run). This pins [olaservo/fast-agent@${candidate:0:7}](https://github.com/olaservo/fast-agent/commit/$candidate): the release plus a Hugging Face Hub 1.x range that Reachy Mini needs. Merging deploys the Space. This merges itself once it has been open for a day with ci passing. Close it to stop that. Updating a robot stays manual."
  echo
  echo "## Release notes"
  echo
  release_notes "$tag"
} > "$body"
url=$(gh pr create --repo "$GITHUB_REPOSITORY" --base main --head "$branch" \
  --title "Update fast-agent to $tag" --body-file "$body")
echo "pr_url=$url" >> "$GITHUB_OUTPUT"
