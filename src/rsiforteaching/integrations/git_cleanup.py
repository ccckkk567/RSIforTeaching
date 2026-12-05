"""Trial-local cleanup adapted from NVIDIA NeMo Gym anti_cheat_setup.sh (Apache-2.0).

Copyright NVIDIA Corporation & Affiliates. Preserve the index and current worktree.
"""
from shlex import quote


def cleanup_script():
    return r"""set -euo pipefail
cd -P -- /testbed
[[ $PWD == /testbed && -d .git && ! -L .git ]]
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
export GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=/testbed
[[ $(cd -P -- "$(git rev-parse --show-toplevel)" && pwd -P) == "$PWD" ]]
[[ $(cd -P -- "$(git rev-parse --absolute-git-dir)" && pwd -P) == "$PWD/.git" ]]
[[ ! -e .git/commondir && ! -e .git/worktrees && ! -e .git/objects/info/alternates && ! -e .git/objects/info/http-alternates ]]
[[ -z $(find .git -type l -print -quit) ]] || { echo 'Unsupported shared Git layout' >&2; exit 1; }
base=$(git rev-parse --verify HEAD^{commit})
git update-ref --no-deref refs/heads/_rsi_base "$base"
git symbolic-ref HEAD refs/heads/_rsi_base
remotes=$(git remote)
while IFS= read -r remote; do
    if [[ -n $remote ]]; then git remote remove "$remote"; fi
done <<< "$remotes"
refs=$(git for-each-ref --format='%(refname)')
while IFS= read -r ref; do
    if [[ -n $ref && $ref != refs/heads/_rsi_base ]]; then git update-ref --no-deref -d "$ref"; fi
done <<< "$refs"
rm -f -- .git/{ORIG_HEAD,FETCH_HEAD,MERGE_HEAD,CHERRY_PICK_HEAD,REVERT_HEAD,AUTO_MERGE}
git reflog expire --expire=now --expire-unreachable=now --all
git -c gc.autoDetach=false gc --prune=now --quiet
[[ $(git rev-parse HEAD) == "$base" ]]
printf 'Git cleanup complete base=%s\n' "$base"
"""


async def clean_trial(environment):
    result = await environment.exec(command="bash -c " + quote(cleanup_script()))
    if result.return_code:
        raise RuntimeError(f"Trial Git setup failed in /testbed (rc={result.return_code}): {result.stderr}")
    return (result.stdout or "").strip()
