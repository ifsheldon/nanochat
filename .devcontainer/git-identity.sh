#!/bin/sh
set -eu

# The checkout is shared. Keep the handoff outside the worktree and build context.
identity=$(git rev-parse --git-path nanochat-dev-identity)

case "$1" in
    export)
        temp=$(mktemp "$identity.XXXXXX")
        trap 'rm -f "$temp"' EXIT
        for key in user.name user.email; do
            value=$(git config --default '' --get "$key")
            if [ -n "$value" ]; then
                git config --file "$temp" "$key" "$value"
            fi
        done
        mv -fT "$temp" "$identity"
        ;;
    import)
        [ -f "$identity" ] && [ ! -L "$identity" ] || exit 0
        trap 'rm -f "$identity"' EXIT
        for key in user.name user.email; do
            if git config --global --get "$key" >/dev/null; then
                continue
            fi
            value=$(git config --file "$identity" --default '' --get "$key")
            if [ -n "$value" ]; then
                git config --global "$key" "$value"
            fi
        done
        ;;
esac
