# Inspect training data in Fedora

The Dev Container runs Fedora 45 on ARM64 or AMD64 and opens shells as `dev`.
The `dev` user can run any command as root inside the container with passwordless `sudo`.
It uses the host's checkout directly, so writes to `datasets/`, `training_run/`, and source files also change the host files.
Run Git and editors as `dev` to avoid creating root-owned files in the shared checkout.
It requests no GPU, installs no CUDA or PyTorch, and sets no CPU or memory limits.

## Start a shell

With Docker and the Dev Container CLI installed, run these commands from the repository root.

```sh
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . zsh
```

In VS Code, use **Dev Containers: Reopen in Container**.
The build context is limited to `.devcontainer/` so local datasets, checkpoints, and the host virtual environment stay out of the image.

To start a named Zellij session or reconnect to it, run `zellij attach --create inspect` inside the container.
Press `Ctrl+o` followed by `d` to detach and leave the session running while the container stays up.

## Commit changes

The host and container share the checkout, Git index, and current branch.
On `devcontainer up`, the host exports only the effective Git `user.name` and `user.email` through a temporary file in the Git directory.
On attachment, the container fills missing global identity settings in `/home/dev/.gitconfig` and removes the temporary file.
Existing container settings survive rebuilds, and repository-local Git settings still take precedence.
If either value is missing on the host, you can set it inside the container with `git config --global`.

The setup does not copy the host Git configuration, provide a credential helper, or forward an SSH agent.
For a session without credential forwarding, use the CLI commands above.
The [VS Code Dev Containers extension](https://code.visualstudio.com/remote/advancedcontainers/sharing-git-credentials) can share host credentials independently.

## Inspect a dataset

With the GSM8K training split present, run the following commands inside the container.
The first counts rows and distinct questions across all shards, and the second prints a small sample.

```sh
duckdb -c "SELECT count(*) AS rows_total, count(DISTINCT question) AS unique_questions
           FROM 'datasets/task_data/openai--gsm8k/main/train/*.parquet'"

uv run python - <<'PY'
import polars as pl

data = pl.scan_parquet("datasets/task_data/openai--gsm8k/main/train/*.parquet")
print(data.select("question", "answer").head(3).collect())
PY
```

Store inspection reports in a dedicated directory under `training_run/`.
See [project storage](../dev/PROJECT_STORAGE.md) for the shared dataset layout.

The image provides Python 3.10, Polars, PyArrow, DuckDB, IPython, Rich, tiktoken and rustbpe in `/opt/analysis`.
`python`, `ipython`, and `uv run python` use that environment.
`UV_PROJECT_ENVIRONMENT` points to it and `UV_NO_SYNC=1` keeps `uv run` from installing nanochat's training dependencies.
Leave the host's `.venv` inactive and skip the training setup commands in the repository README.

Zsh loads Oh My Zsh with Git, fzf, autosuggestions, and syntax highlighting.
Use `hx` to edit files with ty and Ruff for Python.
The image also includes tmux, Bun, Git LFS, jq, ripgrep, fd, bat, zstd, pv, and btop.

## Verify the first SmolTalk Python review

Run these checks in the original review workspace to reproduce the first 457 conversations and inspect the comparison page.
They depend on the scripts, source files and snapshot under `training_run/`, plus the local review notes listed in `dev/SMOLTALK_PYTHON_HANDOFF.md`.
Git does not include these local files.

```sh
cd training_run/smoltalk-python-revision-20261219
uv run --no-sync python verify.py
bun check_reader.mjs
```

The isolated Python worker uses libseccomp. The page check uses headless Chromium and Noto Sans SC.
Bun downloads `playwright-core@1.61.1` on first use and caches it in the home volume.
Snapshot generation uses rustbpe and tiktoken with the d24 tokenizer in `training_run/nanochat-rlm/tokenizer/`.
Running `snapshot.py` or `render.py` in the original directory overwrites the first batch's outputs.

## Sign in and rebuild

Sign in separately inside the container with `codex login --device-auth` and `claude auth login`.
The configuration does not import credentials from the host.
Docker creates the named volume `nanochat-dev-home` at `/home/dev` for CLI credentials, sessions, shell history, editor settings, and caches.
Treat the volume as private and keep it when rebuilding.
Removing it deletes the saved state, and expired or revoked credentials require a new login.

On container creation, `onCreateCommand` runs the [official Codex installer](https://chatgpt.com/codex/install.sh) as `dev` after the home volume is mounted.
It needs network access to resolve the latest stable release and installs the command at `~/.local/bin/codex`.
The installer skips prompts and the creation command suppresses normal output while preserving errors.
To update Codex in a running container, run the following in Zsh.

```sh
curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_NON_INTERACTIVE=1 sh
codex --version
```

To rebuild after changing the image, finish any running work and run the following on the host.

```sh
devcontainer up --workspace-folder . --remove-existing-container
```

Docker seeds `~/.zshrc` and `~/.config/helix/languages.toml` only when the volume is empty, so later rebuilds preserve personal edits.
