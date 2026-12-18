# Inspect training data in Fedora

The Dev Container runs Fedora 45 on ARM64 or AMD64 as the unprivileged `dev` user.
It uses the host's checkout directly, so writes to `datasets/`, `training_run/`, and source files also change the host files.
It requests no GPU, installs no CUDA or PyTorch, and sets no CPU or memory limits.

## Start a shell

With Docker and the Dev Container CLI installed, run these commands from the repository root.

```sh
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . zsh
```

In VS Code, use **Dev Containers: Reopen in Container**.
The build context is limited to `.devcontainer/` so local datasets, checkpoints, and the host virtual environment stay out of the image.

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

The image provides Python 3.10, Polars, PyArrow, DuckDB, IPython, Rich, and tiktoken in `/opt/analysis`.
`python`, `ipython`, and `uv run python` use that environment.
`UV_PROJECT_ENVIRONMENT` points to it and `UV_NO_SYNC=1` keeps `uv run` from installing nanochat's training dependencies.
Leave the host's `.venv` inactive and skip the training setup commands in the repository README.

Zsh loads Oh My Zsh with Git, fzf, autosuggestions, and syntax highlighting.
Use `hx` to edit files with ty and Ruff for Python, and `tmux` to keep an inspection running across terminal disconnects while the container is running.
The image also includes Bun, Git LFS, jq, ripgrep, fd, bat, zstd, pv, and btop.

## Sign in and rebuild

Sign in separately inside the container with `codex login --device-auth` and `claude auth login`.
The configuration does not import credentials from the host.
Docker creates the named volume `nanochat-dev-home` at `/home/dev` for CLI credentials, sessions, shell history, editor settings, and caches.
Treat the volume as private and keep it when rebuilding.
Removing it deletes the saved state, and expired or revoked credentials require a new login.

To rebuild after changing the image, finish any running work and run the following on the host.

```sh
devcontainer up --workspace-folder . --remove-existing-container
```

The image supplies the CLI binaries on each rebuild.
Docker seeds `~/.zshrc` and `~/.config/helix/languages.toml` only when the volume is empty, so later rebuilds preserve personal edits.
