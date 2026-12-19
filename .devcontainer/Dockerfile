# Codex installs into the mounted home. The other native tools live in the image.
FROM scratch AS downloads-arm64
ADD --checksum=sha256:18656a3bf0ea5641f5796ae4213b75255579a70a0fded2f337933785568cdf84 \
    https://github.com/oven-sh/bun/releases/download/bun-v1.4.5/bun-linux-aarch64.zip /bun.zip
ADD --checksum=sha256:d93afa15236be5901ac798ba8f4ca13b173cfb00b791386c0dad0146942ef92e \
    https://downloads.claude.ai/claude-code-releases/2.1.345/linux-arm64/claude.zst /claude.zst
ADD --checksum=sha256:f2ff1bc9dddda79d7c019dfb17f95b3c8a180b1fb2011ee339c6882711ae9bbd \
    https://github.com/zellij-org/zellij/releases/download/v0.46.1/zellij-aarch64-unknown-linux-gnu.tar.gz /zellij.tar.gz

FROM scratch AS downloads-amd64
ADD --checksum=sha256:94559b3b528995a49452f9f2404cec74f2efd7d06e0a000a8cd214b02c3666eb \
    https://github.com/oven-sh/bun/releases/download/bun-v1.4.5/bun-linux-x64.zip /bun.zip
ADD --checksum=sha256:6a14abf06806ea602b4c4d21f876d2c3cb5af0f8e1959b9e53db774283db6e5c \
    https://downloads.claude.ai/claude-code-releases/2.1.345/linux-x64/claude.zst /claude.zst
ADD --checksum=sha256:5bbfb977f383b78e9c3cc9342511f9a84d05f2283fb53f158737dcea2d59e2a6 \
    https://github.com/zellij-org/zellij/releases/download/v0.46.1/zellij-x86_64-unknown-linux-gnu.tar.gz /zellij.tar.gz

FROM downloads-${TARGETARCH} AS downloads
ADD --checksum=sha256:6a81f128901457a26c0c263e1d913446fe474a8ba63b5d8e3b2c01e1a8df61ff \
    https://codeload.github.com/ohmyzsh/ohmyzsh/tar.gz/00c141115932577ef6b619e18e9238bf3ffdb283 /oh-my-zsh.tar.gz

FROM registry.fedoraproject.org/fedora:45
RUN dnf -y --setopt=install_weak_deps=False install \
        bat btop chromium-headless curl fd-find findutils fzf git git-lfs gzip \
        google-noto-sans-sc-fonts helix helix-parsers helix-themes jq less libseccomp \
        openssh-clients procps-ng pv python3.10 ripgrep ruff shadow-utils sudo \
        tar tmux tree ty tzdata unzip uv wget2-wget which zsh \
        zsh-autosuggestions zsh-syntax-highlighting zstd \
    && dnf clean all

# Match the repository's Python version without syncing its training dependencies.
ENV VIRTUAL_ENV=/opt/analysis
RUN uv venv --python /usr/bin/python3.10 "$VIRTUAL_ENV" \
    && uv pip install --no-cache polars pyarrow duckdb==1.5.6 duckdb-cli==1.5.6 ipython rich tiktoken rustbpe==0.1.0
ENV PATH="$VIRTUAL_ENV/bin:$PATH" UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" UV_NO_SYNC=1

RUN --mount=from=downloads,target=/mnt/downloads \
    mkdir -p /opt/oh-my-zsh \
    && tar --no-same-owner --no-same-permissions -xzf /mnt/downloads/oh-my-zsh.tar.gz -C /opt/oh-my-zsh --strip-components=1 \
    && tar --no-same-owner -xzf /mnt/downloads/zellij.tar.gz -C /usr/local/bin zellij \
    && zstd -d /mnt/downloads/claude.zst -o /usr/local/bin/claude \
    && unzip -j /mnt/downloads/bun.zip '*/bun' -d /usr/local/bin \
    && chmod 755 /usr/local/bin/claude /usr/local/bin/bun \
    && ln -s bun /usr/local/bin/bunx

COPY .zshrc /etc/skel/.zshrc
COPY helix/languages.toml /etc/skel/.config/helix/languages.toml
RUN useradd --create-home --shell /usr/bin/zsh dev \
    && echo 'dev ALL=(ALL:ALL) NOPASSWD: ALL' > /etc/sudoers.d/dev \
    && chmod 0440 /etc/sudoers.d/dev
USER dev
ENV HOME=/home/dev SHELL=/usr/bin/zsh EDITOR=hx VISUAL=hx LANG=C.UTF-8 TZ=Asia/Singapore
ENV PATH="$HOME/.local/bin:$PATH"
CMD ["zsh"]
