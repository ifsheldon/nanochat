export ZSH=/opt/oh-my-zsh
ZSH_THEME="robbyrussell"
zstyle ':omz:update' mode disabled

plugins=(git fzf)
source "$ZSH/oh-my-zsh.sh"
source /usr/share/zsh-autosuggestions/zsh-autosuggestions.zsh
source /usr/share/zsh-syntax-highlighting/zsh-syntax-highlighting.zsh
