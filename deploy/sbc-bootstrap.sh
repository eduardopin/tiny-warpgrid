#!/usr/bin/env bash
# Preparo do KickPi K2B (Armbian/Ubuntu 64-bit): zram 2 GB zstd, swappiness e menos escrita no eMMC.
# Idempotente. Uso:  sudo bash deploy/k2b-bootstrap.sh            # aplica
#                    bash deploy/k2b-bootstrap.sh --dry-run        # so mostra
set -euo pipefail

DRY=0
case "${1:-}" in
  --dry-run) DRY=1 ;;
  "") ;;
  *) echo "uso: $0 [--dry-run]" >&2; exit 2 ;;
esac

run() {
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; else "$@"; fi
}

write_file() { # caminho; conteudo no stdin
  local path=$1 body
  body=$(cat)
  if [ "$DRY" = 1 ]; then
    printf '+ gravar %s:\n%s\n' "$path" "$body"
  else
    mkdir -p "$(dirname "$path")"
    printf '%s\n' "$body" > "$path"
  fi
}

if [ "$DRY" = 0 ]; then
  [ "$(id -u)" = 0 ] || { echo "rode como root (sudo)" >&2; exit 1; }
  [ "$(uname -m)" = aarch64 ] || { echo "este script e para aarch64 (K2B); use --dry-run em outra maquina" >&2; exit 1; }
fi

# 1. zram 2 GB zstd, substituindo o swap em zram que a distro ja tenha criado
write_file /usr/local/sbin/warpgrid-zram <<'UNIT'
#!/usr/bin/env bash
set -euo pipefail
modprobe zram
for dev in $(awk '/^\/dev\/zram/ {print $1}' /proc/swaps); do swapoff "$dev"; done
dev=$(zramctl --find --size 2G --algorithm zstd)
mkswap "$dev" >/dev/null
swapon --priority 100 "$dev"
UNIT
run chmod 755 /usr/local/sbin/warpgrid-zram

write_file /etc/systemd/system/warpgrid-zram.service <<'UNIT'
[Unit]
Description=WarpGrid Edge: swap em zram 2G zstd
After=armbian-zram-config.service zramswap.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/warpgrid-zram

[Install]
WantedBy=multi-user.target
UNIT

# 2. memoria e escrita em disco
write_file /etc/sysctl.d/90-warpgrid-edge.conf <<'CONF'
vm.swappiness=100
vm.page-cluster=0
vm.dirty_background_ratio=5
vm.dirty_ratio=20
vm.dirty_writeback_centisecs=1500
CONF

# 3. journal em RAM
write_file /etc/systemd/journald.conf.d/90-warpgrid-edge.conf <<'CONF'
[Journal]
Storage=volatile
RuntimeMaxUse=32M
CONF

# 4. /tmp em tmpfs (so se o fstab ainda nao trata /tmp)
if ! grep -qE '^[^#]+[[:space:]]/tmp[[:space:]]' /etc/fstab 2>/dev/null; then
  if [ "$DRY" = 1 ]; then
    echo "+ acrescentar /tmp tmpfs (256M) em /etc/fstab"
  else
    cp -n /etc/fstab /etc/fstab.warpgrid.bak
    echo 'tmpfs /tmp tmpfs rw,nosuid,nodev,noatime,size=256M,mode=1777 0 0' >> /etc/fstab
  fi
fi

# 5. logs do Docker limitados (nao sobrescreve configuracao existente)
if [ -e /etc/docker/daemon.json ]; then
  echo "aviso: /etc/docker/daemon.json ja existe; confira log-opts max-size/max-file"
else
  write_file /etc/docker/daemon.json <<'CONF'
{"log-driver": "local", "log-opts": {"max-size": "5m", "max-file": "2"}}
CONF
fi

run systemctl daemon-reload
run systemctl enable --now warpgrid-zram.service
run sysctl --system
run mkdir -p /opt/warpgrid/models

if [ "$DRY" = 0 ] && ! grep -qw memory /sys/fs/cgroup/cgroup.controllers 2>/dev/null; then
  echo "aviso: cgroup de memoria indisponivel; os mem_limit do compose nao serao aplicados" >&2
fi
echo "ok. Reinicie para ativar /tmp em tmpfs, journal volatil e a config do Docker."
