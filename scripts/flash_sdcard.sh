#!/usr/bin/env bash
# Grava Armbian KickPi K2B (H618 4GB) num microSD removivel e ja injeta o pacote completo
# do WarpGrid Edge (/opt/warpgrid-edge: warpgrid-nocuda + GGUF Q4_K_M + agent + systemd).
#
# Uso:
#   sudo bash scripts/flash_k2b_sdcard.sh /dev/sdX          # ou /dev/mmcblk0
#   sudo bash scripts/flash_k2b_sdcard.sh --list            # lista discos removiveis
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="${K2B_IMG:-$REPO/dist/k2b-image/Armbian_Kickpik2b_trixie_6.18.68_minimal.img}"
BUNDLE="${K2B_BUNDLE:-$REPO/dist/k2b-bundle}"
SERVICE_SRC="$REPO/deploy/warpgrid-edge.service"

if [[ "${1:-}" == "--list" || $# -lt 1 ]]; then
  echo "Discos removiveis detectados:"
  lsblk -d -o NAME,SIZE,RM,TRAN,MODEL,SERIAL | awk 'NR==1 || $3=="1"'
  exit 0
fi

DEV="$1"
if [[ $EUID -ne 0 ]]; then
  echo "erro: rode com sudo (necessario para gravar e montar o microSD)" >&2
  exit 1
fi
if [[ ! -b "$DEV" ]]; then
  echo "erro: $DEV nao e um dispositivo de bloco valido" >&2
  exit 2
fi
BASE="$(basename "$DEV")"
if [[ "$BASE" == nvme* ]]; then
  echo "RECUSADO: $DEV parece disco NVMe interno!" >&2
  exit 3
fi
RM="$(cat "/sys/block/$BASE/removable" 2>/dev/null || echo 0)"
if [[ "$RM" != "1" && "$BASE" != mmcblk* ]]; then
  echo "RECUSADO: $DEV nao esta marcado como removivel (removable=$RM)!" >&2
  exit 3
fi
if lsblk -no MOUNTPOINT "$DEV" | grep -Eq '^(/|/home|/boot|/boot/efi)$'; then
  echo "RECUSADO: $DEV contem ponto de montagem do sistema host!" >&2
  exit 3
fi
if [[ ! -f "$IMG" ]]; then
  echo "erro: imagem nao encontrada em $IMG" >&2
  exit 2
fi
if [[ ! -x "$BUNDLE/warpgrid-nocuda" || ! -f "$BUNDLE/models/Llama-3.2-1B-PT-EN-warpgrid-edge-Q4_K_M.gguf" ]]; then
  echo "erro: bundle incompleto em $BUNDLE" >&2
  exit 2
fi

echo "=== 1. DESMONTANDO PARTICOES ATUAIS DE $DEV ==="
for p in $(lsblk -ln -o PATH "$DEV" | tail -n +2); do
  umount "$p" 2>/dev/null || true
done

echo "=== 2. GRAVANDO ARMBIAN KICKPI K2B EM $DEV ==="
dd if="$IMG" of="$DEV" bs=4M status=progress conv=fsync
sync
partprobe "$DEV" 2>/dev/null || true
sleep 2

# Detecta a particao rootfs (geralmente particao 1 no Armbian sunxi)
if [[ "$DEV" == *mmcblk* ]]; then
  ROOT_PART="${DEV}p1"
else
  ROOT_PART="${DEV}1"
fi
if [[ ! -b "$ROOT_PART" ]]; then
  echo "erro: particao rootfs $ROOT_PART nao encontrada apos gravacao" >&2
  exit 4
fi

echo "=== 3. EXPANDINDO PARTICAO ROOTFS ($ROOT_PART) PARA CABER O MODELO (770 MiB) ==="
if command -v parted >/dev/null 2>&1; then
  parted -s "$DEV" ---pretend-input-tty resizepart 1 100% 2>/dev/null || parted -s "$DEV" resizepart 1 100%
  partprobe "$DEV" 2>/dev/null || true
  sleep 1
fi
e2fsck -fy "$ROOT_PART" || true
resize2fs "$ROOT_PART"

MNT="$(mktemp -d)"
cleanup() {
  sync
  umount "$MNT" 2>/dev/null || true
  rmdir "$MNT" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== 4. INJETANDO WARPGRID EDGE BUNDLE EM /opt/warpgrid-edge ==="
mount "$ROOT_PART" "$MNT"
mkdir -p "$MNT/opt/warpgrid-edge/models" "$MNT/var/lib/warpgrid-edge"
cp -a "$BUNDLE/warpgrid-nocuda" "$MNT/opt/warpgrid-edge/"
cp -a "$BUNDLE/models/Llama-3.2-1B-PT-EN-warpgrid-edge-Q4_K_M.gguf" "$MNT/opt/warpgrid-edge/models/"
cp -a "$BUNDLE/agent" "$BUNDLE/deploy" "$MNT/opt/warpgrid-edge/"
chmod +x "$MNT/opt/warpgrid-edge/warpgrid-nocuda" "$MNT/opt/warpgrid-edge/deploy/k2b-bootstrap.sh"

# Instala e habilita o servico systemd warpgrid-edge.service
install -m 0644 "$SERVICE_SRC" "$MNT/etc/systemd/system/warpgrid-edge.service"
mkdir -p "$MNT/etc/systemd/system/multi-user.target.wants"
ln -sf /etc/systemd/system/warpgrid-edge.service "$MNT/etc/systemd/system/multi-user.target.wants/warpgrid-edge.service"

# Opcional: injeta chave SSH publica do usuario chamador (se existir)
ORIG_HOME="$(eval echo "~${SUDO_USER:-root}")"
for pub in "$ORIG_HOME/.ssh/id_ed25519.pub" "$ORIG_HOME/.ssh/id_rsa.pub"; do
  if [[ -f "$pub" ]]; then
    mkdir -p "$MNT/root/.ssh"
    chmod 700 "$MNT/root/.ssh"
    cat "$pub" >> "$MNT/root/.ssh/authorized_keys"
    chmod 600 "$MNT/root/.ssh/authorized_keys"
    echo "Chave SSH injetada de $pub"
    break
  fi
done

df -h "$MNT"
echo "=== PRONTO! MICROSD DO KICKPI K2B GRAVADO E PRE-CARREGADO COM WARPGRID EDGE ==="
echo "Insira o microSD no KickPi K2B, ligue cabo Ethernet + fonte 5V 3A."
echo "No primeiro boot do Armbian: login root / senha padrao 1234 (ou sua chave SSH)."
echo "O servico warpgrid-edge.service sobe automaticamente em http://127.0.0.1:8888/v1 !"
echo "Teste imediato no K2B: python3 /opt/warpgrid-edge/agent/router.py ask 'Liga a luz da sala'"
