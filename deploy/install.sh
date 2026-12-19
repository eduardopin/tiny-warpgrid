#!/usr/bin/env bash
# Tiny-WarpGrid — Universal One-Command Installer for ARM64 SBCs
# Works on: Raspberry Pi 3/4/5/Zero 2W (64-bit), KickPi K2B, Banana Pi, Radxa Rock, Orange Pi
# Powered by cg-lab/warpgrid (https://github.com/cglab-public/warpgrid)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/eduardopin/tiny-warpgrid/main/deploy/install.sh | bash
#   MODEL=gemma4 curl -fsSL https://raw.githubusercontent.com/eduardopin/tiny-warpgrid/main/deploy/install.sh | bash
#
# Environment overrides:
#   TINY_WARPGRID_VERSION=v0.1.0    Release tag to download
#   MODEL=llama1b|gemma4|both       Default: llama1b (671 MB, 3.85 tok/s on 4 GB Cortex-A53)
#   INSTALL_DIR=/opt/tiny-warpgrid  Target installation prefix
#   SKIP_SYSTEMD=1                  Skip systemd service registration
set -euo pipefail

REPO_SLUG="${TINY_WARPGRID_REPO:-eduardopin/tiny-warpgrid}"
VERSION="${TINY_WARPGRID_VERSION:-v0.1.0}"
MODEL="${MODEL:-llama1b}"
INSTALL_DIR="${INSTALL_DIR:-/opt/tiny-warpgrid}"
DATA_DIR="${DATA_DIR:-/var/lib/tiny-warpgrid}"
RELEASE_BASE="https://github.com/${REPO_SLUG}/releases/download/${VERSION}"

RED='\033[0;31m'; GRN='\033[0;32m'; CYN='\033[0;36m'; YLW='\033[1;33m'; NC='\033[0m'
log()  { printf "${CYN}[tiny-warpgrid]${NC} %s\n" "$*"; }
ok()   { printf "${GRN}[tiny-warpgrid]${NC} %s\n" "$*"; }
warn() { printf "${YLW}[tiny-warpgrid]${NC} %s\n" "$*" >&2; }
die()  { printf "${RED}[tiny-warpgrid] ERROR:${NC} %s\n" "$*" >&2; exit 1; }

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "arm64" ]]; then
  warn "Detected architecture: $ARCH. Prebuilt binary is linux/arm64 (ARMv8.0-A NEON)."
  warn "On x86_64 or macOS, run 'make test' or build upstream cg-lab/warpgrid natively."
  [[ "${ALLOW_NON_ARM64:-0}" == "1" ]] || die "Set ALLOW_NON_ARM64=1 to install scripts/hub without ARM64 binary."
fi

SUDO=""
if [[ $EUID -ne 0 ]]; then
  command -v sudo >/dev/null 2>&1 || die "Please run as root or install sudo."
  SUDO="sudo"
fi

for cmd in curl python3; do
  command -v "$cmd" >/dev/null 2>&1 || die "Missing required tool: $cmd"
done

log "Installing Tiny-WarpGrid ${VERSION} into ${INSTALL_DIR} (model=${MODEL}, arch=${ARCH})..."
$SUDO mkdir -p "${INSTALL_DIR}"/{models,agent,hub/static,deploy,scripts} "${DATA_DIR}"

# 1. Fetch repository files (agent, hub, dashboard, systemd templates)
TMP_TAR="$(mktemp -d)"
trap 'rm -rf "$TMP_TAR"' EXIT
log "Downloading Tiny-WarpGrid application bundle..."
curl -fsSL "https://github.com/${REPO_SLUG}/archive/refs/heads/main.tar.gz" | tar -xz -C "$TMP_TAR" --strip-components=1
$SUDO cp -r "$TMP_TAR/agent" "$TMP_TAR/hub" "$TMP_TAR/deploy" "$TMP_TAR/scripts" "${INSTALL_DIR}/"

# 2. Download prebuilt ARMv8.0-A NEON inference engine (universal Cortex-A53/A55/A72/A76)
if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
  log "Downloading warpgrid-nocuda-neon (ARMv8.0-A universal NEON binary, ~1.9 MB)..."
  $SUDO curl -fL --progress-bar "${RELEASE_BASE}/warpgrid-nocuda-neon-linux-arm64" \
    -o "${INSTALL_DIR}/warpgrid-nocuda"
  $SUDO chmod +x "${INSTALL_DIR}/warpgrid-nocuda"
fi

# 3. Download distilled/pruned GGUF model(s)
download_model() {
  local fname="$1"
  local target="${INSTALL_DIR}/models/${fname}"
  if [[ -f "$target" ]]; then
    ok "Model already present: ${target}"
    return
  fi
  log "Downloading ${fname} from GitHub Release ${VERSION}..."
  $SUDO curl -fL --progress-bar "${RELEASE_BASE}/${fname}" -o "${target}.part"
  $SUDO mv "${target}.part" "${target}"
}

DEFAULT_MODEL="Llama-3.2-1B-PT-EN-edge-Q4_0.gguf"
DEFAULT_NAME="llama-3.2-1b-pt-en"
case "$MODEL" in
  llama1b)
    download_model "Llama-3.2-1B-PT-EN-edge-Q4_0.gguf"
    ;;
  gemma4)
    download_model "gemma-4-E2B-PT-EN-Q4_0.gguf"
    DEFAULT_MODEL="gemma-4-E2B-PT-EN-Q4_0.gguf"
    DEFAULT_NAME="gemma-4-e2b-pt-en"
    ;;
  both)
    download_model "Llama-3.2-1B-PT-EN-edge-Q4_0.gguf"
    download_model "gemma-4-E2B-PT-EN-Q4_0.gguf"
    ;;
  none)
    warn "Skipping model download (MODEL=none). Copy your .gguf into ${INSTALL_DIR}/models/."
    ;;
  *)
    die "Unknown MODEL=${MODEL}. Use: llama1b | gemma4 | both | none"
    ;;
esac

# 4. Register systemd services (Brain :8888 + Home Hub PWA :8080)
if [[ "${SKIP_SYSTEMD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
  log "Installing systemd services..."
  $SUDO tee /etc/systemd/system/tiny-warpgrid-brain.service >/dev/null <<EOF
[Unit]
Description=Tiny-WarpGrid Local AI Brain (ARMv8 NEON — powered by cg-lab/warpgrid)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
ExecStart=${INSTALL_DIR}/warpgrid-nocuda \\
  --model ${INSTALL_DIR}/models/${DEFAULT_MODEL} \\
  --served-model-name ${DEFAULT_NAME} \\
  --host 127.0.0.1 \\
  --port 8888 \\
  --max-seq-len 4096 \\
  --max-slots 1 \\
  --spec-ngram
Restart=on-failure
RestartSec=5
MemoryMax=2400M
Nice=-5

[Install]
WantedBy=multi-user.target
EOF

  $SUDO tee /etc/systemd/system/tiny-warpgrid-hub.service >/dev/null <<EOF
[Unit]
Description=Tiny-WarpGrid Home Hub PWA (Voice, TV Cast, Alexa, 3D Printer, LAN Burst)
After=network-online.target tiny-warpgrid-brain.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
Environment=WG_DB=${DATA_DIR}/agent.db
Environment=WG_HUB_CONFIG=${DATA_DIR}/devices.json
Environment=WG_EDGE_URL=http://127.0.0.1:8888/v1
Environment=WG_EDGE_MODEL=${DEFAULT_NAME}
Environment=WG_MODELS_DIR=${INSTALL_DIR}/models
ExecStart=/usr/bin/python3 ${INSTALL_DIR}/hub/web_server.py --host 0.0.0.0 --port 8080
Restart=on-failure
RestartSec=3
MemoryMax=256M

[Install]
WantedBy=multi-user.target
EOF

  $SUDO systemctl daemon-reload
  if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]] && [[ "$MODEL" != "none" ]]; then
    $SUDO systemctl enable --now tiny-warpgrid-brain.service tiny-warpgrid-hub.service
  else
    $SUDO systemctl enable --now tiny-warpgrid-hub.service
  fi
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
IP="${IP:-127.0.0.1}"
ok "Tiny-WarpGrid installed successfully!"
echo ""
echo "  Home Hub Dashboard (Mobile/Desktop):  http://${IP}:8080"
echo "  10-Foot Living Room TV App:           http://${IP}:8080/tv"
echo "  OpenAI-Compatible Local AI API:       http://127.0.0.1:8888/v1"
echo ""
echo "  Next: pair with cg-lab/warpgrid on your GPU PC for instant 256K LAN Burst!"
echo "        Set WG_BURST_URL=http://<your-gpu-pc>:8888/v1 in /etc/systemd/system/tiny-warpgrid-hub.service"
