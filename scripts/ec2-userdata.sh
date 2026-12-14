#!/usr/bin/env bash
# Cloud-init bootstrap for a vitna-anchor NVIDIA CUDA development box on EC2
# (Ubuntu 24.04 + AWS Deep Learning Base OSS Nvidia Driver GPU AMI).
#
# Placeholders replaced by scripts/ec2-dev.mjs:
#   __IDLE_MINUTES__  idle timeout before automatic `shutdown -h now` (default 45)
#   __REPO_URL__      git repository URL to clone
#   __REPO_BRANCH__   branch to check out

set -euo pipefail

exec > >(tee -a /var/log/vitna-anchor-init.log) 2>&1

IDLE_MINUTES="__IDLE_MINUTES__"
REPO_URL="__REPO_URL__"
REPO_BRANCH="__REPO_BRANCH__"

echo "[vitna-ec2] starting bootstrap at $(date -u +%FT%TZ)"

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y \
  build-essential \
  clang \
  cmake \
  curl \
  git \
  htop \
  jq \
  libnuma-dev \
  numactl \
  pkg-config \
  python3-pip \
  python3-venv \
  ripgrep \
  tmux

# Ensure Node.js 22+ is available for vitna-anchor's CLI and test suite.
NODE_MAJOR=0
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -p 'Number(process.versions.node.split(".")[0])' 2>/dev/null || echo 0)"
fi
if [ "$NODE_MAJOR" -lt 22 ]; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi
echo "[vitna-ec2] node $(node -v), clang $(clang --version | head -n1)"

# Mount or reuse ephemeral NVMe instance store (if present) at /mnt/nvme for fast
# scratch benchmarks and drive-streaming tests. Deep Learning AMIs pre-mount
# ephemeral NVMe under /opt/dlami/nvme via LVM; reuse it if already mounted.
if mountpoint -q /opt/dlami/nvme 2>/dev/null; then
  echo "[vitna-ec2] reusing DLAMI instance store at /opt/dlami/nvme"
  mkdir -p /opt/dlami/nvme/vitna
  chown ubuntu:ubuntu /opt/dlami/nvme/vitna
  ln -sfn /opt/dlami/nvme/vitna /mnt/nvme
else
  ROOT_DISK="$(lsblk -no PKNAME "$(findmnt -n -o SOURCE /)" 2>/dev/null | head -n1 || true)"
  NVME_DEV=""
  for dev in /dev/nvme*n1; do
    [ -b "$dev" ] || continue
    base="$(basename "$dev")"
    if [ "$base" = "$ROOT_DISK" ]; then
      continue
    fi
    fstype="$(blkid -o value -s TYPE "$dev" 2>/dev/null || true)"
    if [ "$fstype" = "LVM2_member" ]; then
      continue
    fi
    if ! findmnt -n "$dev" >/dev/null 2>&1; then
      NVME_DEV="$dev"
      break
    fi
  done

  if [ -n "$NVME_DEV" ]; then
    echo "[vitna-ec2] formatting and mounting instance store $NVME_DEV at /mnt/nvme"
    if ! blkid "$NVME_DEV" >/dev/null 2>&1; then
      mkfs.ext4 -F "$NVME_DEV"
    fi
    mkdir -p /mnt/nvme
    mount "$NVME_DEV" /mnt/nvme && chown ubuntu:ubuntu /mnt/nvme || true
  fi
fi

# Install idle auto-stop watchdog so a forgotten GPU box stops itself instead
# of burning compute hours. Requires InstanceInitiatedShutdownBehavior=stop.
cat >/usr/local/bin/vitna-idle-stop.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

IDLE_LIMIT_MIN="${VITNA_IDLE_MINUTES:-45}"
STAMP_FILE="/var/run/vitna-idle-since"

if [ "$IDLE_LIMIT_MIN" -le 0 ] 2>/dev/null; then
  rm -f "$STAMP_FILE"
  exit 0
fi

# 1. Active SSH sessions (interactive logins or active sshd child sessions).
SSH_USERS="$(who | wc -l | tr -d ' ')"
if [ "${SSH_USERS:-0}" -gt 0 ]; then
  rm -f "$STAMP_FILE"
  exit 0
fi

# 2. Active compute or benchmark processes (even detached inside tmux/nohup).
if pgrep -x 'vitna-anchor|vitna-anchor-tests|llama-bench|llama-cli|llama-server|nvcc|make|cmake' >/dev/null 2>&1; then
  rm -f "$STAMP_FILE"
  exit 0
fi

# 3. Any NVIDIA GPU currently >= 5% utilization.
if command -v nvidia-smi >/dev/null 2>&1; then
  MAX_UTIL="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk 'BEGIN{m=0} {if ($1+0 > m) m=$1+0} END{print m}')"
  if [ "${MAX_UTIL:-0}" -ge 5 ]; then
    rm -f "$STAMP_FILE"
    exit 0
  fi
fi

NOW="$(date +%s)"
if [ ! -f "$STAMP_FILE" ]; then
  echo "$NOW" > "$STAMP_FILE"
  exit 0
fi

SINCE="$(cat "$STAMP_FILE" 2>/dev/null || echo "$NOW")"
ELAPSED_MIN="$(( (NOW - SINCE) / 60 ))"
if [ "$ELAPSED_MIN" -ge "$IDLE_LIMIT_MIN" ]; then
  logger -t vitna-idle-stop "Idle for ${ELAPSED_MIN}m (limit ${IDLE_LIMIT_MIN}m); stopping instance."
  rm -f "$STAMP_FILE"
  /sbin/shutdown -h now
fi
EOF
chmod +x /usr/local/bin/vitna-idle-stop.sh

cat >/etc/systemd/system/vitna-idle-stop.service <<EOF
[Unit]
Description=Vitna Anchor EC2 idle auto-stop check

[Service]
Type=oneshot
Environment=VITNA_IDLE_MINUTES=${IDLE_MINUTES}
ExecStart=/usr/local/bin/vitna-idle-stop.sh
EOF

cat >/etc/systemd/system/vitna-idle-stop.timer <<'EOF'
[Unit]
Description=Run Vitna Anchor idle auto-stop check every 5 minutes

[Timer]
OnBootSec=15min
OnUnitActiveSec=5min
Unit=vitna-idle-stop.service

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now vitna-idle-stop.timer

# Clone vitna-anchor and run an initial CUDA build + unit test check as ubuntu.
mkdir -p /home/ubuntu/models
chown -R ubuntu:ubuntu /home/ubuntu/models

su - ubuntu -c "
  set -euo pipefail
  export PATH=/usr/local/cuda/bin:\$PATH
  if [ ! -d /home/ubuntu/vitna-anchor ]; then
    git clone --branch '${REPO_BRANCH}' '${REPO_URL}' /home/ubuntu/vitna-anchor
  fi
  cd /home/ubuntu/vitna-anchor
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
  fi
  if command -v nvcc >/dev/null 2>&1; then
    make -C engine VITNA_CUDA=1 CUDA_ARCH=native all vitna-anchor-tests
    ./engine/vitna-anchor-tests
  else
    make -C engine all vitna-anchor-tests
    ./engine/vitna-anchor-tests
  fi
"

echo "[vitna-ec2] bootstrap complete at $(date -u +%FT%TZ)"
touch /var/run/vitna-anchor-ready
