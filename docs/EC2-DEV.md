# Continuing `vitna-anchor` Development on AWS EC2

Use `scripts/ec2-dev.mjs` to spin up, stop, resume, and SSH into an Ubuntu 24.04 NVIDIA CUDA development box on AWS EC2 with:

- Official **AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)** resolved automatically from SSM (no hardcoded AMI IDs)
- **Strict `/32` SSH security group** locked to your current public IP (`0.0.0.0/0` is refused)
- **Automatic idle stop watchdog** (`vitna-idle-stop.timer`, default 45 minutes): stops the instance (`InstanceInitiatedShutdownBehavior=stop`) whenever there are no active SSH sessions, no running `vitna-anchor`/`llama-bench`/`nvcc`/`make` processes, and GPU utilization stays below 5%
- **Persistent gp3 EBS storage** (default 150 GB) for downloaded GGUFs across stop/start cycles, plus auto-mounted ephemeral NVMe at `/mnt/nvme` for scratch benchmarks
- **Automatic `:8765` SSH port tunnel** so `http://127.0.0.1:8765` on your laptop talks directly to the EC2 box's Anchor server and chat page

## 1. One-time local prerequisites (Windows PowerShell, macOS, or Linux)

Install AWS CLI v2 and configure your region and credentials:

```powershell
# Windows (PowerShell)
winget install -e --id Amazon.AWSCLI
aws configure
```

Create an EC2 SSH key pair once (if you do not already have one):

```powershell
mkdir -Force $HOME\.ssh | Out-Null
aws ec2 create-key-pair --key-name vitna-anchor-dev --query KeyMaterial --output text | Out-File -Encoding ascii $HOME\.ssh\vitna-anchor-dev.pem
```

Check that your account has enough G/VT GPU vCPU quota before launching:

```powershell
node scripts/ec2-dev.mjs quotas
```

> **Note:** New AWS accounts often start with a `0` vCPU quota for `All G and VT On-Demand Instances` (`L-DB2E81BA`). Request `8` vCPUs for `g6.2xlarge` (`l4`), `16` for `g6.4xlarge` (`l4-64`), or `48` for `g6.12xlarge` (`multi-l4`, Gate A13 multi-GPU) in AWS Service Quotas.

## 2. Profiles

| Profile | Instance | GPU / Compute Cap | Host RAM | Best For |
|---|---|---|---|---|
| `l4` *(default)* | `g6.2xlarge` | 1x NVIDIA L4 (24 GB, `sm_89`) | 32 GB | Daily CUDA dev, `--gpu-experts-static` on Qwen3-30B-A3B `Q4_K_M`, Linux `ktransformers`/`ik_llama`/`llama.cpp` benchmarks |
| `l4-64` | `g6.4xlarge` | 1x NVIDIA L4 (24 GB, `sm_89`) | 64 GB | 61 GB BF16 host-RAM streaming and long-context KV cache tests |
| `multi-l4` | `g6.12xlarge` | 4x NVIDIA L4 (96 GB, `sm_89`) | 192 GB | **Gate A13 multi-GPU** layer split (2-4 GPUs) and 100B+ MoE checkpoints |
| `multi-a10g` | `g5.12xlarge` | 4x NVIDIA A10G (96 GB, `sm_86`) | 192 GB | Gate A13 multi-GPU on Ampere `sm_86` |
| `t4` | `g4dn.xlarge` | 1x NVIDIA T4 (16 GB, `sm_75`) | 16 GB | Budget Turing CUDA smoke tests (SmolLM2 / OLMoE) |

## 3. Daily Workflow

```powershell
# Preview the launch plan without creating anything
node scripts/ec2-dev.mjs up --key-name vitna-anchor-dev --profile l4 --dry-run

# Launch a single-GPU L4 box (add --spot for ~60-70% lower hourly cost)
node scripts/ec2-dev.mjs up --key-name vitna-anchor-dev --profile l4 --volume-gb 150 --idle-minutes 45

# Launch a 4-GPU L4 box for Gate A13 multi-GPU work
node scripts/ec2-dev.mjs up --key-name vitna-anchor-dev --profile multi-l4 --volume-gb 250

# Connect (forwards localhost:8765 -> remote:8765 automatically)
node scripts/ec2-dev.mjs ssh

# Stop when done (halts hourly GPU billing; keeps models and git checkout on EBS)
node scripts/ec2-dev.mjs stop

# Resume later (automatically updates the /32 SSH rule if your IP changed)
node scripts/ec2-dev.mjs start

# Destroy permanently when finished
node scripts/ec2-dev.mjs terminate --yes
```

## 4. On the EC2 Box

Watch the initial cloud-init CUDA build complete (~2-3 minutes on first boot):

```bash
tail -f /var/log/vitna-anchor-init.log
```

Rebuild and run tests after editing C/CUDA code:

```bash
cd ~/vitna-anchor
make -C engine VITNA_CUDA=1 CUDA_ARCH=native all vitna-anchor-tests
./engine/vitna-anchor-tests
npm test
```

Check multi-GPU topology (on `multi-l4` / `multi-a10g`):

```bash
nvidia-smi topo -m
```

## Note on AMD ROCm / HIP (Other Half of Gate A13)

AWS EC2's `g4ad` instances use older Radeon Pro V520 (`gfx1011`, RDNA1) GPUs without current ROCm support. Use EC2 for all single-GPU and multi-GPU NVIDIA CUDA development, and use an hourly ROCm host (MI300X or RDNA3/4) specifically for `make -C engine VITNA_HIP=1` validation.
