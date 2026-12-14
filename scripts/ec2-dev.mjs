#!/usr/bin/env node
/**
 * Cross-platform AWS EC2 GPU dev-box manager for vitna-anchor.
 *
 * Uses the local `aws` CLI and `ssh` (no third-party npm dependencies) so it
 * works identically from Windows PowerShell, macOS, and Linux.
 *
 * Subcommands:
 *   quotas                      Show EC2 G/VT On-Demand and Spot vCPU quotas
 *   up [options]                Launch a CUDA dev box with idle auto-stop
 *   status                      Show current vitna-anchor dev instance(s)
 *   start                       Start a stopped dev box and refresh /32 SSH rule
 *   stop                        Stop the running dev box (compute billing stops)
 *   ssh [--no-tunnel] [cmd...]  SSH into the dev box (forwards :8765 by default)
 *   terminate --yes             Terminate the dev box permanently
 */

import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const USERDATA_TEMPLATE = join(__dirname, 'ec2-userdata.sh');

export const DLAMI_SSM_PARAM =
  '/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id';

export const PROFILES = Object.freeze({
  l4: {
    instanceType: 'g6.2xlarge',
    gpus: '1x NVIDIA L4 (24 GB, sm_89)',
    ramGb: 32,
    vcpus: 8,
    summary: 'Single-GPU CUDA dev, --gpu-experts-static on Qwen3-30B-A3B Q4_K_M, ktransformers/ik_llama Linux benchmarks',
  },
  'l4-64': {
    instanceType: 'g6.4xlarge',
    gpus: '1x NVIDIA L4 (24 GB, sm_89)',
    ramGb: 64,
    vcpus: 16,
    summary: 'Single-GPU L4 with 64 GB host RAM for 61 GB BF16 streaming and large host KV cache tests',
  },
  'multi-l4': {
    instanceType: 'g6.12xlarge',
    gpus: '4x NVIDIA L4 (96 GB total VRAM, sm_89)',
    ramGb: 192,
    vcpus: 48,
    summary: 'Gate A13 multi-GPU layer split (2-4 GPUs) and 100B+ MoE checkpoints',
  },
  'multi-a10g': {
    instanceType: 'g5.12xlarge',
    gpus: '4x NVIDIA A10G (96 GB total VRAM, sm_86)',
    ramGb: 192,
    vcpus: 48,
    summary: 'Gate A13 multi-GPU on Ampere sm_86 (matches RTX 30xx architecture)',
  },
  t4: {
    instanceType: 'g4dn.xlarge',
    gpus: '1x NVIDIA T4 (16 GB, sm_75)',
    ramGb: 16,
    vcpus: 4,
    summary: 'Low-cost sm_75 Turing CUDA smoke tests (SmolLM2 / OLMoE)',
  },
});

export const DEFAULT_TAG_NAME = 'vitna-anchor-dev';
export const DEFAULT_SG_NAME = 'vitna-anchor-dev-sg';
export const DEFAULT_REPO_URL = 'https://github.com/convexityos/vitna-anchor.git';

export function parseArgs(argv) {
  const args = [...argv];
  const command = args.shift() || 'help';
  const opts = {
    profile: 'l4',
    instanceType: null,
    region: process.env.AWS_REGION || process.env.AWS_DEFAULT_REGION || null,
    keyName: process.env.VITNA_EC2_KEY_NAME || null,
    keyFile: process.env.VITNA_EC2_KEY_FILE || null,
    volumeGb: 150,
    idleMinutes: 45,
    spot: false,
    dryRun: false,
    yes: false,
    noTunnel: false,
    port: 8765,
    name: DEFAULT_TAG_NAME,
    sgName: DEFAULT_SG_NAME,
    repoUrl: DEFAULT_REPO_URL,
    branch: 'main',
    sshCidr: null,
    amiId: null,
    extra: [],
  };

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--') {
      opts.extra.push(...args.slice(i + 1));
      break;
    }
    const next = () => {
      if (i + 1 >= args.length) throw new Error(`Missing value for ${a}`);
      return args[++i];
    };
    switch (a) {
      case '--profile': opts.profile = next(); break;
      case '--instance-type': opts.instanceType = next(); break;
      case '--region': opts.region = next(); break;
      case '--key-name': opts.keyName = next(); break;
      case '--key-file': opts.keyFile = next(); break;
      case '--volume-gb': opts.volumeGb = Number(next()); break;
      case '--idle-minutes': opts.idleMinutes = Number(next()); break;
      case '--spot': opts.spot = true; break;
      case '--dry-run': opts.dryRun = true; break;
      case '--yes': opts.yes = true; break;
      case '--no-tunnel': opts.noTunnel = true; break;
      case '--port': opts.port = Number(next()); break;
      case '--name': opts.name = next(); break;
      case '--sg-name': opts.sgName = next(); break;
      case '--repo-url': opts.repoUrl = next(); break;
      case '--branch': opts.branch = next(); break;
      case '--ssh-cidr': opts.sshCidr = next(); break;
      case '--ami-id': opts.amiId = next(); break;
      case '-h':
      case '--help':
        return { command: 'help', opts };
      default:
        if (command === 'ssh') {
          opts.extra.push(a);
        } else {
          throw new Error(`Unknown option: ${a}`);
        }
    }
  }

  if (!Number.isInteger(opts.volumeGb) || opts.volumeGb < 50 || opts.volumeGb > 4000) {
    throw new Error(`--volume-gb must be an integer between 50 and 4000 (got ${opts.volumeGb})`);
  }
  if (!Number.isInteger(opts.idleMinutes) || opts.idleMinutes < 0 || opts.idleMinutes > 1440) {
    throw new Error(`--idle-minutes must be an integer between 0 and 1440 (got ${opts.idleMinutes})`);
  }
  if (!Number.isInteger(opts.port) || opts.port < 1 || opts.port > 65535) {
    throw new Error(`--port must be between 1 and 65535 (got ${opts.port})`);
  }
  if (!opts.instanceType) {
    const p = PROFILES[opts.profile];
    if (!p) {
      throw new Error(`Unknown --profile "${opts.profile}". Valid: ${Object.keys(PROFILES).join(', ')}`);
    }
    opts.instanceType = p.instanceType;
  }

  return { command, opts };
}

export function validateSshCidr(cidr) {
  const trimmed = String(cidr || '').trim();
  if (!/^\d{1,3}(?:\.\d{1,3}){3}\/\d{1,2}$/.test(trimmed)) {
    throw new Error(`Invalid IPv4 CIDR "${trimmed}"`);
  }
  if (trimmed === '0.0.0.0/0') {
    throw new Error('Refusing 0.0.0.0/0 SSH rule; restrict to your /32 IP or private CIDR.');
  }
  const [ip, prefixStr] = trimmed.split('/');
  const prefix = Number(prefixStr);
  if (prefix < 16 || prefix > 32) {
    throw new Error(`Refusing overly broad SSH CIDR "${trimmed}" (prefix must be /16 to /32).`);
  }
  for (const octet of ip.split('.').map(Number)) {
    if (octet < 0 || octet > 255) throw new Error(`Invalid IPv4 octet in "${trimmed}"`);
  }
  return trimmed;
}

export function renderUserData({
  idleMinutes = 45,
  repoUrl = DEFAULT_REPO_URL,
  branch = 'main',
  templatePath = USERDATA_TEMPLATE,
} = {}) {
  const raw = readFileSync(templatePath, 'utf8').replace(/\r\n/g, '\n');
  if (!/^[a-zA-Z0-9._:/@-]+$/.test(repoUrl)) {
    throw new Error(`Unsafe repoUrl: ${repoUrl}`);
  }
  if (!/^[a-zA-Z0-9._/-]+$/.test(branch)) {
    throw new Error(`Unsafe branch: ${branch}`);
  }
  return raw
    .replaceAll('__IDLE_MINUTES__', String(idleMinutes))
    .replaceAll('__REPO_URL__', repoUrl)
    .replaceAll('__REPO_BRANCH__', branch);
}

export function buildRunInstancesArgs({
  amiId,
  instanceType,
  keyName,
  sgId,
  volumeGb,
  name,
  spot,
  userDataBase64,
  region,
}) {
  const blockDevice = JSON.stringify([
    {
      DeviceName: '/dev/sda1',
      Ebs: {
        VolumeSize: volumeGb,
        VolumeType: 'gp3',
        Iops: 3000,
        Throughput: 250,
        DeleteOnTermination: true,
      },
    },
  ]);
  const tagSpec = `ResourceType=instance,Tags=[{Key=Name,Value=${name}},{Key=Project,Value=vitna-anchor},{Key=ManagedBy,Value=ec2-dev.mjs}]`;
  const cmd = [
    'ec2', 'run-instances',
    '--image-id', amiId,
    '--instance-type', instanceType,
    '--key-name', keyName,
    '--security-group-ids', sgId,
    '--block-device-mappings', blockDevice,
    '--instance-initiated-shutdown-behavior', 'stop',
    '--metadata-options', 'HttpTokens=required,HttpEndpoint=enabled',
    '--tag-specifications', tagSpec,
    '--user-data', userDataBase64,
    '--output', 'json',
  ];
  if (spot) {
    cmd.push('--instance-market-options', JSON.stringify({
      MarketType: 'spot',
      SpotOptions: { SpotInstanceType: 'persistent', InstanceInterruptionBehavior: 'stop' },
    }));
  }
  if (region) cmd.push('--region', region);
  return cmd;
}

function runAws(args, { region = null, allowFailure = false, parseJson = false } = {}) {
  const full = region && !args.includes('--region') ? [...args, '--region', region] : [...args];
  const res = spawnSync('aws', full, { encoding: 'utf8' });
  if (res.error) {
    if (res.error.code === 'ENOENT') {
      throw new Error('AWS CLI (`aws`) not found on PATH. Install AWS CLI v2 and run `aws configure`.');
    }
    throw res.error;
  }
  if (res.status !== 0 && !allowFailure) {
    throw new Error(`aws ${full.slice(0, 2).join(' ')} failed (${res.status}):\n${res.stderr || res.stdout}`);
  }
  if (parseJson && res.status === 0) {
    return JSON.parse(res.stdout || '{}');
  }
  return { status: res.status, stdout: (res.stdout || '').trim(), stderr: (res.stderr || '').trim() };
}

async function detectPublicCidr() {
  const resp = await fetch('https://checkip.amazonaws.com');
  if (!resp.ok) throw new Error(`Could not detect public IP (HTTP ${resp.status}). Pass --ssh-cidr <ip>/32.`);
  const ip = (await resp.text()).trim();
  return validateSshCidr(`${ip}/32`);
}

function findDevInstances(name, region) {
  const data = runAws(
    [
      'ec2', 'describe-instances',
      '--filters',
      `Name=tag:Name,Values=${name}`,
      'Name=instance-state-name,Values=pending,running,stopping,stopped',
      '--output', 'json',
    ],
    { region, parseJson: true },
  );
  const out = [];
  for (const r of data.Reservations || []) {
    for (const inst of r.Instances || []) {
      out.push({
        id: inst.InstanceId,
        type: inst.InstanceType,
        state: inst.State?.Name || 'unknown',
        publicIp: inst.PublicIpAddress || null,
        az: inst.Placement?.AvailabilityZone || null,
        keyName: inst.KeyName || null,
        launchTime: inst.LaunchTime || null,
        sgId: inst.SecurityGroups?.[0]?.GroupId || null,
        spotRequestId: inst.SpotInstanceRequestId || null,
      });
    }
  }
  return out;
}

function ensureSecurityGroup(sgName, cidr, region) {
  const existing = runAws(
    ['ec2', 'describe-security-groups', '--filters', `Name=group-name,Values=${sgName}`, '--output', 'json'],
    { region, parseJson: true },
  );
  let sgId = existing.SecurityGroups?.[0]?.GroupId;
  if (!sgId) {
    const created = runAws(
      [
        'ec2', 'create-security-group',
        '--group-name', sgName,
        '--description', 'SSH access for vitna-anchor EC2 GPU dev box',
        '--output', 'json',
      ],
      { region, parseJson: true },
    );
    sgId = created.GroupId;
    console.log(`Created security group ${sgName} (${sgId})`);
  }
  const auth = runAws(
    [
      'ec2', 'authorize-security-group-ingress',
      '--group-id', sgId,
      '--protocol', 'tcp',
      '--port', '22',
      '--cidr', cidr,
    ],
    { region, allowFailure: true },
  );
  if (auth.status !== 0 && !auth.stderr.includes('InvalidPermission.Duplicate')) {
    throw new Error(`Failed to authorize SSH ingress (${cidr}) on ${sgId}: ${auth.stderr}`);
  }
  return sgId;
}

function resolveKeyFile(keyName, explicitFile) {
  if (explicitFile) return resolve(explicitFile);
  if (!keyName) return null;
  for (const candidate of [
    join(homedir(), '.ssh', `${keyName}.pem`),
    join(homedir(), '.ssh', keyName),
  ]) {
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

function printHelp() {
  console.log(`vitna-anchor EC2 GPU dev-box manager

Usage:
  node scripts/ec2-dev.mjs quotas [--region <region>]
  node scripts/ec2-dev.mjs up --key-name <key> [--profile l4|l4-64|multi-l4|multi-a10g|t4] [--spot] [--volume-gb 150] [--idle-minutes 45] [--dry-run]
  node scripts/ec2-dev.mjs status [--region <region>]
  node scripts/ec2-dev.mjs start [--region <region>]
  node scripts/ec2-dev.mjs stop [--region <region>]
  node scripts/ec2-dev.mjs ssh [--key-file <pem>] [--port 8765] [--no-tunnel] [-- <remote cmd>]
  node scripts/ec2-dev.mjs terminate --yes [--region <region>]

Profiles:`);
  for (const [k, v] of Object.entries(PROFILES)) {
    console.log(`  ${k.padEnd(11)} ${v.instanceType.padEnd(12)} ${v.gpus} | ${v.ramGb} GB RAM`);
    console.log(`              ${v.summary}`);
  }
}

async function cmdQuotas(opts) {
  const codes = [
    ['L-DB2E81BA', 'All G and VT On-Demand vCPUs'],
    ['L-3819A6DF', 'All G and VT Spot vCPUs'],
  ];
  for (const [code, label] of codes) {
    const res = runAws(
      ['service-quotas', 'get-service-quota', '--service-code', 'ec2', '--quota-code', code, '--output', 'json'],
      { region: opts.region, parseJson: true },
    );
    const val = res.Quota?.Value ?? 'unknown';
    console.log(`${label} (${code}): ${val} vCPUs`);
  }
  console.log('\nReference vCPUs needed: l4 (g6.2xlarge) = 8 | l4-64 (g6.4xlarge) = 16 | multi-l4/multi-a10g (*.12xlarge) = 48');
}

async function cmdStatus(opts) {
  const list = findDevInstances(opts.name, opts.region);
  if (list.length === 0) {
    console.log(`No active or stopped EC2 instances tagged Name=${opts.name}.`);
    return;
  }
  for (const i of list) {
    console.log(`${i.id}  state=${i.state}  type=${i.type}  ip=${i.publicIp || '-'}  az=${i.az || '-'}  key=${i.keyName || '-'}`);
  }
}

async function cmdUp(opts) {
  if (!opts.keyName && !opts.dryRun) {
    throw new Error('Pass --key-name <ec2-key-pair-name> (or set VITNA_EC2_KEY_NAME).');
  }
  const userData = renderUserData({
    idleMinutes: opts.idleMinutes,
    repoUrl: opts.repoUrl,
    branch: opts.branch,
  });
  const userDataB64 = Buffer.from(userData, 'utf8').toString('base64');

  if (opts.dryRun) {
    const cidr = opts.sshCidr ? validateSshCidr(opts.sshCidr) : '203.0.113.10/32';
    const cmd = buildRunInstancesArgs({
      amiId: opts.amiId || '<resolved-from-ssm-dlami>',
      instanceType: opts.instanceType,
      keyName: opts.keyName || '<key-name>',
      sgId: '<sg-id>',
      volumeGb: opts.volumeGb,
      name: opts.name,
      spot: opts.spot,
      userDataBase64: '<base64-cloud-init>',
      region: opts.region,
    });
    console.log('Dry-run plan:');
    console.log(`  Instance:     ${opts.instanceType} (profile=${opts.profile}, spot=${opts.spot})`);
    console.log(`  Root EBS:     ${opts.volumeGb} GB gp3`);
    console.log(`  SSH CIDR:     ${cidr}`);
    console.log(`  Idle stop:    ${opts.idleMinutes} minutes`);
    console.log(`  DLAMI SSM:    ${DLAMI_SSM_PARAM}`);
    console.log(`  AWS command:  aws ${cmd.join(' ')}`);
    return;
  }

  const existing = findDevInstances(opts.name, opts.region);
  if (existing.length > 0) {
    const first = existing[0];
    throw new Error(
      `Instance ${first.id} (${first.type}, state=${first.state}) already exists with Name=${opts.name}. Use 'start', 'ssh', or 'terminate --yes' first.`,
    );
  }

  const cidr = opts.sshCidr ? validateSshCidr(opts.sshCidr) : await detectPublicCidr();
  const amiId =
    opts.amiId ||
    runAws(
      ['ssm', 'get-parameter', '--name', DLAMI_SSM_PARAM, '--query', 'Parameter.Value', '--output', 'text'],
      { region: opts.region },
    ).stdout;
  if (!amiId.startsWith('ami-')) {
    throw new Error(`Failed to resolve DLAMI id from ${DLAMI_SSM_PARAM}: got "${amiId}"`);
  }

  const sgId = ensureSecurityGroup(opts.sgName, cidr, opts.region);
  const runArgs = buildRunInstancesArgs({
    amiId,
    instanceType: opts.instanceType,
    keyName: opts.keyName,
    sgId,
    volumeGb: opts.volumeGb,
    name: opts.name,
    spot: opts.spot,
    userDataBase64: userDataB64,
    region: opts.region,
  });

  console.log(`Launching ${opts.instanceType} (${amiId}, ${opts.volumeGb} GB gp3, idle auto-stop=${opts.idleMinutes}m, ssh=${cidr})...`);
  const launched = runAws(runArgs, { region: opts.region, parseJson: true });
  const id = launched.Instances?.[0]?.InstanceId;
  if (!id) throw new Error('EC2 did not return an InstanceId.');
  console.log(`Launched ${id}. Waiting for running state...`);
  runAws(['ec2', 'wait', 'instance-running', '--instance-ids', id], { region: opts.region });
  const info = findDevInstances(opts.name, opts.region).find((x) => x.id === id);
  console.log(`Ready: ${id} at ${info?.publicIp || '(no public ip)'}`);
  console.log('Bootstrap logs on the box: tail -f /var/log/vitna-anchor-init.log');
  console.log('Connect: node scripts/ec2-dev.mjs ssh');
}

async function cmdStart(opts) {
  const list = findDevInstances(opts.name, opts.region);
  if (list.length === 0) throw new Error(`No instance found with Name=${opts.name}. Run 'up' first.`);
  const inst = list[0];
  const cidr = opts.sshCidr ? validateSshCidr(opts.sshCidr) : await detectPublicCidr();
  ensureSecurityGroup(opts.sgName, cidr, opts.region);
  if (inst.state === 'running') {
    console.log(`${inst.id} is already running at ${inst.publicIp}.`);
    return;
  }
  console.log(`Starting ${inst.id} (${inst.type})...`);
  runAws(['ec2', 'start-instances', '--instance-ids', inst.id], { region: opts.region });
  runAws(['ec2', 'wait', 'instance-running', '--instance-ids', inst.id], { region: opts.region });
  const refreshed = findDevInstances(opts.name, opts.region).find((x) => x.id === inst.id);
  console.log(`Running: ${inst.id} at ${refreshed?.publicIp || '(no public ip)'} (SSH allowed from ${cidr})`);
}

async function cmdStop(opts) {
  const list = findDevInstances(opts.name, opts.region);
  const running = list.filter((i) => i.state === 'running' || i.state === 'pending');
  if (running.length === 0) {
    console.log(`No running instances tagged Name=${opts.name}.`);
    return;
  }
  const ids = running.map((i) => i.id);
  console.log(`Stopping ${ids.join(', ')}...`);
  runAws(['ec2', 'stop-instances', '--instance-ids', ...ids], { region: opts.region });
  runAws(['ec2', 'wait', 'instance-stopped', '--instance-ids', ...ids], { region: opts.region });
  console.log('Stopped. Compute billing halted (EBS storage persists).');
}

async function cmdTerminate(opts) {
  if (!opts.yes) {
    throw new Error('Refusing to terminate without --yes.');
  }
  const list = findDevInstances(opts.name, opts.region);
  if (list.length === 0) {
    console.log(`No instances tagged Name=${opts.name} to terminate.`);
    return;
  }
  const spotReqIds = list.map((i) => i.spotRequestId).filter(Boolean);
  if (spotReqIds.length > 0) {
    console.log(`Cancelling persistent Spot request(s) ${spotReqIds.join(', ')}...`);
    runAws(['ec2', 'cancel-spot-instance-requests', '--spot-instance-request-ids', ...spotReqIds], { region: opts.region });
  }
  const ids = list.map((i) => i.id);
  console.log(`Terminating ${ids.join(', ')}...`);
  runAws(['ec2', 'terminate-instances', '--instance-ids', ...ids], { region: opts.region });
  runAws(['ec2', 'wait', 'instance-terminated', '--instance-ids', ...ids], { region: opts.region });
  console.log('Terminated.');
}

async function cmdSsh(opts) {
  const list = findDevInstances(opts.name, opts.region);
  const running = list.find((i) => i.state === 'running');
  if (!running) {
    throw new Error(`No running instance tagged Name=${opts.name}. Run 'start' or 'up' first.`);
  }
  if (!running.publicIp) {
    throw new Error(`Instance ${running.id} has no public IP.`);
  }
  const sshArgs = ['-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30'];
  const keyFile = resolveKeyFile(opts.keyName || running.keyName, opts.keyFile);
  if (keyFile) sshArgs.push('-i', keyFile);
  if (!opts.noTunnel && opts.extra.length === 0) {
    sshArgs.push('-L', `${opts.port}:127.0.0.1:${opts.port}`);
  }
  sshArgs.push(`ubuntu@${running.publicIp}`, ...opts.extra);
  const res = spawnSync('ssh', sshArgs, { stdio: 'inherit' });
  process.exit(res.status ?? 0);
}

async function main() {
  const { command, opts } = parseArgs(process.argv.slice(2));
  switch (command) {
    case 'help': printHelp(); return;
    case 'quotas': await cmdQuotas(opts); return;
    case 'status': await cmdStatus(opts); return;
    case 'up': await cmdUp(opts); return;
    case 'start': await cmdStart(opts); return;
    case 'stop': await cmdStop(opts); return;
    case 'ssh': await cmdSsh(opts); return;
    case 'terminate': await cmdTerminate(opts); return;
    default:
      throw new Error(`Unknown command "${command}". Run with --help.`);
  }
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(`ec2-dev: ${err.message}`);
    process.exit(1);
  });
}
