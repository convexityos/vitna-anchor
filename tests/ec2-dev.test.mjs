import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DLAMI_SSM_PARAM,
  PROFILES,
  buildRunInstancesArgs,
  parseArgs,
  renderUserData,
  validateSshCidr,
} from '../scripts/ec2-dev.mjs';

test('parseArgs resolves profiles, overrides, and rejects invalid bounds', () => {
  const def = parseArgs(['up', '--key-name', 'mykey']);
  assert.equal(def.command, 'up');
  assert.equal(def.opts.instanceType, PROFILES.l4.instanceType);
  assert.equal(def.opts.volumeGb, 150);
  assert.equal(def.opts.idleMinutes, 45);

  const multi = parseArgs(['up', '--profile', 'multi-l4', '--spot', '--volume-gb', '300', '--idle-minutes', '60']);
  assert.equal(multi.opts.instanceType, 'g6.12xlarge');
  assert.equal(multi.opts.spot, true);
  assert.equal(multi.opts.volumeGb, 300);
  assert.equal(multi.opts.idleMinutes, 60);

  assert.throws(() => parseArgs(['up', '--profile', 'nonexistent']), /Unknown --profile/);
  assert.throws(() => parseArgs(['up', '--volume-gb', '10']), /--volume-gb/);
  assert.throws(() => parseArgs(['up', '--idle-minutes', '-5']), /--idle-minutes/);
});

test('validateSshCidr accepts /32 and rejects 0.0.0.0/0 or overly broad ranges', () => {
  assert.equal(validateSshCidr('203.0.113.42/32'), '203.0.113.42/32');
  assert.equal(validateSshCidr('10.0.1.0/24'), '10.0.1.0/24');
  assert.throws(() => validateSshCidr('0.0.0.0/0'), /Refusing 0\.0\.0\.0\/0/);
  assert.throws(() => validateSshCidr('10.0.0.0/8'), /overly broad/);
  assert.throws(() => validateSshCidr('999.1.1.1/32'), /Invalid IPv4 octet/);
});

test('renderUserData substitutes idle timeout and repo metadata cleanly without CRLF', () => {
  const script = renderUserData({
    idleMinutes: 30,
    repoUrl: 'https://github.com/convexityos/vitna-anchor.git',
    branch: 'feat/multi-gpu',
  });
  assert.ok(!script.includes('\r'), 'cloud-init userdata must use LF line endings');
  assert.ok(script.includes('IDLE_MINUTES="30"'));
  assert.ok(script.includes('REPO_BRANCH="feat/multi-gpu"'));
  assert.ok(script.includes('vitna-idle-stop.timer'));
  assert.ok(!script.includes('__IDLE_MINUTES__'));
});

test('buildRunInstancesArgs enforces IMDSv2, stop-on-shutdown, gp3 EBS, and optional spot', () => {
  assert.match(DLAMI_SSM_PARAM, /ubuntu-24\.04/);
  const onDemand = buildRunInstancesArgs({
    amiId: 'ami-0123456789abcdef0',
    instanceType: 'g6.2xlarge',
    keyName: 'devkey',
    sgId: 'sg-12345',
    volumeGb: 150,
    name: 'vitna-anchor-dev',
    spot: false,
    userDataBase64: 'YWJj',
    region: 'us-east-1',
  });
  assert.ok(onDemand.includes('--instance-initiated-shutdown-behavior'));
  assert.ok(onDemand.includes('stop'));
  assert.ok(onDemand.includes('HttpTokens=required,HttpEndpoint=enabled'));
  assert.ok(!onDemand.includes('--instance-market-options'));

  const spotArgs = buildRunInstancesArgs({
    amiId: 'ami-0123456789abcdef0',
    instanceType: 'g6.12xlarge',
    keyName: 'devkey',
    sgId: 'sg-12345',
    volumeGb: 250,
    name: 'vitna-anchor-dev',
    spot: true,
    userDataBase64: 'YWJj',
    region: 'us-east-1',
  });
  assert.ok(spotArgs.includes('--instance-market-options'));
  const spotOpt = JSON.parse(spotArgs[spotArgs.indexOf('--instance-market-options') + 1]);
  assert.equal(spotOpt.SpotOptions.SpotInstanceType, 'persistent');
  assert.equal(spotOpt.SpotOptions.InstanceInterruptionBehavior, 'stop');
});
