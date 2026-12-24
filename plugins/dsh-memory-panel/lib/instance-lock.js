import { acquireInstanceLock } from './_shared/instance-lock.js';

export function acquirePanelInstanceLock(pluginName, targetDir, rawConfig = {}) {
  // Panel "enabled" controls cloud calls. The worker still needs a reservation.
  const { instanceLockDir, lockDir, diagDir, mode, _lockPidOverride } = rawConfig ?? {};
  return acquireInstanceLock({ pluginName, targetDir, instanceLockDir, lockDir, diagDir, mode, _lockPidOverride });
}
