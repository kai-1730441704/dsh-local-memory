import policy from './_contracts/policy.json' with { type: 'json' };

export const CONTINUITY_POLICY = Object.freeze({ ...policy.continuity });
