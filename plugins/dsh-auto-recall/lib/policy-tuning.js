import policy from './_contracts/policy.json' with { type: 'json' };

const { time, recall } = policy;
export const TIME_POLICY = Object.freeze({ ...time });
export const RECALL_POLICY = Object.freeze({ ...recall });
