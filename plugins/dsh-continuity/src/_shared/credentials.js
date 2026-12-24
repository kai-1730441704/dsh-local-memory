import rules from '../_contracts/credentials.json' with { type: 'json' };

const { placeholder, example, prefix, bearer, end } = rules;
const tag = placeholder + '(?![a-z0-9_+/-])';
const docs = '(?:' + placeholder + '|' + example + ')';
const quote = '["\\x27]?';
const complete = quote + docs + quote + end;
const count = quote + '[0-9]{1,5}' + quote + end;
// Remove one complete example at a time. A suffix or another assignment is still evidence.
const examples = new RegExp([
  '(?:' + prefix + '|' + rules.tokenLabel + '|' + bearer + ')' + complete,
  '(?!' + rules.sensitivePrefix + ')(?:' + prefix + '|' + rules.tokenLabel + ')' + count,
  '(?:' + bearer + ')?' + tag,
].join('|'), 'giu');
const credential = new RegExp([
  ...Object.values(rules.patterns),
  prefix + quote + '[^\\s"\\x27]',
  bearer + '(?:<[^>\\r\\n]+>|[a-z0-9._~+/-]+={0,2})',
].join('|'), 'iu');
const privateKeyword = new RegExp(rules.privatePatterns.join('|'), 'iu');

function normalize(value) {
  const text = value && typeof value === 'object' ? JSON.stringify(value) : String(value ?? '');
  let cleaned = '';
  for (const ch of text.normalize('NFKC')) {
    const code = ch.codePointAt(0);
    if ((code < 32 && code !== 9 && code !== 10 && code !== 13) || /\p{Cf}/u.test(ch)) continue;
    cleaned += ch;
  }
  return cleaned.replaceAll('\\"', '"');
}

export function documentationText(text) {
  return normalize(text).replace(examples, ' ');
}

export function containsCredential(...values) {
  return values.some(value => credential.test(documentationText(value)));
}

export const hasCredential = containsCredential;

export function matchesPrivateKeyword(value, keywords = []) {
  const text = documentationText(value);
  return credential.test(text) || privateKeyword.test(text)
    || keywords.some(word => word && normalize(value).toLowerCase().includes(word.toLowerCase()));
}
