type OverlayId = string | symbol;
type Entry = { id: OverlayId; onEscape: () => void };
const stacks = new WeakMap<Document, Entry[]>();

export function isComposing(event: Pick<KeyboardEvent, 'isComposing' | 'keyCode'>) {
  return event.isComposing || event.keyCode === 229;
}

export function restoreFocus(target: Element | null) {
  if (!target?.isConnected || target === target.ownerDocument.body) return;
  if ('focus' in target && typeof target.focus === 'function') target.focus({ preventScroll: true });
}

function handleKey(event: KeyboardEvent) {
  if (event.key !== 'Escape' || event.defaultPrevented) return;
  const top = stacks.get(event.currentTarget as Document)?.at(-1);
  if (!top) return;
  // Cancel the browser's native dialog dismissal even for a held Escape.
  event.preventDefault();
  event.stopPropagation();
  if (!isComposing(event) && !event.repeat) top.onEscape();
}

export function isTopOverlay(id: OverlayId, doc = globalThis.document) {
  return stacks.get(doc)?.at(-1)?.id === id;
}

export function pushOverlay(id: OverlayId, onEscape: () => void, doc = globalThis.document) {
  if (!doc) return () => {};
  let stack = stacks.get(doc);
  if (!stack) {
    stack = [];
    stacks.set(doc, stack);
    doc.addEventListener('keydown', handleKey, true);
  }
  const entry = { id, onEscape };
  stack.push(entry);
  return () => {
    const index = stack.indexOf(entry);
    if (index < 0) return;
    stack.splice(index, 1);
    if (!stack.length) {
      doc.removeEventListener('keydown', handleKey, true);
      stacks.delete(doc);
    }
  };
}
