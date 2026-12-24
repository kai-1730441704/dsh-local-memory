import { useId, useLayoutEffect, useRef, type ComponentPropsWithoutRef } from 'react';
import { isTopOverlay, pushOverlay, restoreFocus } from '../overlay-stack';
import type { Scheme } from '../theme';

type AccessibleName = { 'aria-label': string } | { 'aria-labelledby': string };
export type DialogProps = Omit<ComponentPropsWithoutRef<'dialog'>, 'onClose' | 'onCancel'> & AccessibleName & {
  open: boolean;
  onClose: () => void;
  scheme?: Scheme;
};

export function Dialog({ open, onClose, scheme, children, className, onClick, ...props }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const close = useRef(onClose);
  const id = useId();
  useLayoutEffect(() => { close.current = onClose; });

  useLayoutEffect(() => {
    const el = ref.current;
    if (!open || !el) return;
    const doc = el.ownerDocument;
    const trigger = doc.activeElement;
    const remove = pushOverlay(id, () => close.current(), doc);
    try {
      el.showModal?.();
    } catch {
      // Partial implementations can expose the method without supporting modal display.
    }
    if (!el.open) {
      // jsdom and browsers without a native modal implementation.
      el.open = true;
      el.tabIndex = -1;
      const first = el.querySelector<HTMLElement>(
        '[autofocus], button:enabled, a[href], input:enabled, select:enabled, textarea:enabled, [tabindex="0"]',
      );
      (first ?? el).focus();
    }
    return () => {
      remove();
      if (el.open) {
        if (el.close) el.close();
        else el.open = false;
      }
      restoreFocus(trigger);
    };
  }, [open, id]);

  if (!open) return null;
  return (
    <dialog
      {...props}
      ref={ref}
      role="dialog"
      aria-modal="true"
      className={['dsh-scope', 'dsh-dialog', className].filter(Boolean).join(' ')}
      data-dsh-theme={scheme}
      onCancel={event => {
        if (event.target !== event.currentTarget) return;
        event.preventDefault();
        if (isTopOverlay(id, event.currentTarget.ownerDocument)) onClose();
      }}
      onClose={event => {
        // A queued close from a previous native open can arrive after a StrictMode remount.
        const el = event.currentTarget;
        if (event.target === el && (!el.open || !event.nativeEvent.isTrusted)) onClose();
      }}
      onClick={event => {
        onClick?.(event);
        const el = event.currentTarget;
        if (event.defaultPrevented || event.target !== el || !isTopOverlay(id, el.ownerDocument)) return;
        const { left, top, right, bottom } = el.getBoundingClientRect();
        if (event.clientX < left || event.clientX >= right || event.clientY < top || event.clientY >= bottom) {
          onClose();
        }
      }}
    >
      {children}
    </dialog>
  );
}
