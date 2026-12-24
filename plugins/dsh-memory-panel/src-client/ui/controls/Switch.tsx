import type { ComponentPropsWithoutRef } from 'react';

export type SwitchProps = Omit<ComponentPropsWithoutRef<'button'>, 'onChange'> & {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
};

export function Switch({ checked, disabled, onCheckedChange, onClick, ...props }: SwitchProps) {
  // A native button supplies Enter, Space and pointer activation through the same click.
  return (
    <button {...props} type="button" role="switch" aria-checked={checked} disabled={disabled}
      onClick={event => {
        onClick?.(event);
        if (!event.defaultPrevented && !disabled) onCheckedChange(!checked);
      }}
    />
  );
}
