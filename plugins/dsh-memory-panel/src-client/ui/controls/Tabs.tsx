import { createContext, useContext, useId, useState, type ComponentPropsWithoutRef, type ReactNode } from 'react';
import { isComposing } from '../overlay-stack';

type Selection = { id: string; value: string; select: (value: string) => void };
const TabsContext = createContext<Selection | null>(null);

function useTabs() {
  const tabs = useContext(TabsContext);
  if (!tabs) throw new Error('Tab controls require a TabsRoot');
  return tabs;
}

export type TabsRootProps = {
  children: ReactNode;
  onValueChange?: (value: string) => void;
} & ({ value: string; defaultValue?: never } | { value?: never; defaultValue: string });

export function TabsRoot({ children, value, defaultValue, onValueChange }: TabsRootProps) {
  const id = useId();
  const [local, setLocal] = useState(defaultValue ?? value);
  const current = value ?? local;
  function select(next: string) {
    if (next === current) return;
    if (value === undefined) setLocal(next);
    onValueChange?.(next);
  }
  return <TabsContext.Provider value={{ id, value: current, select }}>{children}</TabsContext.Provider>;
}

export function TabList({ onKeyDown, ...props }: ComponentPropsWithoutRef<'div'>) {
  const { select } = useTabs();
  return (
    <div {...props} role="tablist" onKeyDown={event => {
      onKeyDown?.(event);
      if (event.defaultPrevented || isComposing(event.nativeEvent) || event.altKey || event.ctrlKey || event.metaKey) return;
      const list = event.currentTarget;
      const tabs = Array.from(list.querySelectorAll<HTMLButtonElement>('button[role="tab"]:enabled'))
        .filter(tab => tab.closest('[role="tablist"]') === list);
      const index = tabs.indexOf(event.target as HTMLButtonElement);
      if (index < 0) return;
      const vertical = props['aria-orientation'] === 'vertical';
      let next: number;
      switch (event.key) {
        case vertical ? 'ArrowDown' : 'ArrowRight': next = (index + 1) % tabs.length; break;
        case vertical ? 'ArrowUp' : 'ArrowLeft': next = (index + tabs.length - 1) % tabs.length; break;
        case 'Home': next = 0; break;
        case 'End': next = tabs.length - 1; break;
        default: return;
      }
      event.preventDefault();
      tabs[next].focus();
      select(tabs[next].value);
    }} />
  );
}

type TabProps = Omit<ComponentPropsWithoutRef<'button'>, 'value'> & { value: string };

export function Tab({ value, onClick, ...props }: TabProps) {
  const tabs = useTabs();
  const selected = tabs.value === value;
  const key = tabs.id + '-' + encodeURIComponent(value);
  return (
    <button {...props} type="button" role="tab" value={value} id={key + '-tab'}
      aria-selected={selected} aria-controls={key + '-panel'} tabIndex={selected ? 0 : -1}
      onClick={event => {
        onClick?.(event);
        if (!event.defaultPrevented) tabs.select(value);
      }}
    />
  );
}

export function TabPanel({ value, ...props }: ComponentPropsWithoutRef<'div'> & { value: string }) {
  const tabs = useTabs();
  const key = tabs.id + '-' + encodeURIComponent(value);
  return (
    <div {...props} role="tabpanel" id={key + '-panel'} aria-labelledby={key + '-tab'}
      hidden={tabs.value !== value} tabIndex={0} />
  );
}
