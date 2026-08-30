import type { Settings } from './settings';
import { DEFAULTS } from './settings';

interface Props {
  value: Settings;
  onChange: (next: Settings) => void;
  disabled: boolean;
}

interface SliderProps {
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  value: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
  disabled: boolean;
}

function Slider({ label, hint, min, max, step, value, format, onChange, disabled }: SliderProps) {
  return (
    <label className="control">
      <span className="control-head">
        <span className="control-label">{label}</span>
        <output className="control-value">{format(value)}</output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.currentTarget.value))}
      />
      <span className="control-hint">{hint}</span>
    </label>
  );
}

function Toggle({ label, hint, checked, onChange, disabled }: {
  label: string; hint: string; checked: boolean; disabled: boolean; onChange: (v: boolean) => void;
}) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.currentTarget.checked)} />
      <span>
        <span className="control-label">{label}</span>
        <span className="control-hint">{hint}</span>
      </span>
    </label>
  );
}

export function Controls({ value, onChange, disabled }: Props) {
  const set = <K extends keyof Settings>(key: K, v: Settings[K]) => onChange({ ...value, [key]: v });
  const dirty = (Object.keys(DEFAULTS) as Array<keyof Settings>).some((k) => value[k] !== DEFAULTS[k]);

  return (
    <aside className="controls">
      <div className="controls-head">
        <h2>Dials</h2>
        <button type="button" className="link" disabled={disabled || !dirty} onClick={() => onChange(DEFAULTS)}>
          reset
        </button>
      </div>

      <Slider
        label="Looseness"
        hint="Phone-edit cost allowed per phone. Low is near-homophones; high wanders."
        min={0.1} max={1} step={0.02}
        value={value.maxCostPerPhone}
        format={(v) => v.toFixed(2)}
        onChange={(v) => set('maxCostPerPhone', v)}
        disabled={disabled}
      />

      <Slider
        label="Results"
        hint="How many ranked phrases to show."
        min={5} max={100} step={5}
        value={value.limit}
        format={(v) => String(v)}
        onChange={(v) => set('limit', v)}
        disabled={disabled}
      />

      <Slider
        label="Minimum word frequency"
        hint="Drop results containing a word rarer than this (log₁₀ count). 0 keeps everything."
        min={0} max={7} step={0.5}
        value={value.minLogFreq}
        format={(v) => (v === 0 ? 'off' : v.toFixed(1))}
        onChange={(v) => set('minLogFreq', v)}
        disabled={disabled}
      />

      <Toggle
        label="Match stress"
        hint="Output has to carry stress on the same syllables."
        checked={value.requireStressMatch}
        onChange={(v) => set('requireStressMatch', v)}
        disabled={disabled}
      />
      <Toggle
        label="Match syllable count"
        hint="Same number of syllables as the input."
        checked={value.requireSyllableMatch}
        onChange={(v) => set('requireSyllableMatch', v)}
        disabled={disabled}
      />
      <Toggle
        label="Forbid input words"
        hint="No result may reuse a word from the input."
        checked={value.forbidInputWords}
        onChange={(v) => set('forbidInputWords', v)}
        disabled={disabled}
      />
      <Toggle
        label="Hide the input itself"
        hint="The input is always the cheapest path; this drops it."
        checked={value.excludeInput}
        onChange={(v) => set('excludeInput', v)}
        disabled={disabled}
      />

      <details className="advanced">
        <summary>Search depth</summary>
        <Slider
          label="Paths searched"
          hint="Filters cut from these, so raise it when the strict toggles empty the list. Costs latency, not quality."
          min={25} max={2000} step={25}
          value={value.k}
          format={(v) => String(v)}
          onChange={(v) => set('k', v)}
          disabled={disabled}
        />
      </details>
    </aside>
  );
}
