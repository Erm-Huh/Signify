/** Rolling latency / rate statistics shared by the workers and the page. */
export function percentile(values: readonly number[], p: number): number | null {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const i = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return Math.round(s[i]! * 10) / 10;
}

export const summary = (values: readonly number[]) => ({ p50: percentile(values, 50), p95: percentile(values, 95), n: values.length });

export class RateMeter {
  private times: number[] = [];
  constructor(private readonly windowS = 2) {}
  tick(t: number): void {
    this.times.push(t);
    while (this.times.length && t - this.times[0]! > this.windowS) this.times.shift();
  }
  rate(now: number): number {
    const recent = this.times.filter((x) => now - x <= this.windowS);
    return recent.length > 1 ? Math.round(((recent.length - 1) / (recent.at(-1)! - recent[0]!)) * 10) / 10 : 0;
  }
}

export function heapMb(): number | null {
  const m = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory; // Chrome only
  return m ? Math.round(m.usedJSHeapSize / 1048576) : null;
}
