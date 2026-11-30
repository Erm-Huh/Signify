/** Small NumPy-compatible reductions (summation order matters for threshold comparisons). */
const f = Math.fround;

/** numpy pairwise_sum (float64 add.reduce on a contiguous array). */
export function pairwiseSum(a: ArrayLike<number>, lo = 0, n = a.length - lo, f32 = false): number {
  const add = f32 ? (x: number, y: number) => f(x + y) : (x: number, y: number) => x + y;
  if (n < 8) {
    let res = f32 ? f(-0.0) : -0.0;
    for (let i = 0; i < n; i++) res = add(res, a[lo + i]!);
    return res;
  }
  if (n <= 128) {
    const r = new Array<number>(8);
    for (let k = 0; k < 8; k++) r[k] = a[lo + k]!;
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] = add(r[k]!, a[lo + i + k]!);
    let res = add(add(add(r[0]!, r[1]!), add(r[2]!, r[3]!)), add(add(r[4]!, r[5]!), add(r[6]!, r[7]!)));
    for (; i < n; i++) res = add(res, a[lo + i]!);
    return res;
  }
  let n2 = n >> 1;
  n2 -= n2 % 8;
  return add(pairwiseSum(a, lo, n2, f32), pairwiseSum(a, lo + n2, n - n2, f32));
}
