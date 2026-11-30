/** onnxruntime-web adapters for the two models (works in a worker and in Node). */
import type * as OrtNS from 'onnxruntime-web';
import type { LogitsFn } from './model';

export async function wordLogitsFn(ort: typeof OrtNS, session: OrtNS.InferenceSession, featureDim: number): Promise<LogitsFn> {
  const input = session.inputNames[0]!;
  return async (features, T) => {
    const x = new ort.Tensor('float32', features, [1, T, featureDim]);
    const out = await session.run({ [input]: x }, ['logits']);
    const logits = out['logits']!;
    const data = (logits.data as Float32Array).slice();
    x.dispose?.();
    logits.dispose?.();
    return data;
  };
}
