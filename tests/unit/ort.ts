import * as ort from 'onnxruntime-web';
import { readFileSync } from 'node:fs';
import { ROOT, readJson } from './helpers';
import { SignRecognizer, type ModelMeta } from '../../joa_frontend/src/engine/word/model';
import { wordLogitsFn } from '../../joa_frontend/src/engine/word/ort-session';

ort.env.wasm.numThreads = 1;
export { ort };

export const MODELS = ROOT + 'water_backend/models/';

export async function loadWordRecognizer(): Promise<SignRecognizer> {
  const meta = readJson<ModelMeta>(MODELS + 'model-meta.json');
  const session = await ort.InferenceSession.create(readFileSync(MODELS + 'model.onnx'), { executionProviders: ['wasm'] });
  return new SignRecognizer(meta, readJson(MODELS + 'labels.json'), await wordLogitsFn(ort, session, meta.featureDim));
}

import { AlphabetModel, alphabetLogitsFn } from '../../joa_frontend/src/engine/alphabet/model';

export async function loadAlphabetModel(): Promise<AlphabetModel> {
  const session = await ort.InferenceSession.create(readFileSync(MODELS + 'alphabet/asl_cnn_model.onnx'), { executionProviders: ['wasm'] });
  const names = AlphabetModel.parseClassNames(readFileSync(MODELS + 'alphabet/class_names.txt', 'utf8'));
  return new AlphabetModel(names, await alphabetLogitsFn(ort, session));
}
