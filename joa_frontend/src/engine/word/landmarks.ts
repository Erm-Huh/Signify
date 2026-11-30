/**
 * Layout of one MediaPipe Holistic frame in the Kaggle `asl-signs` order.
 * Port of water_backend/app/gesturesign/landmarks.py (GestureSign, MIT). Do not edit the
 * numbers: the word model was trained on exactly this layout.
 *
 * 543 points: 468 face mesh, 21 left hand, 33 pose, 21 right hand. x by image width,
 * y by image height, NaN when a part was not detected.
 */
export const N_FACE = 468;
export const N_HAND = 21;
export const N_POSE = 33;
export const N_POINTS = N_FACE + N_HAND + N_POSE + N_HAND; // 543
/** Values per point stored in a frame (x, y, z). */
export const DIMS = 3;
export const FRAME_SIZE = N_POINTS * DIMS;

export const FACE_START = 0;
export const LEFT_HAND_START = N_FACE;
export const POSE_START = LEFT_HAND_START + N_HAND;
export const RIGHT_HAND_START = POSE_START + N_POSE;

export const POSE_UPPER = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16] as const;
export const POSE_UPPER_MIRROR = [0, 5, 2, 8, 7, 12, 11, 14, 13, 16, 15] as const;
export const POSE_LEFT_SHOULDER = 11;
export const POSE_RIGHT_SHOULDER = 12;
export const POSE_LEFT_WRIST = 15;
export const POSE_RIGHT_WRIST = 16;

export const LIP_RUNS: readonly (readonly number[])[] = [
  [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
  [185, 40, 39, 37, 0, 267, 269, 270, 409],
  [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
  [191, 80, 81, 82, 13, 312, 311, 310, 415],
];
export const LIPS: readonly number[] = LIP_RUNS.flat();
export const LIPS_MIRROR: readonly number[] = LIP_RUNS.flatMap((run) => [...run].reverse());

export const HAND_WRIST = 0;
export const HAND_MIDDLE_MCP = 9;

export const leftHand = (i: number): number => LEFT_HAND_START + i;
export const rightHand = (i: number): number => RIGHT_HAND_START + i;
export const pose = (i: number): number => POSE_START + i;

/** A [T, 543, 3] float32 landmark sequence, row-major, NaN where missing. */
export interface Frames {
  T: number;
  data: Float32Array;
}

export function emptyFrame(): Float32Array {
  return new Float32Array(FRAME_SIZE).fill(NaN);
}

export function stackFrames(frames: readonly Float32Array[]): Frames {
  const data = new Float32Array(frames.length * FRAME_SIZE);
  frames.forEach((f, t) => data.set(f, t * FRAME_SIZE));
  return { T: frames.length, data };
}

/** Index of coordinate `c` of point `p` in frame `t`. */
export const at = (t: number, p: number, c: number): number => (t * N_POINTS + p) * DIMS + c;
