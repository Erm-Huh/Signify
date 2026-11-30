/**
 * The subset of OpenCV 4.11 imgproc/src/drawing.cpp (Apache-2.0) that render_skeleton uses,
 * ported to TypeScript so the browser draws the SAME pixels as cv2:
 *   cv2.line(thickness=1, LINE_AA)            -> LineAA
 *   cv2.circle(thickness=-1, LINE_AA)         -> EllipseEx -> ellipse2Poly -> FillConvexPoly (AA)
 *   cv2.resize(INTER_AREA) by an integer 2x   -> resizeAreaFast ((a+b+c+d+2) >> 2)
 * Images are interleaved 3-channel uint8 (channel order is whatever the caller's colours use).
 *
 * OpenCV works in int64 fixed point (XY_SHIFT = 16). Values here exceed int32, so the port
 * keeps them as exact doubles (< 2^53) and implements >> as floor(v / 2^k) and C integer
 * division as truncation. Verified pixel-exact against cv2 in tests/unit/alphabet-render.test.ts.
 */
const XY_SHIFT = 16;
const XY_ONE = 1 << XY_SHIFT;

export interface Image3 {
  width: number;
  height: number;
  data: Uint8Array; // width * height * 3
}

export const newImage = (width: number, height: number): Image3 => ({ width, height, data: new Uint8Array(width * height * 3) });

const sar = (v: number, k: number): number => Math.floor(v / 2 ** k); // arithmetic >> for int64
const cdiv = (a: number, b: number): number => Math.trunc(a / b); // C int64 division
/** cvRound: round half to even (lrint / cvtsd2si in the default rounding mode). */
export function cvRound(v: number): number {
  const r = Math.round(v);
  return Math.abs(v - Math.trunc(v)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const SlopeCorrTable = [
  181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201,
  203, 206, 209, 211, 214, 218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
];
const FilterTable = [
  168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254,
  254, 254, 252, 249, 246, 241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168,
  158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75, 68, 62, 56, 50, 45,
  40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7, 5, 5,
];
/** OpenCV's SinTable (float literals), sin of 0..450 degrees. */
const SinTable = Float32Array.from([0.0000000,0.0174524,0.0348995,0.0523360,0.0697565,0.0871557,0.1045285,0.1218693,0.1391731,0.1564345,0.1736482,0.1908090,0.2079117,0.2249511,0.2419219,0.2588190,0.2756374,0.2923717,0.3090170,0.3255682,0.3420201,0.3583679,0.3746066,0.3907311,0.4067366,0.4226183,0.4383711,0.4539905,0.4694716,0.4848096,0.5000000,0.5150381,0.5299193,0.5446390,0.5591929,0.5735764,0.5877853,0.6018150,0.6156615,0.6293204,0.6427876,0.6560590,0.6691306,0.6819984,0.6946584,0.7071068,0.7193398,0.7313537,0.7431448,0.7547096,0.7660444,0.7771460,0.7880108,0.7986355,0.8090170,0.8191520,0.8290376,0.8386706,0.8480481,0.8571673,0.8660254,0.8746197,0.8829476,0.8910065,0.8987940,0.9063078,0.9135455,0.9205049,0.9271839,0.9335804,0.9396926,0.9455186,0.9510565,0.9563048,0.9612617,0.9659258,0.9702957,0.9743701,0.9781476,0.9816272,0.9848078,0.9876883,0.9902681,0.9925462,0.9945219,0.9961947,0.9975641,0.9986295,0.9993908,0.9998477,1.0000000,0.9998477,0.9993908,0.9986295,0.9975641,0.9961947,0.9945219,0.9925462,0.9902681,0.9876883,0.9848078,0.9816272,0.9781476,0.9743701,0.9702957,0.9659258,0.9612617,0.9563048,0.9510565,0.9455186,0.9396926,0.9335804,0.9271839,0.9205049,0.9135455,0.9063078,0.8987940,0.8910065,0.8829476,0.8746197,0.8660254,0.8571673,0.8480481,0.8386706,0.8290376,0.8191520,0.8090170,0.7986355,0.7880108,0.7771460,0.7660444,0.7547096,0.7431448,0.7313537,0.7193398,0.7071068,0.6946584,0.6819984,0.6691306,0.6560590,0.6427876,0.6293204,0.6156615,0.6018150,0.5877853,0.5735764,0.5591929,0.5446390,0.5299193,0.5150381,0.5000000,0.4848096,0.4694716,0.4539905,0.4383711,0.4226183,0.4067366,0.3907311,0.3746066,0.3583679,0.3420201,0.3255682,0.3090170,0.2923717,0.2756374,0.2588190,0.2419219,0.2249511,0.2079117,0.1908090,0.1736482,0.1564345,0.1391731,0.1218693,0.1045285,0.0871557,0.0697565,0.0523360,0.0348995,0.0174524,0.0000000,-0.0174524,-0.0348995,-0.0523360,-0.0697565,-0.0871557,-0.1045285,-0.1218693,-0.1391731,-0.1564345,-0.1736482,-0.1908090,-0.2079117,-0.2249511,-0.2419219,-0.2588190,-0.2756374,-0.2923717,-0.3090170,-0.3255682,-0.3420201,-0.3583679,-0.3746066,-0.3907311,-0.4067366,-0.4226183,-0.4383711,-0.4539905,-0.4694716,-0.4848096,-0.5000000,-0.5150381,-0.5299193,-0.5446390,-0.5591929,-0.5735764,-0.5877853,-0.6018150,-0.6156615,-0.6293204,-0.6427876,-0.6560590,-0.6691306,-0.6819984,-0.6946584,-0.7071068,-0.7193398,-0.7313537,-0.7431448,-0.7547096,-0.7660444,-0.7771460,-0.7880108,-0.7986355,-0.8090170,-0.8191520,-0.8290376,-0.8386706,-0.8480481,-0.8571673,-0.8660254,-0.8746197,-0.8829476,-0.8910065,-0.8987940,-0.9063078,-0.9135455,-0.9205049,-0.9271839,-0.9335804,-0.9396926,-0.9455186,-0.9510565,-0.9563048,-0.9612617,-0.9659258,-0.9702957,-0.9743701,-0.9781476,-0.9816272,-0.9848078,-0.9876883,-0.9902681,-0.9925462,-0.9945219,-0.9961947,-0.9975641,-0.9986295,-0.9993908,-0.9998477,-1.0000000,-0.9998477,-0.9993908,-0.9986295,-0.9975641,-0.9961947,-0.9945219,-0.9925462,-0.9902681,-0.9876883,-0.9848078,-0.9816272,-0.9781476,-0.9743701,-0.9702957,-0.9659258,-0.9612617,-0.9563048,-0.9510565,-0.9455186,-0.9396926,-0.9335804,-0.9271839,-0.9205049,-0.9135455,-0.9063078,-0.8987940,-0.8910065,-0.8829476,-0.8746197,-0.8660254,-0.8571673,-0.8480481,-0.8386706,-0.8290376,-0.8191520,-0.8090170,-0.7986355,-0.7880108,-0.7771460,-0.7660444,-0.7547096,-0.7431448,-0.7313537,-0.7193398,-0.7071068,-0.6946584,-0.6819984,-0.6691306,-0.6560590,-0.6427876,-0.6293204,-0.6156615,-0.6018150,-0.5877853,-0.5735764,-0.5591929,-0.5446390,-0.5299193,-0.5150381,-0.5000000,-0.4848096,-0.4694716,-0.4539905,-0.4383711,-0.4226183,-0.4067366,-0.3907311,-0.3746066,-0.3583679,-0.3420201,-0.3255682,-0.3090170,-0.2923717,-0.2756374,-0.2588190,-0.2419219,-0.2249511,-0.2079117,-0.1908090,-0.1736482,-0.1564345,-0.1391731,-0.1218693,-0.1045285,-0.0871557,-0.0697565,-0.0523360,-0.0348995,-0.0174524,-0.0000000,0.0174524,0.0348995,0.0523360,0.0697565,0.0871557,0.1045285,0.1218693,0.1391731,0.1564345,0.1736482,0.1908090,0.2079117,0.2249511,0.2419219,0.2588190,0.2756374,0.2923717,0.3090170,0.3255682,0.3420201,0.3583679,0.3746066,0.3907311,0.4067366,0.4226183,0.4383711,0.4539905,0.4694716,0.4848096,0.5000000,0.5150381,0.5299193,0.5446390,0.5591929,0.5735764,0.5877853,0.6018150,0.6156615,0.6293204,0.6427876,0.6560590,0.6691306,0.6819984,0.6946584,0.7071068,0.7193398,0.7313537,0.7431448,0.7547096,0.7660444,0.7771460,0.7880108,0.7986355,0.8090170,0.8191520,0.8290376,0.8386706,0.8480481,0.8571673,0.8660254,0.8746197,0.8829476,0.8910065,0.8987940,0.9063078,0.9135455,0.9205049,0.9271839,0.9335804,0.9396926,0.9455186,0.9510565,0.9563048,0.9612617,0.9659258,0.9702957,0.9743701,0.9781476,0.9816272,0.9848078,0.9876883,0.9902681,0.9925462,0.9945219,0.9961947,0.9975641,0.9986295,0.9993908,0.9998477,1.0000000]);

type Pt = { x: number; y: number };
type Color = readonly [number, number, number];

/** clipLine(Size2l, Point2l&, Point2l&): Cohen-Sutherland on [0, w-1] x [0, h-1]. */
function clipLine(w: number, h: number, p1: Pt, p2: Pt): boolean {
  if (w <= 0 || h <= 0) return false;
  const right = w - 1, bottom = h - 1;
  let c1 = Number(p1.x < 0) + Number(p1.x > right) * 2 + Number(p1.y < 0) * 4 + Number(p1.y > bottom) * 8;
  let c2 = Number(p2.x < 0) + Number(p2.x > right) * 2 + Number(p2.y < 0) * 4 + Number(p2.y > bottom) * 8;
  if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
    let a: number;
    if (c1 & 12) {
      a = c1 < 8 ? 0 : bottom;
      p1.x += Math.trunc(((a - p1.y) * (p2.x - p1.x)) / (p2.y - p1.y));
      p1.y = a;
      c1 = Number(p1.x < 0) + Number(p1.x > right) * 2;
    }
    if (c2 & 12) {
      a = c2 < 8 ? 0 : bottom;
      p2.x += Math.trunc(((a - p2.y) * (p2.x - p1.x)) / (p2.y - p1.y));
      p2.y = a;
      c2 = Number(p2.x < 0) + Number(p2.x > right) * 2;
    }
    if ((c1 & c2) === 0 && (c1 | c2) !== 0) {
      if (c1) {
        a = c1 === 1 ? 0 : right;
        p1.y += Math.trunc(((a - p1.x) * (p2.y - p1.y)) / (p2.x - p1.x));
        p1.x = a;
        c1 = 0;
      }
      if (c2) {
        a = c2 === 1 ? 0 : right;
        p2.y += Math.trunc(((a - p2.x) * (p2.y - p1.y)) / (p2.x - p1.x));
        p2.x = a;
        c2 = 0;
      }
    }
  }
  return (c1 | c2) === 0;
}

/** LineAA for a 3-channel 8-bit image; points in XY_SHIFT fixed point. */
function lineAA(img: Image3, a: Pt, b: Pt, color: Color): void {
  const W = img.width, H = img.height, d = img.data;
  const [cb, cg, cr] = color;
  const pt1 = { x: a.x, y: a.y }, pt2 = { x: b.x, y: b.y };
  if (!clipLine(W * XY_ONE, H * XY_ONE, pt1, pt2)) return;

  let dx = pt2.x - pt1.x;
  let dy = pt2.y - pt1.y;
  let j = dx < 0 ? -1 : 0;
  const ax = Math.abs(dx);
  let i = dy < 0 ? -1 : 0;
  const ay = Math.abs(dy);
  let xStep: number, yStep: number, ecount: number, slope: number;
  let scount = 0;

  const swap = () => {
    const tx = pt1.x, ty = pt1.y;
    pt1.x = pt2.x; pt1.y = pt2.y; pt2.x = tx; pt2.y = ty;
  };

  if (ax > ay) {
    if (j) { dy = -dy; swap(); }
    xStep = XY_ONE;
    yStep = cdiv(dy * XY_ONE, ax | 1);
    pt2.x += XY_ONE;
    ecount = sar(pt2.x, XY_SHIFT) - sar(pt1.x, XY_SHIFT);
    j = -(pt1.x & (XY_ONE - 1));
    pt1.y += sar(yStep * j, XY_SHIFT) + (XY_ONE >> 1);
    slope = sar(yStep, XY_SHIFT - 5) & 0x3f;
    slope ^= yStep < 0 ? 0x3f : 0;
    i = sar(pt1.x, XY_SHIFT - 7) & 0x78;
    j = sar(pt2.x, XY_SHIFT - 7) & 0x78;
  } else {
    if (i) { dx = -dx; swap(); }
    xStep = cdiv(dx * XY_ONE, ay | 1);
    yStep = XY_ONE;
    pt2.y += XY_ONE;
    ecount = sar(pt2.y, XY_SHIFT) - sar(pt1.y, XY_SHIFT);
    j = -(pt1.y & (XY_ONE - 1));
    pt1.x += sar(xStep * j, XY_SHIFT) + (XY_ONE >> 1);
    slope = sar(xStep, XY_SHIFT - 5) & 0x3f;
    slope ^= xStep < 0 ? 0x3f : 0;
    i = sar(pt1.y, XY_SHIFT - 7) & 0x78;
    j = sar(pt2.y, XY_SHIFT - 7) & 0x78;
  }

  slope = slope & 0x20 ? 0x100 : SlopeCorrTable[slope]!;
  const ep = new Array<number>(9);
  {
    const t0 = slope << 7;
    const t1 = ((0x78 - i) | 4) * slope;
    const t2 = (j | 4) * slope;
    ep[0] = 0;
    ep[8] = slope;
    ep[1] = ep[3] = (((((j - i) & 0x78) | 4) * slope) >> 8) & 0x1ff;
    ep[2] = (t1 >> 8) & 0x1ff;
    ep[4] = (((((j - i) + 0x80) | 4) * slope) >> 8) & 0x1ff;
    ep[5] = ((t1 + t0) >> 8) & 0x1ff;
    ep[6] = (t2 >> 8) & 0x1ff;
    ep[7] = ((t2 + t0) >> 8) & 0x1ff;
  }

  const put = (x: number, y: number, alpha: number) => {
    const o = (y * W + x) * 3;
    let v = d[o]!;
    v += ((cb - v) * alpha + 127) >> 8;
    v += ((cb - v) * alpha + 127) >> 8;
    d[o] = v;
    v = d[o + 1]!;
    v += ((cg - v) * alpha + 127) >> 8;
    v += ((cg - v) * alpha + 127) >> 8;
    d[o + 1] = v;
    v = d[o + 2]!;
    v += ((cr - v) * alpha + 127) >> 8;
    v += ((cr - v) * alpha + 127) >> 8;
    d[o + 2] = v;
  };
  const epIndex = (s: number, e: number) => (((Number(s >= 2) + 1) & (s | 2)) * 3) + ((Number(e >= 2) + 1) & (e | 2));

  if (ax > ay) {
    let x = sar(pt1.x, XY_SHIFT);
    for (; ecount >= 0; x++, pt1.y += yStep, scount++, ecount--) {
      if (x < 0 || x >= W) continue;
      const y = sar(pt1.y, XY_SHIFT) - 1;
      const epCorr = ep[epIndex(scount, ecount)]!;
      const dist = sar(pt1.y, XY_SHIFT - 5) & 31;
      let al = ((epCorr * FilterTable[dist + 32]!) >> 8) & 0xff;
      if (y >= 0 && y < H) put(x, y, al);
      al = ((epCorr * FilterTable[dist]!) >> 8) & 0xff;
      if (y + 1 >= 0 && y + 1 < H) put(x, y + 1, al);
      al = ((epCorr * FilterTable[63 - dist]!) >> 8) & 0xff;
      if (y + 2 >= 0 && y + 2 < H) put(x, y + 2, al);
    }
  } else {
    let y = sar(pt1.y, XY_SHIFT);
    for (; ecount >= 0; y++, pt1.x += xStep, scount++, ecount--) {
      if (y < 0 || y >= H) continue;
      const x = sar(pt1.x, XY_SHIFT) - 1;
      const epCorr = ep[epIndex(scount, ecount)]!;
      const dist = sar(pt1.x, XY_SHIFT - 5) & 31;
      let al = ((epCorr * FilterTable[dist + 32]!) >> 8) & 0xff;
      if (x >= 0 && x < W) put(x, y, al);
      al = ((epCorr * FilterTable[dist]!) >> 8) & 0xff;
      if (x + 1 >= 0 && x + 1 < W) put(x + 1, y, al);
      al = ((epCorr * FilterTable[63 - dist]!) >> 8) & 0xff;
      if (x + 2 >= 0 && x + 2 < W) put(x + 2, y, al);
    }
  }
}

/** FillConvexPoly(line_type = LINE_AA, shift = XY_SHIFT): AA edges, then a scanline fill. */
function fillConvexPolyAA(img: Image3, v: Pt[], color: Color): void {
  const shift = XY_SHIFT;
  const npts = v.length;
  const delta = (1 << shift) >> 1;
  const delta1 = XY_ONE - 1, delta2 = 0;
  const W = img.width, H = img.height;
  let edges = npts;
  let imin = 0;
  let xmin = v[0]!.x, xmax = v[0]!.x, ymin = v[0]!.y, ymax = v[0]!.y;
  let p0 = v[npts - 1]!;
  for (let i = 0; i < npts; i++) {
    const p = v[i]!;
    if (p.y < ymin) { ymin = p.y; imin = i; }
    ymax = Math.max(ymax, p.y);
    xmax = Math.max(xmax, p.x);
    xmin = Math.min(xmin, p.x);
    lineAA(img, p0, p, color);
    p0 = p;
  }
  xmin = sar(xmin + delta, shift);
  xmax = sar(xmax + delta, shift);
  ymin = sar(ymin + delta, shift);
  ymax = sar(ymax + delta, shift);
  if (npts < 3 || xmax < 0 || ymax < 0 || xmin >= W || ymin >= H) return;
  ymax = Math.min(ymax, H - 1);

  const edge = [
    { idx: imin, di: 1, x: -XY_ONE, dx: 0, ye: ymin },
    { idx: imin, di: npts - 1, x: -XY_ONE, dx: 0, ye: ymin },
  ];
  let y = ymin;
  do {
    if (y < ymax || y === ymin) {
      for (let i = 0; i < 2; i++) {
        const e = edge[i]!;
        if (y >= e.ye) {
          let idx0 = e.idx;
          const di = e.di;
          let idx = idx0 + di;
          if (idx >= npts) idx -= npts;
          for (; edges-- > 0; ) {
            const ty = sar(v[idx]!.y + delta, shift);
            if (ty > y) {
              const xs = v[idx0]!.x, xe = v[idx]!.x;
              e.ye = ty;
              e.dx = cdiv((xe - xs) * 2 + (ty - y), 2 * (ty - y));
              e.x = xs;
              e.idx = idx;
              break;
            }
            idx0 = idx;
            idx += di;
            if (idx >= npts) idx -= npts;
          }
        }
      }
    }
    if (edges < 0) break;
    if (y >= 0) {
      const [l, r] = edge[0]!.x > edge[1]!.x ? [edge[1]!, edge[0]!] : [edge[0]!, edge[1]!];
      let xx1 = sar(l.x + delta1, XY_SHIFT);
      let xx2 = sar(r.x + delta2, XY_SHIFT);
      if (xx2 >= 0 && xx1 < W) {
        if (xx1 < 0) xx1 = 0;
        if (xx2 >= W) xx2 = W - 1;
        const d = img.data;
        for (let x = xx1; x <= xx2; x++) {
          const o = (y * W + x) * 3;
          d[o] = color[0]; d[o + 1] = color[1]; d[o + 2] = color[2];
        }
      }
    }
    edge[0]!.x += edge[0]!.dx;
    edge[1]!.x += edge[1]!.dx;
  } while (++y <= ymax);
}

/** ellipse2Poly (double version) for angle 0, full circle, then EllipseEx's fixed-point snapping. */
function circlePoly(cx: number, cy: number, r: number): Pt[] {
  const axes = r; // already << XY_SHIFT
  let delta = sar(axes + (XY_ONE >> 1), XY_SHIFT);
  delta = delta < 3 ? 90 : delta < 10 ? 30 : delta < 15 ? 18 : 5;
  const alpha = SinTable[450]!, beta = SinTable[0]!; // sincos(0)
  const raw: Pt[] = [];
  for (let i = 0; i < 360 + delta; i += delta) {
    let angle = i;
    if (angle > 360) angle = 360;
    const x = axes * SinTable[450 - angle]!;
    const y = axes * SinTable[angle]!;
    raw.push({ x: cx + x * alpha - y * beta, y: cy + x * beta + y * alpha });
  }
  if (raw.length === 1) raw.push({ x: cx, y: cy });
  const v: Pt[] = [];
  let prev: Pt | null = null;
  for (const p of raw) {
    let x = cvRound(p.x / XY_ONE) * XY_ONE;
    let y = cvRound(p.y / XY_ONE) * XY_ONE;
    x += cvRound(p.x - x);
    y += cvRound(p.y - y);
    if (!prev || prev.x !== x || prev.y !== y) {
      v.push({ x, y });
      prev = { x, y };
    }
  }
  if (v.length <= 1) return [{ x: cx, y: cy }, { x: cx, y: cy }];
  return v;
}

/** cv2.line(img, p0, p1, color, 1, cv2.LINE_AA) with integer points. */
export function lineAA1(img: Image3, x0: number, y0: number, x1: number, y1: number, color: Color): void {
  lineAA(img, { x: x0 * XY_ONE, y: y0 * XY_ONE }, { x: x1 * XY_ONE, y: y1 * XY_ONE }, color);
}

/** cv2.circle(img, centre, radius, color, -1, cv2.LINE_AA) with integer centre and radius. */
export function filledCircleAA(img: Image3, cx: number, cy: number, radius: number, color: Color): void {
  fillConvexPolyAA(img, circlePoly(cx * XY_ONE, cy * XY_ONE, radius * XY_ONE), color);
}

/** cv2.resize(img, (w/2, h/2), interpolation=cv2.INTER_AREA) for 8-bit 3-channel, even sizes. */
export function downscale2xArea(img: Image3): Image3 {
  const w = img.width >> 1, h = img.height >> 1;
  const out = newImage(w, h);
  const s = img.data, W = img.width;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 3; c++) {
        const a = s[((2 * y) * W + 2 * x) * 3 + c]!;
        const b = s[((2 * y) * W + 2 * x + 1) * 3 + c]!;
        const e = s[((2 * y + 1) * W + 2 * x) * 3 + c]!;
        const f = s[((2 * y + 1) * W + 2 * x + 1) * 3 + c]!;
        out.data[(y * w + x) * 3 + c] = (a + b + e + f + 2) >> 2;
      }
    }
  }
  return out;
}
