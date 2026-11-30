/**
 * Intelligent spacing for fingerspelled runs. Port of water_backend/app/services/smart_spacing.py:
 * split a closed letter run into known words only when the WHOLE run is covered; names and
 * unknown words stay whole, except a name right after "is / am / called / Dr / ...".
 * The vocabulary below is extracted verbatim from the Python file (tests check it).
 */
export const COMMON_WORDS = 'a about above after again against age ago all allergic allergies allergy almost alone along already also always am an and another any anyone anything appointment are area arm around as ask asked at away baby back bad bandage bathroom be because bed been before being believe best better between big bill bit bleeding blood body both bottle bought boy brain break breath breathe breathing bring brother but by call called came can cancer cannot car card care chair change check checked chest child children clinic close cold come comes coming could cough cramp cut dad daughter day days dear deaf did die diet different dizzy do doctor does doing done dont door down dr drink drive drug during each ear early eat eating else emergency end english enough even evening ever every everything exam excuse eye eyes face fall family far fast father feel feeling feet fever few fill find fine finger first floor flu follow food foot for form forward found free friday friend from front full get gets getting girl give glad glass go goes going gone good got great had hair half hand hands happen happened happy hard has have having he head headache health hear heard hearing heart heavy hello help her here herself hi high him himself his history hold home hope hospital hot hour hours house how hungry hurt hurts husband i id if ill in info information injury inside insurance interpreter into is it its itch itchy just keep kidney kind knee knew know last late later leave left leg less let letter life light like line little live long look looking lose lost lot loud love low lung made make man many may maybe me mean medical medicine medicines meet met might mind minute minutes miss mom monday month more morning most mother mouth move much must my myself name near neck need needs never new next nice night no none nose not note nothing now number nurse of off office often oh ok okay old on once one only open or other our out over own pain paper parent pass patient pay people per person pharmacy phone pick pill pills place please pm point pregnant prescription pressure pretty problem problems put question questions quick quiet rash read ready really reason red refill remember rest result results right room run sad said same saturday saw say scared school second see seen send sent she shot should show sick side sign signs since sister sit sleep slow slowly small so some someone something sometimes son soon sore sorry speak stay still stomach stop strong such sugar sunday sure surgery swelling symptoms take taking talk tell test tests than thank thanks that the their them then there these they thing things think this those though three throat thursday time tired to today together told tomorrow tonight too took tooth top touch tuesday turn two under understand until up upset urgent us use used very visit vomit wait waiting walk want wanted was water way we wednesday week weeks weight well went were what when where which while who why wife will with without woman word words work worse would write wrong x xray year years yes yesterday yet you young your yourself'.split(' ');

const vocab = new Set(COMMON_WORDS.map((w) => w.toUpperCase()));
export const MAX_WORD = 20;
const cache = new Map<string, string[] | null>();

export function addWords(words: Iterable<string>): void {
  for (const w of words) {
    const clean = String(w).replace(/[^A-Za-z]/g, '').toUpperCase();
    if (clean) vocab.add(clean);
  }
  cache.clear();
}

export const isWord = (w: string): boolean => vocab.has(w.toUpperCase());
const okPiece = (p: string): boolean => vocab.has(p) && (p.length >= 2 || p === 'A' || p === 'I');

/** Fewest-pieces complete cover of the run (ties: longer first piece), or null. */
function split(run: string): string[] | null {
  const hit = cache.get(run);
  if (hit !== undefined) return hit;
  const n = run.length;
  const best: (string[] | null)[] = new Array(n + 1).fill(null);
  best[n] = [];
  for (let i = n - 1; i >= 0; i--) {
    for (let j = Math.min(n, i + MAX_WORD); j > i; j--) {
      const tail = best[j];
      const piece = run.slice(i, j);
      if (tail != null && okPiece(piece) && (piece.length > 1 || j < n)) {
        const cand = [piece, ...tail];
        if (best[i] == null || cand.length < best[i]!.length) best[i] = cand;
      }
    }
  }
  cache.set(run, best[0]!);
  return best[0]!;
}

export const NAME_INTRO = new Set(['IS', 'AM', 'CALLED', 'DR', 'DOCTOR', 'NURSE', 'MR', 'MRS', 'MS']);

/** Pieces to space a closed letter run into; [run] when it should stay whole. */
export function splitRun(run: string): string[] {
  run = run.toUpperCase();
  if (run.length < 3 || !/^[A-Z]+$/.test(run) || vocab.has(run)) return [run];
  const pieces = split(run);
  if (pieces && pieces.length > 1) return pieces;
  for (let cut = run.length - 2; cut > 1; cut--) {
    const head = split(run.slice(0, cut));
    if (head && head.length && NAME_INTRO.has(head[head.length - 1]!)) return [...head, run.slice(cut)];
  }
  return [run];
}
