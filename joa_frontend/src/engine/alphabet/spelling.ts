/**
 * Constants and SpellingBuffer from upstream realtime_translator.py (commit 45ff2c0e),
 * as vendored in water_backend/app/asl_alphabet/spelling.py. Same values, same rules.
 */
export const LOGITS = 'logits';
export const CONFIDENCE_FLOOR = 0.5;
export const COMMIT_CONFIDENCE = 0.75;
export const COMMIT_FRAMES = 10;
export const SMOOTHING_WINDOW = 8;

export class SpellingBuffer {
  text = '';
  candidate: string | null = null;
  streak = 0;
  lastCommitted: string | null = null;

  update(letter: string | null, confidence: number, handPresent: boolean, moving: boolean): string | null {
    if (!handPresent) {
      this.candidate = null;
      this.streak = 0;
      this.lastCommitted = null;
      return null;
    }
    if (moving) {
      this.streak = 0;
      return null;
    }
    if (letter !== this.candidate) {
      this.candidate = letter;
      this.streak = 1;
      if (letter !== this.lastCommitted) this.lastCommitted = null;
    } else {
      this.streak += 1;
    }
    if (this.streak === COMMIT_FRAMES && confidence >= COMMIT_CONFIDENCE && letter !== this.lastCommitted && letter) {
      this.text += letter.toUpperCase();
      this.lastCommitted = letter;
      return letter;
    }
    return null;
  }

  progress(): number {
    return Math.min(this.streak / COMMIT_FRAMES, 1.0);
  }
}
