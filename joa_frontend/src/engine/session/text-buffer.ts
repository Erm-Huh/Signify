/**
 * Committed recognised text. Port of water_backend/app/services/text_buffer.py:
 * items are words, letters or spaces; automatic duplicates are debounced, manual
 * commits are always accepted.
 */
export interface Item {
  kind: 'word' | 'letter' | 'space';
  text: string;
  t: number;
  manual: boolean;
}

export class TextBuffer {
  items: Item[] = [];
  constructor(readonly duplicateLetterWindowS = 1.0, readonly maxItems = 200) {}

  private push(item: Item): boolean {
    this.items.push(item);
    if (this.items.length > this.maxItems) this.items.shift();
    return true;
  }

  private last(): Item | undefined {
    return this.items[this.items.length - 1];
  }

  addWord(word: string, t: number, manual = false): boolean {
    word = word.trim().toUpperCase();
    if (!word) return false;
    const last = this.last();
    if (!manual && last && last.kind === 'word' && last.text === word) return false;
    return this.push({ kind: 'word', text: word, t, manual });
  }

  addLetter(letter: string, t: number, manual = false): boolean {
    letter = letter.trim().toUpperCase();
    if (letter.length !== 1 || !/^\p{L}$/u.test(letter)) return false;
    const last = this.last();
    if (!manual && last && last.kind === 'letter' && last.text === letter && t - last.t < this.duplicateLetterWindowS) return false;
    return this.push({ kind: 'letter', text: letter, t, manual });
  }

  repeatLastLetter(t: number): boolean {
    const last = this.last();
    if (!last || last.kind !== 'letter') return false;
    return this.push({ kind: 'letter', text: last.text, t, manual: true });
  }

  addSpace(t: number): boolean {
    const last = this.last();
    if (!last || last.kind === 'space') return false;
    return this.push({ kind: 'space', text: ' ', t, manual: true });
  }

  trailingLetters(): string {
    const out: string[] = [];
    for (let i = this.items.length - 1; i >= 0; i--) {
      if (this.items[i]!.kind !== 'letter') break;
      out.push(this.items[i]!.text);
    }
    return out.reverse().join('');
  }

  splitTrailingRun(split: (run: string) => string[]): boolean {
    const run = this.trailingLetters();
    const pieces = run ? split(run) : [run];
    if (pieces.length <= 1) return false;
    const start = this.items.length - run.length;
    const letters = this.items.slice(start);
    const rebuilt: Item[] = [];
    let k = 0;
    pieces.forEach((piece, n) => {
      if (n) rebuilt.push({ kind: 'space', text: ' ', t: letters[k]!.t, manual: false });
      rebuilt.push(...letters.slice(k, k + piece.length));
      k += piece.length;
    });
    this.items.splice(start, this.items.length - start, ...rebuilt);
    return true;
  }

  deleteLast(): Item | undefined {
    return this.items.pop();
  }

  clear(): void {
    this.items = [];
  }

  get text(): string {
    let out = '';
    let prev: Item | undefined;
    for (const item of this.items) {
      if (item.kind === 'space') out = out.replace(/ +$/, '') + ' ';
      else if (item.kind === 'word') {
        if (out && !out.endsWith(' ')) out += ' ';
        out += item.text;
      } else {
        if (prev && prev.kind === 'word') out += ' ';
        out += item.text;
      }
      prev = item;
    }
    return out.trim();
  }
}
