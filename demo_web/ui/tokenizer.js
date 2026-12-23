// RoBERTa's byte-level BPE, the same rules as the "tokenizers" library used in training.
const PIECES = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;
const START = 0, END = 2, BUDGET = 510, HEAD = 128; // 512 word pieces: the first 128 and the last 382 of long texts

export function makeTokenizer(doc) {
  const vocab = new Map(Object.entries(doc.model.vocab));
  const ranks = new Map(doc.model.merges.map((m, i) => [Array.isArray(m) ? m.join(" ") : m, i]));
  const special = new Map(doc.added_tokens.map(t => [t.content, t.id]));
  const marks = new RegExp(`(\\p{White_Space}*<mask>|${[...special.keys()].filter(k => k !== "<mask>").join("|")})`, "u");
  const bytes = [];
  for (let b = 0, extra = 256; b < 256; b++) {
    const plain = (b > 32 && b < 127) || (b > 160 && b < 173) || b > 173;
    bytes.push(String.fromCharCode(plain ? b : extra++));
  }
  const known = new Map(), utf8 = new TextEncoder();

  function piece(p) {
    if (known.has(p)) return known.get(p);
    let parts = Array.from(utf8.encode(p), b => bytes[b]);
    while (parts.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = ranks.get(`${parts[i]} ${parts[i + 1]}`);
        if (r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const a = parts[at], b = parts[at + 1], next = [];
      for (let i = 0; i < parts.length; i++) {
        if (i + 1 < parts.length && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; } else next.push(parts[i]);
      }
      parts = next;
    }
    const ids = parts.map(s => vocab.get(s));
    if (known.size > 20000) known.clear();
    known.set(p, ids);
    return ids;
  }

  return text => {
    let ids = [];
    text.replace(/<br ?\/?>/gi, " ").split(marks).forEach((part, i) => {
      if (i % 2) ids.push(special.get(part.trim()));
      else for (const m of part.match(PIECES) ?? []) ids.push(...piece(m));
    });
    if (ids.length > BUDGET) ids = [...ids.slice(0, HEAD), ...ids.slice(HEAD - BUDGET)];
    return [START, ...ids, END];
  };
}
