import { describe, expect, it } from "vitest";
import { buildDoc, segments, toSource, type Doc, type RunPoint } from "./sourcemap";

// Select rendered text the way a user would: `text` is what they see
// (runs joined, no separators between blocks), from its first occurrence.
function point(doc: Doc, flat: number, side: "start" | "end"): RunPoint {
  let base = 0;
  for (let run = 0; run < doc.runs.length; run++) {
    const len = doc.runs[run]?.value.length ?? 0;
    const inside = side === "start" ? flat < base + len : flat <= base + len;
    if (inside) return { run, index: flat - base };
    base += len;
  }
  throw new Error(`no run at ${flat}`);
}

function select(source: string, text: string) {
  const doc = buildDoc(source);
  const flat = doc.runs.map((r) => r.value).join("");
  const at = flat.indexOf(text);
  expect(at, `"${text}" in rendered "${flat}"`).toBeGreaterThanOrEqual(0);
  const mapped = toSource(doc, point(doc, at, "start"), point(doc, at + text.length, "end"));
  expect(mapped).not.toBeNull();
  if (!mapped) throw new Error("unmapped");
  // The server's rule: the quote is exactly this slice of the source.
  expect(mapped.quote).toBe(source.slice(mapped.start, mapped.end));
  return mapped;
}

describe("selection → source", () => {
  it("crosses a bold boundary and takes the whole bold when it covers it", () => {
    const src = "Plant **tomatoes** and basil.";
    expect(select(src, "tomatoes and").quote).toBe("**tomatoes** and");
    expect(select(src, "Plant tomatoes").quote).toBe("Plant **tomatoes**");
    expect(select(src, "tomatoes").quote).toBe("**tomatoes**");
    // Inside the bold only: no markup.
    expect(select(src, "omat").quote).toBe("omat");
    // Ending part-way into it keeps the opening markup it crossed, nothing more.
    expect(select(src, "Plant toma").quote).toBe("Plant **toma");
  });

  it("covers inline code, links and nested emphasis", () => {
    const src = "Run `npm ci` then ***[docs](https://x.y)*** now.";
    expect(select(src, "npm ci then docs").quote).toBe("`npm ci` then ***[docs](https://x.y)***");
    expect(select(src, "docs now").quote).toBe("***[docs](https://x.y)*** now");
  });

  it("skips a code fence and its info string", () => {
    const src = "```python\nprint(x)\n```";
    expect(select(src, "print").quote).toBe("print");
    expect(select(src, "print").start).toBe(10);
  });

  it("counts UTF-16 code units around emoji and accents", () => {
    const src = "🙂 **smile** café 👍🏽 done";
    const smile = select(src, "smile");
    expect([smile.start, smile.end]).toEqual([3, 12]);
    expect(select(src, "🙂").quote).toBe("🙂");
    expect(select(src, "café 👍🏽").quote).toBe("café 👍🏽");
    expect(select(src, "done").start).toBe(src.length - 4);
  });

  it("spans list items and blockquote lines, markers included", () => {
    expect(select("- one\n- two **three**\n- four", "onetwo three").quote).toBe("one\n- two **three**");
    expect(select("1. first\n   more\n2. second", "more").start).toBe(12);
    const quoted = select("> a line\n> next line", "line\nnext");
    expect(quoted.quote).toBe("line\n> next");
    expect(quoted.exact).toBe(true);
  });

  it("keeps escapes whole and flags entities it can't place exactly", () => {
    expect(select("a \\*literal\\* star", "*literal*").quote).toBe("\\*literal\\*");
    const entity = select("AT&amp;T &copy; 2026", "©");
    expect(entity.quote).toBe("&copy;");
    expect(entity.exact).toBe(false);
    expect(select("AT&amp;T &copy; 2026", "2026").exact).toBe(true);
  });

  it("places text around an address whose escapes hide it from the parser", () => {
    const src = "First.\n\nRead https\\://x.com/a\\_b, mail bob\\@x.com now";
    expect(select(src, "Read https://x.com/a_b")).toMatchObject({ quote: "Read https\\://x.com/a\\_b", exact: true });
    expect(select(src, "bob@x.com now")).toMatchObject({ quote: "bob\\@x.com now", exact: true });
  });
});

describe("source → highlights", () => {
  it("marks every rendered piece inside an anchor that spans list items", () => {
    const src = "- one\n- two **three**";
    const doc = buildDoc(src);
    const start = src.indexOf("ne");
    const mark = { id: 7, start, end: src.indexOf("**three**") + "**three**".length };
    const marked = doc.runs.map((r) =>
      segments(r, [mark]).filter((s) => s.marks.includes(7)).map((s) => r.value.slice(s.from, s.to)).join(""));
    expect(marked).toEqual(["ne", "two ", "three"]);
  });
});
