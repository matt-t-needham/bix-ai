import { expect, it } from "vitest";
import { SseParser } from "./api";

it("reassembles events split across network chunks and drops keepalives", () => {
  const wire = ': keepalive\n\nevent: text\ndata: {"text": "Basil, "}\n\nevent: text\r\ndata: {"text": "mint"}\r\n\r\n';
  const p = new SseParser();
  const events = [wire.slice(0, 20), wire.slice(20, 41), wire.slice(41, 70), wire.slice(70)].flatMap((c) => p.push(c));
  expect(events).toEqual([
    { event: "text", data: { text: "Basil, " } },
    { event: "text", data: { text: "mint" } },
  ]);
});
