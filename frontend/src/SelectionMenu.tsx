// The select-to-anchor menu: selecting text in a complete message shows it next to the
// selection, and a right-click on a selection moves it to the pointer. When the selection
// couldn't be mapped exactly, it shows the quote it snapped to before anything is made.

import { useLayoutEffect, useRef, useState, type MouseEvent, type PointerEvent } from "react";
import type { AnchorKind } from "./api";
import type { Picked } from "./anchors/dom";
import { short } from "./state";

export interface MenuState {
  picked: Picked;
  /** Where a right-click asked for it; otherwise it goes by the selection. */
  at?: { x: number; y: number };
}

export const samePassage = (a: Picked, b: Picked) =>
  a.messageId === b.messageId && a.start === b.start && a.end === b.end && a.exact === b.exact;

interface Props {
  menu: MenuState;
  onPick: (kind: AnchorKind) => void;
  onClose: () => void;
}

const EDGE = 8;
const GAP = 10;

/** Below the selection, or above it when there's no room, so the passage stays readable. */
function place({ picked, at }: MenuState, width: number, height: number) {
  const { left, top, bottom, width: across } = picked.rect;
  const lowest = window.innerHeight - height - EDGE;
  const x = at ? at.x : left + across / 2 - width / 2;
  const y = at ? at.y : bottom + GAP <= lowest || top - GAP - height < EDGE ? bottom + GAP : top - GAP - height;
  return {
    left: Math.max(EDGE, Math.min(x, window.innerWidth - width - EDGE)),
    top: Math.max(EDGE, Math.min(y, lowest)),
  };
}

export function SelectionMenu({ menu, onPick, onClose }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: 0, top: 0 });
  useLayoutEffect(() => {
    if (ref.current) setPos(place(menu, ref.current.offsetWidth, ref.current.offsetHeight));
  }, [menu]);
  // Keep the selection while pressing our buttons.
  const keep = (e: PointerEvent | MouseEvent) => e.preventDefault();
  return (
    <div className="menu" role="menu" ref={ref} style={pos} onPointerDown={keep} onMouseDown={keep}>
      {menu.picked.exact ? null : (
        <div className="menu-quote">
          <span className="bix-label">Snapped to</span>
          <q>{short(menu.picked.quote, 140)}</q>
        </div>
      )}
      <button role="menuitem" onClick={() => onPick("thread")}>Thread</button>
      <button role="menuitem" onClick={() => onPick("note")}>Note</button>
      <button role="menuitem" onClick={() => onPick("bookmark")}>Bookmark</button>
      <button role="menuitem" className="menu-cancel" onClick={onClose}>Cancel</button>
    </div>
  );
}
