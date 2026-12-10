// The select-to-anchor menu. A selection in a complete message shows a small
// floating "Anchor" button (works for touch and long-press); a right-click on
// a selection opens the menu at the pointer. When the selection couldn't be
// mapped exactly, the menu shows the quote it snapped to before anything is made.

import type { MouseEvent, PointerEvent } from "react";
import type { AnchorKind } from "./api";
import type { Picked } from "./anchors/dom";
import { short } from "./state";

export interface MenuState {
  picked: Picked;
  x: number;
  y: number;
  open: boolean;
}

interface Props {
  menu: MenuState;
  onOpen: () => void;
  onPick: (kind: AnchorKind) => void;
  onClose: () => void;
}

export function SelectionMenu({ menu, onOpen, onPick, onClose }: Props) {
  // Keep the selection while pressing our buttons.
  const keep = (e: PointerEvent | MouseEvent) => e.preventDefault();
  const left = Math.max(8, Math.min(menu.x, window.innerWidth - 228));
  const top = Math.max(8, Math.min(menu.y, window.innerHeight - (menu.open ? 220 : 52)));
  if (!menu.open) {
    return (
      <button className="anchor-fab" style={{ left, top }} onPointerDown={keep} onMouseDown={keep} onClick={onOpen}>
        Anchor…
      </button>
    );
  }
  return (
    <div className="menu" role="menu" style={{ left, top }} onPointerDown={keep} onMouseDown={keep}>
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
