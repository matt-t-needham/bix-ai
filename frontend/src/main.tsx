import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// Mocha by default, Latte when the device asks for light (bix/CLAUDE.md).
const light = window.matchMedia("(prefers-color-scheme: light)");
const applyTheme = () => {
  if (light.matches) document.documentElement.dataset.theme = "light";
  else delete document.documentElement.dataset.theme;
};
applyTheme();
light.addEventListener("change", applyTheme);

const root = document.getElementById("root");
if (!root) throw new Error("index.html has no #root");
createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
