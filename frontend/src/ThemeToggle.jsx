import { useEffect, useState } from "react";

export default function ThemeToggle() {
  // index.html sets the theme before first paint, so read it from there.
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "light");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  function choose(next) {
    setTheme(next);
    try {
      localStorage.setItem("theme", next);
    } catch {
      // Storage can be blocked; the choice then lasts until reload.
    }
  }

  return (
    <div className="theme" role="group" aria-label="Colour theme">
      {["light", "dark"].map((t) => (
        <button key={t} aria-pressed={theme === t} onClick={() => choose(t)}>
          {t === "light" ? "Light" : "Dark"}
        </button>
      ))}
    </div>
  );
}
