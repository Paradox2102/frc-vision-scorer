import {
  IconMoon,
  IconSun,
  IconLayoutSidebar,
  IconChevronDown,
  IconAdjustmentsHorizontal,
  IconChartBar,
} from "@tabler/icons-react";
import { useComputedColorScheme, useMantineColorScheme } from "@mantine/core";
import { useState, useEffect, type Dispatch, type SetStateAction } from "react";
import wordmark from "../../web/static/brand/wordmark-header.svg?no-inline";

export function useSidebar() {
  const [collapsed, collapse] = useState(false);
  useEffect(() => {
    function keydown(e: KeyboardEvent) {
      if (
        !e.metaKey ||
        e.key.toLowerCase() !== "b" ||
        e.shiftKey ||
        e.altKey ||
        e.ctrlKey ||
        e.repeat ||
        !matchMedia("(min-width:761px)").matches
      )
        return;
      if (
        e.target instanceof HTMLElement &&
        (e.target.isContentEditable ||
          e.target.closest(
            "input:not([type=radio]):not([type=checkbox]),textarea,select,[role=textbox]",
          ))
      )
        return;
      e.preventDefault();
      collapse((v) => !v);
    }
    window.addEventListener("keydown", keydown);
    const relay = () => {
      if (matchMedia("(min-width:761px)").matches) collapse((v) => !v);
    };
    window.addEventListener("toggle-matches", relay);
    return () => {
      window.removeEventListener("keydown", keydown);
      window.removeEventListener("toggle-matches", relay);
    };
  }, []);
  return [collapsed, collapse] as const;
}
export function TopBar({
  collapsed,
  collapse,
  busy,
  scouting,
  page,
  onEvent,
  event,
  matchLink = "/",
  scoutLink = "/scouting",
}: {
  collapsed: boolean;
  collapse: Dispatch<SetStateAction<boolean>>;
  busy?: boolean;
  scouting?: boolean;
  page?: "Scorer" | "Calibration" | "Admin";
  onEvent: () => void;
  event?: string | null;
  matchLink?: string;
  scoutLink?: string;
}) {
  const { toggleColorScheme } = useMantineColorScheme();
  const dark =
    useComputedColorScheme("light", { getInitialValueInEffect: false }) ===
    "dark";
  return (
    <header className="studio-header">
      {!page && (
        <button
          className="toggle"
          aria-expanded={!collapsed}
          aria-controls={scouting ? "teamList" : "matchList"}
          title={scouting ? "Toggle teams (⌘B)" : "Toggle matches (⌘B)"}
          aria-label={scouting ? "Toggle teams" : "Toggle matches"}
          aria-keyshortcuts="Meta+B"
          onClick={() => collapse((v) => !v)}
        >
          <IconLayoutSidebar size={21} />
        </button>
      )}
      <img className="logo" src={wordmark} alt="Parallax" />
      <nav>
        <a className={scouting || page ? "" : "selected"} href={matchLink}>
          Matches
        </a>
        <a className={scouting ? "selected" : ""} href={scoutLink}>
          <IconChartBar />
          Scouting
        </a>
        <a
          href="/calibrate"
          className={page === "Calibration" ? "selected" : ""}
        >
          <IconAdjustmentsHorizontal />
          Calibration
        </a>
        <a href="/analyze" className={page === "Scorer" ? "selected" : ""}>
          Scorer
        </a>
        <a href="/admin" className={page === "Admin" ? "selected" : ""}>
          Admin
        </a>
      </nav>
      <div className="header-actions">
        <button
          className="event"
          disabled={busy}
          onClick={onEvent}
          title={event || undefined}
        >
          <span>{event || "Choose event"}</span>
          <IconChevronDown />
        </button>
        <button
          type="button"
          className="scheme-toggle"
          aria-label="Dark mode"
          aria-pressed={dark}
          title={dark ? "Switch to light mode" : "Switch to dark mode"}
          onClick={toggleColorScheme}
        >
          {dark ? <IconSun size={20} /> : <IconMoon size={20} />}
        </button>
      </div>
    </header>
  );
}
