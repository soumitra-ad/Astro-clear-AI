"use client";

import Link from "next/link";
import {
  FolderKanban,
  History,
  LayoutDashboard,
  PlaySquare,
  RefreshCw,
  Settings,
  Sparkles,
  Telescope,
} from "lucide-react";
import { cn } from "cn";

export type WorkspaceSection =
  | "overview"
  | "new-processing"
  | "my-images"
  | "history"
  | "settings";

const SIDEBAR_ITEMS: {
  id: WorkspaceSection;
  label: string;
  icon: typeof LayoutDashboard;
}[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "new-processing", label: "New Processing", icon: PlaySquare },
  { id: "my-images", label: "My Images", icon: FolderKanban },
  { id: "history", label: "Processing History", icon: History },
  { id: "settings", label: "Settings", icon: Settings },
];

interface WorkspaceSidebarProps {
  activeSection: WorkspaceSection;
  onSelectSection: (section: WorkspaceSection) => void;
  backendState: "checking" | "online" | "offline";
  backendVersion: string | null;
  onRefreshConnection: () => void;
}

export function WorkspaceSidebar({
  activeSection,
  onSelectSection,
  backendState,
  backendVersion,
  onRefreshConnection,
}: WorkspaceSidebarProps) {
  const statusStyles =
    backendState === "online"
      ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-300"
      : backendState === "offline"
        ? "border-amber-400/30 bg-amber-400/10 text-amber-300"
        : "border-sky-400/30 bg-sky-400/10 text-sky-300";

  const statusLabel =
    backendState === "online"
      ? `API Online${backendVersion ? ` · v${backendVersion}` : ""}`
      : backendState === "offline"
        ? "API Offline"
        : "Checking API…";

  return (
    <>
      {/* Desktop sidebar */}
      <aside
        aria-label="Workspace navigation"
        className="hidden w-64 shrink-0 flex-col justify-between border-r border-border/80 bg-[#090d16] p-4 lg:flex"
      >
        <div className="space-y-6">
          <div className="flex items-center justify-between border-b border-border/70 pb-4">
            <Link href="/" className="flex items-center gap-2.5 text-slate-100">
              <span className="flex size-8 items-center justify-center rounded-md border border-sky-400/30 bg-sky-400/10 text-sky-300">
                <Telescope className="size-4" aria-hidden="true" />
              </span>
              <div className="leading-tight">
                <p className="text-sm font-semibold">AstroClear AI</p>
                <p className="font-mono text-[10px] tracking-wider text-slate-400 uppercase">
                  Studio Workspace
                </p>
              </div>
            </Link>
          </div>

          <nav aria-label="Workspace sections" className="space-y-1">
            {SIDEBAR_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectSection(item.id)}
                  aria-current={isActive ? "page" : undefined}
                  className={cn(
                    "flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm font-medium transition-colors",
                    isActive
                      ? "bg-sky-400/12 text-sky-300 ring-1 ring-sky-400/30"
                      : "text-slate-300 hover:bg-secondary/70 hover:text-slate-100",
                  )}
                >
                  <Icon className="size-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="border-t border-border/70 pt-4">
            <Link
              href="/assistant"
              className="flex items-center gap-2.5 rounded-md border border-violet-400/25 bg-violet-400/8 px-3 py-2.5 text-sm font-medium text-violet-200 transition-colors hover:bg-violet-400/15"
            >
              <Sparkles className="size-4 shrink-0 text-violet-300" aria-hidden="true" />
              <span>Ink Garden Guide</span>
            </Link>
          </div>
        </div>

        <div className="space-y-2.5 rounded-lg border border-border/80 bg-[#0c111c] p-3">
          <div className="flex items-center justify-between gap-2">
            <span
              className={cn(
                "inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px]",
                statusStyles,
              )}
            >
              {statusLabel}
            </span>
            <button
              type="button"
              onClick={onRefreshConnection}
              className="inline-flex size-6 items-center justify-center rounded text-slate-400 hover:bg-secondary hover:text-slate-100"
              aria-label="Refresh backend connection status"
            >
              <RefreshCw
                className={cn(
                  "size-3.5",
                  backendState === "checking" && "animate-spin",
                )}
                aria-hidden="true"
              />
            </button>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-400">
            FITS calibration &amp; restoration run asynchronously on the FastAPI backend.
          </p>
        </div>
      </aside>

      {/* Mobile & Tablet compact section navigation */}
      <div className="border-b border-border/80 bg-[#090d16] px-3 py-2.5 lg:hidden">
        <div className="flex items-center justify-between gap-2 pb-2">
          <span
            className={cn(
              "inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px]",
              statusStyles,
            )}
          >
            {statusLabel}
          </span>
          <div className="flex items-center gap-2">
            <Link
              href="/assistant"
              className="inline-flex items-center gap-1 rounded border border-violet-400/30 bg-violet-400/10 px-2 py-1 text-xs text-violet-200"
            >
              <Sparkles className="size-3" aria-hidden="true" />
              Assistant
            </Link>
            <button
              type="button"
              onClick={onRefreshConnection}
              className="inline-flex size-7 items-center justify-center rounded border border-border bg-secondary text-slate-200"
              aria-label="Refresh backend connection"
            >
              <RefreshCw
                className={cn(
                  "size-3.5",
                  backendState === "checking" && "animate-spin",
                )}
                aria-hidden="true"
              />
            </button>
          </div>
        </div>

        <nav
          aria-label="Workspace mobile sections"
          className="flex gap-1.5 overflow-x-auto pb-1"
        >
          {SIDEBAR_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectSection(item.id)}
                className={cn(
                  "inline-flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors",
                  isActive
                    ? "bg-sky-400/15 text-sky-300 ring-1 ring-sky-400/30"
                    : "bg-secondary/60 text-slate-300",
                )}
              >
                <Icon className="size-3.5" aria-hidden="true" />
                {item.label}
              </button>
            );
          })}
        </nav>
      </div>
    </>
  );
}
