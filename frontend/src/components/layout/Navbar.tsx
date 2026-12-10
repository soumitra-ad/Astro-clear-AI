"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, Sparkles, Telescope, X } from "lucide-react";
import { cn } from "cn";
import { buttonVariants } from "@/components/ui/button";

const NAV_ITEMS = [
  { label: "Home", href: "/" },
  { label: "Workspace", href: "/workspace" },
  { label: "How it works", href: "/#how-it-works" },
  { label: "About", href: "/#scientific-integrity" },
];

export function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 border-b border-border/80 bg-[#070a10]/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <Link
          href="/"
          className="group flex items-center gap-2.5 text-slate-100 transition-colors hover:text-sky-300"
        >
          <span className="flex size-8 items-center justify-center rounded-md border border-sky-400/30 bg-sky-400/10 text-sky-300">
            <Telescope className="size-4" aria-hidden="true" />
          </span>
          <span className="flex flex-col leading-none">
            <span className="text-sm font-semibold tracking-tight">
              AstroClear AI
            </span>
            <span className="font-mono text-[10px] tracking-[0.16em] text-slate-400 uppercase">
              Cosmothon PS-03
            </span>
          </span>
        </Link>

        <nav aria-label="Primary navigation" className="hidden items-center gap-6 md:flex">
          {NAV_ITEMS.map((item) => {
            const active =
              item.href === "/"
                ? pathname === "/"
                : !item.href.startsWith("/#") && pathname.startsWith(item.href);

            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "text-sm font-medium transition-colors",
                  active
                    ? "text-sky-300"
                    : "text-slate-300 hover:text-slate-100",
                )}
              >
                {item.label}
              </Link>
            );
          })}
          <Link
            href="/assistant"
            className={cn(
              "inline-flex items-center gap-1.5 text-sm font-medium transition-colors",
              pathname.startsWith("/assistant")
                ? "text-violet-300"
                : "text-slate-300 hover:text-slate-100",
            )}
          >
            <Sparkles className="size-3.5 text-violet-400" aria-hidden="true" />
            Assistant
          </Link>
        </nav>

        <div className="hidden items-center gap-3 md:flex">
          <Link
            href="/workspace"
            className={cn(
              buttonVariants({ variant: "default", size: "sm" }),
              "h-9 rounded-md bg-sky-400 px-4 font-semibold text-slate-950 hover:bg-sky-300",
            )}
          >
            Launch Workspace
          </Link>
        </div>

        <button
          type="button"
          className="inline-flex size-9 items-center justify-center rounded-md border border-border bg-secondary/60 text-slate-200 hover:bg-secondary md:hidden"
          aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((prev) => !prev)}
        >
          {mobileOpen ? (
            <X className="size-4" aria-hidden="true" />
          ) : (
            <Menu className="size-4" aria-hidden="true" />
          )}
        </button>
      </div>

      {mobileOpen ? (
        <div className="border-t border-border/80 bg-[#090d16] px-4 py-4 md:hidden">
          <nav aria-label="Mobile navigation" className="flex flex-col gap-2">
            {NAV_ITEMS.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="rounded-md px-3 py-2 text-sm font-medium text-slate-200 hover:bg-secondary"
              >
                {item.label}
              </Link>
            ))}
            <Link
              href="/assistant"
              onClick={() => setMobileOpen(false)}
              className="inline-flex items-center gap-2 rounded-md px-3 py-2 text-sm font-medium text-slate-200 hover:bg-secondary"
            >
              <Sparkles className="size-4 text-violet-400" aria-hidden="true" />
              Assistant Guide
            </Link>
            <Link
              href="/workspace"
              onClick={() => setMobileOpen(false)}
              className={cn(
                buttonVariants({ variant: "default", size: "sm" }),
                "mt-2 h-9 justify-center rounded-md bg-sky-400 font-semibold text-slate-950 hover:bg-sky-300",
              )}
            >
              Launch Workspace
            </Link>
          </nav>
        </div>
      ) : null}
    </header>
  );
}
