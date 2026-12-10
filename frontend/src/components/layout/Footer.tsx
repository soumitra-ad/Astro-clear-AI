import Link from "next/link";
import { Telescope } from "lucide-react";

export function Footer() {
  return (
    <footer className="border-t border-border/80 bg-[#06080d] py-10 text-sm text-slate-400">
      <div className="mx-auto flex max-w-7xl flex-col gap-8 px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-start">
          <div className="max-w-md space-y-2.5">
            <div className="flex items-center gap-2 text-slate-100">
              <span className="flex size-7 items-center justify-center rounded-md border border-sky-400/30 bg-sky-400/10 text-sky-300">
                <Telescope className="size-3.5" aria-hidden="true" />
              </span>
              <span className="font-semibold tracking-tight">AstroClear AI</span>
            </div>
            <p className="text-xs leading-relaxed text-slate-400">
              Astrophotography calibration, background gradient correction, satellite trail
              masking, and optional self-supervised Bayer denoising built for Cosmothon Problem
              Statement 03.
            </p>
          </div>

          <nav aria-label="Footer navigation" className="flex flex-wrap gap-x-8 gap-y-2 text-xs">
            <Link href="/" className="hover:text-slate-200">
              Home
            </Link>
            <Link href="/workspace" className="hover:text-slate-200">
              Workspace
            </Link>
            <Link href="/#how-it-works" className="hover:text-slate-200">
              How it works
            </Link>
            <Link href="/#scientific-integrity" className="hover:text-slate-200">
              Scientific Integrity
            </Link>
            <Link href="/assistant" className="hover:text-slate-200">
              Assistant Guide
            </Link>
          </nav>
        </div>

        <div className="flex flex-col justify-between gap-3 border-t border-border/60 pt-6 text-xs text-slate-500 sm:flex-row sm:items-center">
          <p>
            Scientific-use notice: Reconstructed trail masks and optional denoised outputs are
            logged in audit provenance and do not replace original raw observations.
          </p>
          <p className="font-mono text-[11px] text-slate-500">
            Linear FITS · Bayer RGGB Aware
          </p>
        </div>
      </div>
    </footer>
  );
}
