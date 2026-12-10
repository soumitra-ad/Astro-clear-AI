import Link from "next/link";
import { ArrowUpRight, Check, Shield } from "lucide-react";
import { cn } from "cn";
import { buttonVariants } from "@/components/ui/button";

const GUARANTEES = [
  {
    title: "Preserves linear image data",
    detail:
      "Calibration and sky subtraction maintain floating-point linear pixel relationships without destructive auto-clipping.",
  },
  {
    title: "Tracks reconstructed regions",
    detail:
      "Harmonically inpainted trail pixels are explicitly recorded in trail_mask.fits and never labeled as original measurements.",
  },
  {
    title: "Maintains processing audit information",
    detail:
      "Every completed run writes an audit.json provenance record with calibration status, parameters, and quantitative metrics.",
  },
  {
    title: "Offers optional AI denoising",
    detail:
      "AI denoising defaults to Off and verifies live backend checkpoint health before enabling Tiny U-Net inference.",
  },
  {
    title: "Provides before-and-after comparison",
    detail:
      "Inspect star counts, flux ratios, FWHM, and background noise side-by-side alongside authenticated visual previews.",
  },
];

export function ScientificIntegritySection() {
  return (
    <section
      id="scientific-integrity"
      className="bg-[#080b12] py-16 sm:py-20"
    >
      <div className="mx-auto grid max-w-7xl gap-10 px-4 sm:px-6 lg:grid-cols-12 lg:px-8">
        <div className="space-y-4 lg:col-span-5">
          <div className="inline-flex items-center gap-2 rounded-md border border-emerald-400/25 bg-emerald-400/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300 uppercase">
            <Shield className="size-3.5" aria-hidden="true" />
            Scientific Integrity
          </div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
            Built to respect astronomical evidence and sensor physics.
          </h2>
          <p className="text-sm leading-relaxed text-slate-400">
            AstroClear AI separates physical sensor calibration from classical restoration and
            optional denoising—and surfaces compatibility warnings whenever master frames differ in
            temperature, pedestal, or exposure.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              href="/workspace"
              className={cn(
                buttonVariants({ variant: "default", size: "sm" }),
                "h-9 rounded-md bg-sky-400 px-4 font-semibold text-slate-950 hover:bg-sky-300",
              )}
            >
              Open Processing Workspace
              <ArrowUpRight className="ml-1 size-4" aria-hidden="true" />
            </Link>
            <Link
              href="/assistant"
              className={cn(
                buttonVariants({ variant: "outline", size: "sm" }),
                "h-9 rounded-md border-slate-700 bg-slate-900/60 px-4 text-slate-200 hover:bg-slate-800",
              )}
            >
              Read Workflow Guide
            </Link>
          </div>
        </div>

        <ul className="grid gap-3.5 sm:grid-cols-2 lg:col-span-7">
          {GUARANTEES.map((item) => (
            <li
              key={item.title}
              className="rounded-lg border border-border/80 bg-[#0c111c] p-4"
            >
              <div className="flex items-start gap-3">
                <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full border border-sky-400/30 bg-sky-400/10 text-sky-300">
                  <Check className="size-3" aria-hidden="true" />
                </span>
                <div className="space-y-1">
                  <h3 className="text-sm font-medium text-slate-100">
                    {item.title}
                  </h3>
                  <p className="text-xs leading-relaxed text-slate-400">
                    {item.detail}
                  </p>
                </div>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
