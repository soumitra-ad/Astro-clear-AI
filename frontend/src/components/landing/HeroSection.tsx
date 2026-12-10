"use client";

import Image from "next/image";
import Link from "next/link";
import { motion, useReducedMotion } from "framer-motion";
import { ArrowRight, Compass, ShieldCheck } from "lucide-react";
import { cn } from "cn";
import { buttonVariants } from "@/components/ui/button";

export function HeroSection() {
  const prefersReducedMotion = useReducedMotion();

  return (
    <section className="relative overflow-hidden border-b border-border/80 bg-[#070a10] observatory-grid-bg">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_20%_25%,rgba(56,189,248,0.09),transparent_48%),radial-gradient(circle_at_80%_70%,rgba(139,92,246,0.08),transparent_45%)]"
      />

      <div className="relative mx-auto grid max-w-7xl items-center gap-10 px-4 py-14 sm:px-6 sm:py-20 lg:grid-cols-12 lg:gap-12 lg:px-8 lg:py-24">
        <motion.div
          initial={prefersReducedMotion ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: "easeOut" }}
          className="space-y-6 lg:col-span-7"
        >
          <p className="inline-flex items-center gap-2 rounded-full border border-sky-400/25 bg-sky-400/8 px-3 py-1 font-mono text-[11px] tracking-[0.18em] text-sky-300 uppercase">
            ASTROPHOTOGRAPHY PROCESSING PLATFORM
          </p>

          <h1 className="text-balance text-4xl font-semibold tracking-tight text-slate-50 sm:text-5xl lg:text-6xl lg:leading-[1.06]">
            Reveal the Universe, Beyond the Noise.
          </h1>

          <p className="max-w-2xl text-base leading-relaxed text-slate-300 sm:text-lg">
            Scientific astrophotography processing, intelligent denoising, and image restoration
            — designed to preserve the details hidden in your observations.
          </p>

          <div className="flex flex-wrap items-center gap-3.5 pt-2">
            <Link
              href="/workspace"
              className={cn(
                buttonVariants({ variant: "default", size: "lg" }),
                "h-11 rounded-md bg-sky-400 px-6 text-sm font-semibold text-slate-950 hover:bg-sky-300",
              )}
            >
              Launch Workspace
              <ArrowRight className="ml-1.5 size-4" aria-hidden="true" />
            </Link>
            <Link
              href="/#how-it-works"
              className={cn(
                buttonVariants({ variant: "outline", size: "lg" }),
                "h-11 rounded-md border-slate-700 bg-slate-900/60 px-5 text-sm font-medium text-slate-100 hover:bg-slate-800/80",
              )}
            >
              <Compass className="mr-1.5 size-4 text-sky-300" aria-hidden="true" />
              Explore How It Works
            </Link>
          </div>

          <dl className="grid grid-cols-1 gap-4 border-t border-border/70 pt-6 text-xs text-slate-400 sm:grid-cols-3">
            <div className="space-y-1">
              <dt className="font-mono text-[11px] tracking-wider text-slate-500 uppercase">
                Data Representation
              </dt>
              <dd className="font-medium text-slate-200">
                16-bit &amp; Linear FITS / Bayer RGGB
              </dd>
            </div>
            <div className="space-y-1">
              <dt className="font-mono text-[11px] tracking-wider text-slate-500 uppercase">
                Calibration Safeguard
              </dt>
              <dd className="font-medium text-slate-200">
                Pedestal &amp; Thermal Compatibility Gate
              </dd>
            </div>
            <div className="space-y-1">
              <dt className="font-mono text-[11px] tracking-wider text-slate-500 uppercase">
                Provenance Record
              </dt>
              <dd className="inline-flex items-center gap-1.5 font-medium text-slate-200">
                <ShieldCheck className="size-3.5 text-emerald-400" aria-hidden="true" />
                Signed Masks &amp; Audit JSON
              </dd>
            </div>
          </dl>
        </motion.div>

        <motion.div
          initial={prefersReducedMotion ? false : { opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, delay: 0.08, ease: "easeOut" }}
          className="lg:col-span-5"
        >
          <figure className="relative mx-auto w-full max-w-md overflow-hidden rounded-lg border border-slate-700/70 bg-[#0b101b] p-2 shadow-2xl shadow-black/60">
            <div className="relative aspect-[735/999] w-full overflow-hidden rounded-md bg-black">
              <Image
                src="/images/hero-big-ear.jpg"
                alt="Big Ear Radio Telescope observation archival plate with technical reticle overlay"
                width={735}
                height={999}
                priority
                fetchPriority="high"
                sizes="(max-width: 1024px) 92vw, 448px"
                className="h-full w-full object-cover"
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-[#070a10]/85 via-[#070a10]/25 to-transparent"
              />
            </div>
            <figcaption className="flex items-center justify-between px-2 pt-2.5 pb-1 font-mono text-[11px] text-slate-400">
              <span>OBSERVATORY ARCHIVAL REFERENCE</span>
              <span className="text-sky-300">735 × 999 PX</span>
            </figcaption>
          </figure>
        </motion.div>
      </div>
    </section>
  );
}
