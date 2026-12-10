import {
  Cpu,
  FileCheck2,
  GitCompare,
  Layers,
  ScanLine,
  SlidersHorizontal,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const FEATURES = [
  {
    icon: FileCheck2,
    title: "FITS Calibration",
    tag: "Master Bias · Dark · Flat",
    description:
      "Validates FITS headers, exposure time, gain, and sensor temperature before subtracting bias pedestals or normalizing flat fields—preventing blind double-subtraction.",
  },
  {
    icon: Layers,
    title: "Background Extraction",
    tag: "Star & Nebula Masked",
    description:
      "Masks stars and extended emission structures before fitting per-Bayer-channel sky surfaces (poly2, poly3, or RBF) while preserving linear data and saving the background model.",
  },
  {
    icon: ScanLine,
    title: "Satellite & Trail Detection",
    tag: "Collinear Mask + Harmonic Repair",
    description:
      "Multi-scale ridge screening merges collinear track segments with confidence scores and applies Bayer-subplane harmonic inpainting only inside flagged masks.",
  },
  {
    icon: SlidersHorizontal,
    title: "Noise Reduction",
    tag: "Bayer-Preserving Classical",
    description:
      "Optional structure-preserving classical bilateral filtering separates high-frequency read/shot noise while tracking background MAD noise and matched aperture flux.",
  },
  {
    icon: Cpu,
    title: "AI-Assisted Denoising",
    tag: "Optional Tiny U-Net (N2N)",
    description:
      "An optional self-supervised Bayer Tiny U-Net model checked directly against live backend checkpoint availability—never enabled automatically or silently substituted.",
  },
  {
    icon: GitCompare,
    title: "Scientific Image Comparison",
    tag: "Metrics & Audit Provenance",
    description:
      "Side-by-side and interactive before/after slider inspection alongside star counts, FWHM, background MAD, gradient SNR, and pixel-reconstruction audit logs.",
  },
];

export function FeatureOverview() {
  return (
    <section
      id="features"
      className="border-b border-border/80 bg-[#080b12] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-2xl space-y-3">
          <p className="font-mono text-xs tracking-[0.16em] text-sky-300 uppercase">
            Pipeline Capabilities
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
            Engineered around scientific calibration, not cosmetic filters.
          </h2>
          <p className="text-sm leading-relaxed text-slate-400 sm:text-base">
            Every stage isolates a distinct physical or instrumental artifact, records exact
            parameters, and flags every modified region.
          </p>
        </div>

        <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map((feature) => {
            const Icon = feature.icon;
            return (
              <Card
                key={feature.title}
                className="border border-border/80 bg-[#0c111c]/90 transition-colors hover:border-sky-400/35"
              >
                <CardHeader className="space-y-2 pb-2">
                  <div className="flex items-center justify-between gap-3">
                    <span className="flex size-9 items-center justify-center rounded-md border border-sky-400/20 bg-sky-400/10 text-sky-300">
                      <Icon className="size-4" aria-hidden="true" />
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {feature.tag}
                    </span>
                  </div>
                  <CardTitle className="text-base font-semibold text-slate-100">
                    {feature.title}
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <p className="text-sm leading-relaxed text-slate-400">
                    {feature.description}
                  </p>
                </CardContent>
              </Card>
            );
          })}
        </div>
      </div>
    </section>
  );
}
