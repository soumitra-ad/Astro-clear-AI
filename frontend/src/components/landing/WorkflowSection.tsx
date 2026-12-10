import {
  CheckCircle2,
  Download,
  GitCompare,
  Sliders,
  Sparkles,
  UploadCloud,
} from "lucide-react";

const STEPS = [
  {
    step: "01",
    title: "Upload",
    icon: UploadCloud,
    detail:
      "Drop raw Light FITS frames alongside optional Bias, Dark, and Flat masters into an isolated session.",
  },
  {
    step: "02",
    title: "Validate",
    icon: CheckCircle2,
    detail:
      "Verify FITS signature, image geometry, bit depth, Bayer RGGB pattern, and header telemetry.",
  },
  {
    step: "03",
    title: "Calibrate",
    icon: Sliders,
    detail:
      "Execute thermal/pedestal compatibility checks, subtract validated frames, and log hot pixels.",
  },
  {
    step: "04",
    title: "Restore",
    icon: Sparkles,
    detail:
      "Extract sky gradients, mask satellite trails across Bayer subplanes, and optionally apply denoising.",
  },
  {
    step: "05",
    title: "Compare",
    icon: GitCompare,
    detail:
      "Inspect faint stars, FWHM, and trail masks with an interactive comparison slider and metrics.",
  },
  {
    step: "06",
    title: "Download",
    icon: Download,
    detail:
      "Export linear calibrated/restored FITS, sky model, binary trail mask, previews, and audit JSON.",
  },
];

export function WorkflowSection() {
  return (
    <section
      id="how-it-works"
      className="border-b border-border/80 bg-[#070a10] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div className="max-w-2xl space-y-3">
            <p className="font-mono text-xs tracking-[0.16em] text-violet-300 uppercase">
              Reproducible Sequence
            </p>
            <h2 className="text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
              Upload → Validate → Calibrate → Restore → Compare → Download
            </h2>
          </div>
          <p className="max-w-sm text-sm text-slate-400">
            Asynchronous job execution keeps heavy Astropy and PyTorch processing isolated from
            your browser session.
          </p>
        </div>

        <ol className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
          {STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <li
                key={item.step}
                className="flex flex-col justify-between rounded-lg border border-border/80 bg-[#0c111c]/80 p-4"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs text-sky-300">
                      {item.step}
                    </span>
                    <Icon className="size-4 text-slate-400" aria-hidden="true" />
                  </div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    {item.title}
                  </h3>
                  <p className="text-xs leading-relaxed text-slate-400">
                    {item.detail}
                  </p>
                </div>
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
