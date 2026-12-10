"use client";

import { useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  Info,
  MessageSquare,
  Pause,
  Play,
  Send,
  Sparkles,
} from "lucide-react";
import { AsciiArt } from "@/components/ui/ink-garden";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface GuideTopic {
  id: string;
  label: string;
  question: string;
  answer: string;
}

const CONTEXTUAL_TOPICS: GuideTopic[] = [
  {
    id: "fits",
    label: "FITS Files",
    question: "How does AstroClear handle FITS headers and Bayer RGGB arrays?",
    answer:
      "FITS (.fits, .fit, .fts) preserves uncompressed raw sensor pixel values alongside telemetry headers (EXPTIME, GAIN, OFFSET, CCD-TEMP, BAYERPAT). AstroClear inspects actual binary FITS signatures via Astropy, preserves linear floating-point precision during calibration, and keeps Bayer RGGB subplanes separated rather than flattening them prematurely.",
  },
  {
    id: "calibration",
    label: "Calibration",
    question: "Why might AstroClear warn about incompatible dark or bias frames?",
    answer:
      "Dark signal equals Bias pedestal + thermal Dark Current. Applying a Master Dark captured at a mismatched temperature or gain/offset, or subtracting bias twice when a Master Dark already contains the bias pedestal, corrupts photometric background levels. AstroClear verifies compatibility metadata before applying masters.",
  },
  {
    id: "background",
    label: "Background Correction",
    question: "How are stars and nebulae protected during sky gradient removal?",
    answer:
      "AstroClear first constructs a shared luminance exclusion mask over compact stars and extended diffuse emission. Only remaining unmasked sky nodes are fit per Bayer channel using robust asymmetric iteratively-reweighted least squares (poly2, poly3, or RBF) and the smooth background model is saved separately.",
  },
  {
    id: "trails",
    label: "Trail Removal",
    question: "How are satellite trails detected and safely repaired?",
    answer:
      "Multi-scale ridge filtering on 2x2-binned residual maps detects and merges collinear track segments while filtering bright star diffraction spikes via compactness checks. Masked trail pixels are harmonically diffused independently inside each Bayer subplane, leaving pixels outside the binary trail mask bit-for-bit identical and flagging repaired pixels in audit provenance.",
  },
  {
    id: "denoising",
    label: "Denoising Choices",
    question: "Should I pick Off, Classical Bilateral, or Tiny U-Net AI?",
    answer:
      "Denoising defaults to Off so your linear calibrated output stays strictly untouched. Classical Bilateral offers fast per-Bayer smoothing without model dependencies. Tiny U-Net AI runs optional Neighbor2Neighbor self-supervised inference only when the verified checkpoint file is present on the backend.",
  },
  {
    id: "results",
    label: "Understanding Results",
    question: "How do I read the Preservation Metrics and Reconstruction Notice?",
    answer:
      "Check Star Flux Ratio (~1.00 preserves photometric brightness), FWHM change (lower or steady keeps sharp stars), Background HF Noise reduction, and Reconstructed Px (%). Whenever satellite trails were harmonically filled, the trail_mask.fits file and reconstruction notice identify every synthesized pixel.",
  },
];

interface MessageEntry {
  id: string;
  role: "assistant" | "user";
  text: string;
}

function resolveGuideReply(input: string): string {
  const lower = input.toLowerCase();
  if (lower.includes("dark") || lower.includes("bias") || lower.includes("flat") || lower.includes("calibrat")) {
    return CONTEXTUAL_TOPICS[1].answer;
  }
  if (lower.includes("background") || lower.includes("gradient") || lower.includes("poly") || lower.includes("rbf")) {
    return CONTEXTUAL_TOPICS[2].answer;
  }
  if (lower.includes("trail") || lower.includes("satellite") || lower.includes("inpaint") || lower.includes("mask")) {
    return CONTEXTUAL_TOPICS[3].answer;
  }
  if (lower.includes("denois") || lower.includes("unet") || lower.includes("u-net") || lower.includes("bilateral")) {
    return CONTEXTUAL_TOPICS[4].answer;
  }
  if (lower.includes("metric") || lower.includes("fwhm") || lower.includes("flux") || lower.includes("result") || lower.includes("audit")) {
    return CONTEXTUAL_TOPICS[5].answer;
  }
  if (lower.includes("fits") || lower.includes("bayer") || lower.includes("header") || lower.includes("rggb")) {
    return CONTEXTUAL_TOPICS[0].answer;
  }
  return "This local workflow assistant covers FITS validation, Bias/Dark/Flat compatibility, background extraction, satellite trail removal, denoising modes, and preservation metrics. Pick a topic button above or ask about one of those pipeline stages.";
}

export function AssistantWorkspace() {
  const [motionPaused, setMotionPaused] = useState(false);
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<MessageEntry[]>([
    {
      id: "intro",
      role: "assistant",
      text: "Welcome to the AstroClear AI Contextual Guide. Ask about FITS calibration rules, background extraction, satellite trail masking, denoising options, or how to interpret preservation metrics.",
    },
  ]);

  const handleTopicSelect = (topic: GuideTopic) => {
    setMessages((prev) => [
      ...prev,
      { id: `${Date.now()}-u`, role: "user", text: topic.question },
      { id: `${Date.now()}-a`, role: "assistant", text: topic.answer },
    ]);
  };

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    const reply = resolveGuideReply(trimmed);
    setMessages((prev) => [
      ...prev,
      { id: `${Date.now()}-u`, role: "user", text: trimmed },
      { id: `${Date.now()}-a`, role: "assistant", text: reply },
    ]);
    setDraft("");
  };

  return (
    <div className="relative isolate flex flex-1 flex-col overflow-hidden bg-[#06090f]">
      {/* Ink Garden Ambient Background Layer — behind content, non-blocking */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 -z-20 overflow-hidden"
      >
        <AsciiArt
          paused={motionPaused}
          className="h-full w-full opacity-45"
        />
      </div>

      {/* Dark translucent readability overlay */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 -z-10 bg-gradient-to-b from-[#06090f]/82 via-[#070a10]/86 to-[#06090f]/94 backdrop-blur-[2px]"
      />

      <div className="relative z-10 mx-auto flex w-full max-w-5xl flex-1 flex-col gap-5 px-4 py-8 sm:px-6 lg:px-8">
        {/* Top bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border/80 bg-[#0b101b]/90 p-4 backdrop-blur-md">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Sparkles className="size-4 text-violet-300" aria-hidden="true" />
              <h1 className="text-lg font-semibold text-slate-100">
                AstroClear Contextual Assistant
              </h1>
              <Badge
                variant="outline"
                className="border-violet-400/35 bg-violet-400/10 font-mono text-[10px] text-violet-200"
              >
                FRONTEND GUIDE · DEMO
              </Badge>
            </div>
            <p className="text-xs text-slate-300">
              Client-side interactive workflow guide over Ink Garden ambient canvas.
              No external LLM or remote chat API is connected.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMotionPaused((p) => !p)}
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900/80 px-3 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              {motionPaused ? (
                <>
                  <Play className="size-3.5 text-sky-300" aria-hidden="true" />
                  Play Background
                </>
              ) : (
                <>
                  <Pause className="size-3.5 text-slate-300" aria-hidden="true" />
                  Pause Background
                </>
              )}
            </button>
            <Link
              href="/workspace"
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-sky-400/35 bg-sky-400/15 px-3 text-xs font-medium text-sky-200 hover:bg-sky-400/25"
            >
              <ArrowLeft className="size-3.5" aria-hidden="true" />
              Back to Workspace
            </Link>
          </div>
        </div>

        {/* Notice */}
        <div className="flex items-start gap-2.5 rounded-md border border-sky-400/25 bg-[#0c1322]/90 px-3.5 py-2.5 text-xs text-slate-300">
          <Info className="mt-0.5 size-4 shrink-0 text-sky-300" aria-hidden="true" />
          <p>
            Responses are served deterministically from verified AstroClear Level 3–6 documentation
            in your browser — your FITS metadata and frames are never sent to external chat
            providers.
          </p>
        </div>

        {/* Topic Quick Prompts */}
        <div className="flex flex-wrap gap-2" aria-label="Quick help topics">
          {CONTEXTUAL_TOPICS.map((topic) => (
            <button
              key={topic.id}
              type="button"
              onClick={() => handleTopicSelect(topic)}
              className="rounded-md border border-slate-700/90 bg-[#0b101b]/90 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-sky-400/50 hover:text-sky-200"
            >
              {topic.label}
            </button>
          ))}
        </div>

        {/* Transcript */}
        <div className="flex flex-1 flex-col justify-between gap-4 rounded-lg border border-border/80 bg-[#0a0f1a]/90 p-4 backdrop-blur-md">
          <div
            aria-live="polite"
            className="max-h-[420px] space-y-3 overflow-y-auto pr-1"
          >
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={
                  msg.role === "user"
                    ? "ml-auto max-w-xl rounded-lg border border-sky-400/30 bg-sky-500/15 px-3.5 py-2.5 text-sm text-slate-100"
                    : "mr-auto max-w-2xl rounded-lg border border-border/80 bg-[#0e1525] px-3.5 py-2.5 text-sm leading-relaxed text-slate-200"
                }
              >
                <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] tracking-wider text-slate-400 uppercase">
                  <MessageSquare className="size-3" aria-hidden="true" />
                  {msg.role === "user" ? "Operator Query" : "AstroClear Guide"}
                </div>
                <p>{msg.text}</p>
              </div>
            ))}
          </div>

          <form onSubmit={handleSend} className="flex gap-2 border-t border-border/70 pt-3">
            <label htmlFor="assistant-query-input" className="sr-only">
              Ask a question about FITS processing
            </label>
            <input
              id="assistant-query-input"
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder="Ask about FITS calibration, background models, trail removal, or Tiny U-Net…"
              className="flex-1 rounded-md border border-border bg-[#070a10] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500"
            />
            <Button
              type="submit"
              className="h-9 bg-sky-400 px-4 font-semibold text-slate-950 hover:bg-sky-300"
            >
              <Send className="mr-1.5 size-3.5" aria-hidden="true" />
              Ask
            </Button>
          </form>
        </div>
      </div>
    </div>
  );
}
