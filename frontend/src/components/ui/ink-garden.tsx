"use client";

import { useEffect, useRef, useState } from "react";

const INK_GARDEN_VIDEO_SRC =
  "https://assets.21st.dev/ascii-recipes/videos/user_2nElBLvklOKlAURm6W1PTu6yYFh/1783480439402-s9x8y4.mp4";
const INK_GARDEN_POSTER_SRC =
  "https://assets.21st.dev/ascii-recipes/thumbnails/user_2nElBLvklOKlAURm6W1PTu6yYFh/543723c1-e472-4bcb-a82c-f111951a295c.jpg";

export interface AsciiArtProps {
  className?: string;
  paused?: boolean;
}

export function AsciiArt({ className, paused = false }: AsciiArtProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(
    () => typeof window !== "undefined" && !("IntersectionObserver" in window),
  );
  const [reducedMotion, setReducedMotion] = useState(false);
  const [videoFailed, setVideoFailed] = useState(false);

  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const syncPreference = () => setReducedMotion(mediaQuery.matches);
    syncPreference();
    mediaQuery.addEventListener("change", syncPreference);
    return () => mediaQuery.removeEventListener("change", syncPreference);
  }, []);

  useEffect(() => {
    const node = containerRef.current;
    if (!node || !("IntersectionObserver" in window)) return;

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setInView(true);
          observer.disconnect();
        }
      },
      { rootMargin: "200px" },
    );

    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (paused || reducedMotion || videoFailed || !inView) {
      video.pause();
      return;
    }

    const playPromise = video.play();
    if (playPromise !== undefined) {
      playPromise.catch(() => {
        // Autoplay may be blocked by browser energy-saving policy; poster remains visible.
      });
    }
  }, [paused, reducedMotion, videoFailed, inView]);

  const shouldRenderStaticPoster = paused || reducedMotion || videoFailed || !inView;

  return (
    <div
      ref={containerRef}
      className={className}
      style={{ position: "relative", width: "100%", height: "100%", overflow: "hidden" }}
    >
      {shouldRenderStaticPoster ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={INK_GARDEN_POSTER_SRC}
          alt="Ink Garden — animated ASCII art static poster"
          width={1280}
          height={720}
          loading="lazy"
          decoding="async"
          className="pointer-events-none select-none"
          style={{
            display: "block",
            width: "100%",
            height: "100%",
            objectFit: "cover",
          }}
        />
      ) : (
        <video
          ref={videoRef}
          className="pointer-events-none select-none"
          src={INK_GARDEN_VIDEO_SRC}
          poster={INK_GARDEN_POSTER_SRC}
          width={1280}
          height={720}
          preload="metadata"
          autoPlay
          loop
          muted
          playsInline
          aria-label="Ink Garden — animated ASCII art"
          onError={() => setVideoFailed(true)}
          style={{
            display: "block",
            width: "100%",
            height: "100%",
            objectFit: "cover",
          }}
        />
      )}
    </div>
  );
}
