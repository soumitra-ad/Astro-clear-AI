import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { HeroSection } from "@/components/landing/HeroSection";
import { FeatureOverview } from "@/components/landing/FeatureOverview";
import { WorkflowSection } from "@/components/landing/WorkflowSection";
import { ScientificIntegritySection } from "@/components/landing/ScientificIntegritySection";

export default function HomePage() {
  return (
    <div className="flex min-h-screen flex-col">
      <Navbar />
      <main id="main-content" className="flex-1">
        <HeroSection />
        <FeatureOverview />
        <WorkflowSection />
        <ScientificIntegritySection />
      </main>
      <Footer />
    </div>
  );
}
