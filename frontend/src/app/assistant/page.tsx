import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { AssistantWorkspace } from "@/components/assistant/AssistantWorkspace";

export default function AssistantPage() {
  return (
    <div className="flex min-h-screen flex-col">
      <Navbar />
      <main id="main-content" className="flex flex-1 flex-col">
        <AssistantWorkspace />
      </main>
      <Footer />
    </div>
  );
}
