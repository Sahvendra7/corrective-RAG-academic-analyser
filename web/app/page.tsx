import { Button } from "@/components/ui/button";

export default function Home() {
  return (
    <div className="grid h-full grid-cols-[16rem_1fr_20rem]">
      <nav aria-label="Chats" className="flex flex-col gap-3 border-r border-line bg-panel p-3">
        <Button>New chat</Button>
      </nav>
      <main className="flex flex-col p-6">
        <h1 className="font-serif text-2xl">Paper notebook</h1>
      </main>
      <aside aria-label="Notes" className="border-l border-line bg-panel p-3">
        <h2 className="text-sm text-muted">Notes</h2>
      </aside>
    </div>
  );
}
