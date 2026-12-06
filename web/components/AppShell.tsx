"use client";

import { Menu, NotebookText } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useState } from "react";
import { ChatView } from "@/components/ChatView";
import { ChatsSidebar } from "@/components/ChatsSidebar";
import { CommandMenu } from "@/components/CommandMenu";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";

export type NotesTab = "chat" | "all";

export function AppShell() {
  const router = useRouter();
  const pathname = usePathname();
  const chatId = useSearchParams().get("chat");
  const [chatsOpen, setChatsOpen] = useState(false);
  const [notesOpen, setNotesOpen] = useState(false);
  const [notesTab, setNotesTab] = useState<NotesTab>("chat");
  const [openNoteId, setOpenNoteId] = useState<string | null>(null);

  const goToChat = useCallback(
    (id: string | null) => {
      router.replace(id ? `${pathname}?chat=${id}` : pathname);
      setChatsOpen(false);
    },
    [router, pathname],
  );
  const openNotebook = useCallback(() => {
    setNotesTab("all");
    setNotesOpen(true);
    setChatsOpen(false);
  }, []);
  const openNote = useCallback((id: string) => {
    setNotesTab("all");
    setOpenNoteId(id);
    setNotesOpen(true);
  }, []);

  const sidebar = <ChatsSidebar currentId={chatId} onNavigate={() => setChatsOpen(false)} onNewChat={() => goToChat(null)} onDeleted={(id) => id === chatId && goToChat(null)} onOpenNotebook={openNotebook} />;
  const notes = (
    <section aria-label="Notes" className="flex h-full flex-col gap-3 p-4" data-tab={notesTab} data-open-note={openNoteId ?? ""}>
      <h2 className="text-sm text-muted">Notes</h2>
    </section>
  );

  return (
    <div className="grid h-dvh grid-rows-[auto_1fr] min-[900px]:grid-cols-[232px_1fr_330px] min-[900px]:grid-rows-1">
      <header className="flex items-center justify-between border-b border-line px-3 py-2 min-[900px]:hidden">
        <Button variant="ghost" size="icon" aria-label="Open chats" onClick={() => setChatsOpen(true)}>
          <Menu />
        </Button>
        <span aria-hidden className="font-serif text-lg">Paper notebook</span>
        <Button variant="ghost" size="icon" aria-label="Open notes" onClick={() => setNotesOpen(true)}>
          <NotebookText />
        </Button>
      </header>
      <div className="hidden border-r border-line bg-panel min-[900px]:block">{sidebar}</div>
      <ChatView chatId={chatId} onSession={goToChat} onOpenNote={openNote} />
      <aside className="hidden border-l border-line bg-panel min-[900px]:block">{notes}</aside>

      <Sheet open={chatsOpen} onOpenChange={setChatsOpen}>
        <SheetContent side="left" className="w-[280px] bg-panel p-0 min-[900px]:hidden">
          <SheetTitle className="sr-only">Chats</SheetTitle>
          {sidebar}
        </SheetContent>
      </Sheet>
      <Sheet open={notesOpen} onOpenChange={setNotesOpen}>
        <SheetContent side="right" className="w-[330px] bg-panel p-0 min-[900px]:hidden">
          <SheetTitle className="sr-only">Notes</SheetTitle>
          {notes}
        </SheetContent>
      </Sheet>
      <CommandMenu onOpenChat={goToChat} onOpenNote={openNote} />
    </div>
  );
}
