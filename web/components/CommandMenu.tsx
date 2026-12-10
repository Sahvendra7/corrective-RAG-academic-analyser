"use client";

import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Command, CommandDialog, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { api } from "@/lib/api";

export function CommandMenu({ onOpenChat, onOpenNote }: { onOpenChat: (id: string) => void; onOpenNote: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const sessions = useQuery({ queryKey: ["sessions"], queryFn: api.sessions });
  const notes = useQuery({ queryKey: ["notes", "all", ""], queryFn: () => api.notes() });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const pick = (fn: () => void) => {
    setOpen(false);
    fn();
  };

  return (
    <CommandDialog open={open} onOpenChange={setOpen} title="Search" description="Find a chat or a note">
      <Command>
      <CommandInput placeholder="Search chats and notes" />
      <CommandList>
        <CommandEmpty>Nothing matches. Try another word.</CommandEmpty>
        <CommandGroup heading="Chats">
          {sessions.data?.map((s) => (
            <CommandItem key={s.id} value={`chat ${s.id} ${s.title}`} onSelect={() => pick(() => onOpenChat(s.id))}>
              {s.title}
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading="Notes">
          {notes.data?.map((n) => (
            <CommandItem key={n.id} value={`note ${n.id} ${n.title} ${n.body}`} onSelect={() => pick(() => onOpenNote(n.id))}>
              {n.title}
            </CommandItem>
          ))}
        </CommandGroup>
      </CommandList>
      </Command>
    </CommandDialog>
  );
}
