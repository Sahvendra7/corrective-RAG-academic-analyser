"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Ellipsis } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "@/components/ui/dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { RingIcon } from "@/components/rings/StageRing";
import { api } from "@/lib/api";
import type { Session } from "@/lib/types";

function dayLabel(iso: string, today = new Date()): string {
  const d = new Date(iso);
  const days = Math.round((new Date(today.toDateString()).getTime() - new Date(d.toDateString()).getTime()) / 86_400_000);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  return d.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

function groupByDay(sessions: Session[]): [string, Session[]][] {
  const groups = new Map<string, Session[]>();
  for (const s of sessions) {
    const label = dayLabel(s.updated_at);
    groups.set(label, [...(groups.get(label) ?? []), s]);
  }
  return [...groups];
}

export function ChatsSidebar({
  currentId,
  onNavigate,
  onNewChat,
  onDeleted,
  onOpenNotebook,
}: {
  currentId: string | null;
  onNavigate: () => void;
  onNewChat: () => void;
  onDeleted: (id: string) => void;
  onOpenNotebook: () => void;
}) {
  const qc = useQueryClient();
  const sessions = useQuery({ queryKey: ["sessions"], queryFn: api.sessions });
  const notes = useQuery({ queryKey: ["notes", "all", ""], queryFn: () => api.notes() });
  const [renaming, setRenaming] = useState<Session | null>(null);
  const [deleting, setDeleting] = useState<Session | null>(null);
  const [title, setTitle] = useState("");

  const rename = useMutation({
    mutationFn: ({ id, title }: { id: string; title: string }) => api.renameSession(id, title),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["sessions"] }),
    onError: (e) => toast.error(e.message),
  });
  const remove = useMutation({
    mutationFn: (id: string) => api.deleteSession(id),
    onSuccess: (_, id) => {
      qc.invalidateQueries({ queryKey: ["sessions"] });
      onDeleted(id);
    },
    onError: (e) => toast.error(e.message),
  });

  const n = notes.data?.length ?? 0;
  return (
    <nav aria-label="Chats" className="flex h-full flex-col gap-1 px-3 py-4">
      <Button variant="outline" className="mb-3 justify-start gap-2.5 rounded-md border-line bg-transparent" onClick={onNewChat}>
        <RingIcon />
        New chat
      </Button>

      <div className="-mx-1 flex-1 overflow-y-auto px-1">
        {sessions.isPending && <p className="px-2.5 text-sm text-muted">Loading chats…</p>}
        {sessions.isError && <p className="px-2.5 text-sm text-muted">Chats could not be loaded. {sessions.error.message}</p>}
        {sessions.data?.length === 0 && <p className="px-2.5 text-sm text-muted">Your chats will appear here.</p>}
        {groupByDay(sessions.data ?? []).map(([label, items]) => (
          <div key={label}>
            <h3 className="mx-2.5 mt-3 mb-1 text-xs font-normal text-muted">{label}</h3>
            {items.map((s) => (
              <div key={s.id} className="group flex items-center rounded-sm aria-[current=page]:bg-[#22304c]" aria-current={s.id === currentId ? "page" : undefined}>
                <Link
                  href={`/?chat=${s.id}`}
                  onClick={onNavigate}
                  className="min-w-0 flex-1 truncate rounded-sm px-2.5 py-1.5 text-sm opacity-80 group-aria-[current=page]:opacity-100 hover:opacity-100"
                >
                  {s.title}
                </Link>
                <DropdownMenu>
                  <DropdownMenuTrigger
                    render={<Button variant="ghost" size="icon-sm" aria-label={`Options for ${s.title}`} className="text-muted opacity-60 hover:opacity-100 focus-visible:opacity-100" />}
                  >
                    <Ellipsis />
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end">
                    <DropdownMenuItem
                      onClick={() => {
                        setTitle(s.title);
                        setRenaming(s);
                      }}
                    >
                      Rename
                    </DropdownMenuItem>
                    <DropdownMenuItem variant="destructive" onClick={() => setDeleting(s)}>
                      Delete
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
              </div>
            ))}
          </div>
        ))}
      </div>

      <button type="button" onClick={onOpenNotebook} className="mt-2 flex items-center gap-2.5 rounded-sm px-2.5 py-2 text-left text-sm hover:bg-[#22304c]">
        <RingIcon />
        Notebook, {n} {n === 1 ? "note" : "notes"}
      </button>

      <Dialog open={!!renaming} onOpenChange={(o) => !o && setRenaming(null)}>
        <DialogContent>
          <form
            className="grid gap-4"
            onSubmit={(e) => {
              e.preventDefault();
              if (renaming && title.trim()) rename.mutate({ id: renaming.id, title: title.trim() });
              setRenaming(null);
            }}
          >
            <DialogTitle>Rename chat</DialogTitle>
            <Input aria-label="Chat title" value={title} maxLength={80} onChange={(e) => setTitle(e.target.value)} autoFocus />
            <DialogFooter>
              <Button type="submit" disabled={!title.trim()}>
                Save
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <Dialog open={!!deleting} onOpenChange={(o) => !o && setDeleting(null)}>
        <DialogContent>
          <DialogTitle>Delete “{deleting?.title}”?</DialogTitle>
          <DialogDescription>The chat and its answers are removed. Notes taken from it stay in your notebook.</DialogDescription>
          <DialogFooter>
            <Button variant="ghost" onClick={() => setDeleting(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              onClick={() => {
                if (deleting) remove.mutate(deleting.id);
                setDeleting(null);
              }}
            >
              Delete chat
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </nav>
  );
}
