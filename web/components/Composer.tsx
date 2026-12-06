"use client";

import { useState } from "react";
import { Dock } from "@/components/rings/Dock";
import { Button } from "@/components/ui/button";

export function Composer({ disabled, onSend, dock }: { disabled: boolean; onSend: (query: string) => void; dock: { count: number; flash: number } }) {
  const [value, setValue] = useState("");
  return (
    <form
      className="mx-4 mb-6 flex items-center gap-2.5 rounded-[14px] border border-line bg-[#152036] py-2.5 pr-2.5 pl-4 min-[900px]:mx-[max(32px,8%)]"
      onSubmit={(e) => {
        e.preventDefault();
        const q = value.trim();
        if (!q || disabled) return;
        onSend(q);
        setValue("");
      }}
    >
      <Dock count={dock.count} flash={dock.flash} />
      <input
        aria-label="Ask a question"
        placeholder="Ask a question or a follow-up"
        className="min-w-0 flex-1 bg-transparent text-paper outline-none placeholder:text-muted disabled:opacity-60"
        value={value}
        disabled={disabled}
        maxLength={2000}
        onChange={(e) => setValue(e.target.value)}
      />
      <Button type="submit" disabled={disabled || !value.trim()} className="rounded-md px-3.5 font-semibold">
        Ask
      </Button>
    </form>
  );
}
