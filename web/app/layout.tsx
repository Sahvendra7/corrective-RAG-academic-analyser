import type { Metadata } from "next";
import { Instrument_Sans, Newsreader } from "next/font/google";
import "./globals.css";
import "@/components/rings/rings.css";
import { Providers } from "./providers";

const sans = Instrument_Sans({ variable: "--font-sans", subsets: ["latin"] });
const serif = Newsreader({ variable: "--font-serif", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Paper notebook",
  description: "Ask questions about your arXiv papers and keep notes as you go.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${sans.variable} ${serif.variable} h-full antialiased`}>
      <body className="h-full overflow-hidden bg-ink text-paper">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
