import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], display: "swap" });

export const metadata: Metadata = {
  title: "Learning Companion — Powered by Gemini",
  description:
    "AI-powered personalised learning assistant. Adapts explanations and difficulty to your level using Google Vertex AI Gemini.",
  themeColor: "#1a73e8",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={inter.className}>
      {/* aria-label on body helps AT users understand page context */}
      <body aria-label="Learning Companion application">{children}</body>
    </html>
  );
}
