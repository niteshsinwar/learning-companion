"use client";

import { useState, useRef, useCallback, useEffect } from "react";
import { createUser, streamChat, getProgress } from "@/lib/api";
import type { KnowledgeLevel, LearningStyle } from "@/lib/api";

// Stable client-side IDs — persisted in sessionStorage so refreshes keep context
function getOrCreate(key: string, gen: () => string): string {
  if (typeof window === "undefined") return gen();
  const existing = sessionStorage.getItem(key);
  if (existing) return existing;
  const val = gen();
  sessionStorage.setItem(key, val);
  return val;
}

type Message = { role: "user" | "ai"; text: string; id: string };

const TOPICS = [
  "variables", "functions", "loops", "classes",
  "recursion", "algorithms", "machine learning",
];

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      role: "ai",
      text: "Welcome! I'm your personalised Learning Companion, powered by Google Gemini ✦\n\nTell me what you'd like to learn, or pick a topic below.",
    },
  ]);
  const [input, setInput] = useState("");
  const [selectedTopic, setSelectedTopic] = useState<string | null>(null);
  const [level, setLevel] = useState<KnowledgeLevel>("beginner");
  const [style, setStyle] = useState<LearningStyle>("example");
  const [isStreaming, setIsStreaming] = useState(false);
  const [understanding, setUnderstanding] = useState(50);
  const [error, setError] = useState<string | null>(null);
  const [profileReady, setProfileReady] = useState(false);

  const logRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const liveRef = useRef<HTMLDivElement>(null);

  const userId = useCallback(
    () => getOrCreate("lc_uid", () => "user_" + Math.random().toString(36).slice(2, 10)),
    []
  );
  const sessionId = useCallback(
    () => getOrCreate("lc_sid", () => "sess_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6)),
    []
  );

  // Scroll chat to bottom when new messages arrive
  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  async function ensureProfile() {
    if (profileReady) return;
    try {
      await createUser(userId(), "Learner", level, style);
      setProfileReady(true);
    } catch {
      /* Non-fatal — backend creates a default profile on first chat */
    }
  }

  async function sendMessage() {
    const text = input.trim();
    if (!text || isStreaming) return;
    await ensureProfile();

    const userMsg: Message = { id: Date.now().toString(), role: "user", text };
    const aiMsgId = (Date.now() + 1).toString();
    setMessages((prev) => [...prev, userMsg, { id: aiMsgId, role: "ai", text: "" }]);
    setInput("");
    setIsStreaming(true);
    setError(null);

    let accumulated = "";

    await streamChat(
      { session_id: sessionId(), user_id: userId(), message: text, topic: selectedTopic ?? undefined },
      (token) => {
        accumulated += token;
        setMessages((prev) =>
          prev.map((m) => (m.id === aiMsgId ? { ...m, text: accumulated } : m))
        );
      },
      async () => {
        setIsStreaming(false);
        if (liveRef.current) liveRef.current.textContent = accumulated;
        inputRef.current?.focus();

        // Refresh progress asynchronously
        try {
          const prog = await getProgress(userId());
          const trend = prog.understanding_trend;
          if (trend.length > 0) setUnderstanding(Math.round(trend[trend.length - 1] * 100));
          setLevel(prog.current_level);
        } catch { /* non-critical */ }
      },
      (err) => {
        setIsStreaming(false);
        setError(err);
        setMessages((prev) => prev.filter((m) => m.id !== aiMsgId));
      }
    );
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  return (
    <>
      {/* WCAG 2.4.1 — skip navigation */}
      <a href="#chat-input" className="skip-link">Skip to message input</a>

      {/* Screen-reader live region — announces AI responses without moving focus */}
      <div ref={liveRef} aria-live="polite" aria-atomic className="sr-only" />

      <div style={{ display: "grid", gridTemplateColumns: "260px 1fr", height: "100svh" }}>

        {/* ── Sidebar ──────────────────────────────────────────────── */}
        <aside
          aria-label="Learning settings and progress"
          style={{
            background: "var(--color-surface)",
            borderRight: "1px solid var(--color-border)",
            padding: "16px",
            display: "flex",
            flexDirection: "column",
            gap: "20px",
            overflowY: "auto",
          }}
        >
          <div>
            <h2 style={{ fontSize: ".8rem", fontWeight: 700, textTransform: "uppercase",
                         letterSpacing: ".05em", color: "var(--color-text-muted)", marginBottom: 8 }}>
              Profile
            </h2>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <label htmlFor="level-select" style={{ fontSize: ".85rem", fontWeight: 500 }}>
                Starting level
              </label>
              <select
                id="level-select"
                value={level}
                onChange={(e) => { setLevel(e.target.value as KnowledgeLevel); setProfileReady(false); }}
                style={{ padding: "6px 8px", borderRadius: 8, border: "1px solid var(--color-border)",
                         background: "var(--color-bg)", color: "var(--color-text)", fontSize: ".875rem" }}
                aria-describedby="level-hint"
              >
                <option value="beginner">Beginner</option>
                <option value="intermediate">Intermediate</option>
                <option value="advanced">Advanced</option>
              </select>
              <span id="level-hint" className="sr-only">
                The AI automatically adjusts this as you learn
              </span>

              <label htmlFor="style-select" style={{ fontSize: ".85rem", fontWeight: 500 }}>
                Learning style
              </label>
              <select
                id="style-select"
                value={style}
                onChange={(e) => { setStyle(e.target.value as LearningStyle); setProfileReady(false); }}
                style={{ padding: "6px 8px", borderRadius: 8, border: "1px solid var(--color-border)",
                         background: "var(--color-bg)", color: "var(--color-text)", fontSize: ".875rem" }}
              >
                <option value="example">Example-first</option>
                <option value="conceptual">Concept-first</option>
                <option value="visual">Visual / Analogies</option>
              </select>
            </div>
          </div>

          <div>
            <h2 style={{ fontSize: ".8rem", fontWeight: 700, textTransform: "uppercase",
                         letterSpacing: ".05em", color: "var(--color-text-muted)", marginBottom: 8 }}>
              Understanding
            </h2>
            <div
              role="progressbar"
              aria-valuenow={understanding}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`Current understanding score: ${understanding}%`}
              style={{ background: "var(--color-border)", borderRadius: 99, height: 8, overflow: "hidden" }}
            >
              <div
                style={{
                  height: "100%",
                  borderRadius: 99,
                  background: "var(--color-primary)",
                  width: `${understanding}%`,
                  transition: "width .4s ease",
                }}
              />
            </div>
            <p style={{ fontSize: ".8rem", color: "var(--color-text-muted)", marginTop: 4 }}>
              {understanding}% · Level: <strong>{level}</strong>
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: ".8rem", fontWeight: 700, textTransform: "uppercase",
                         letterSpacing: ".05em", color: "var(--color-text-muted)", marginBottom: 8 }}>
              Topics
            </h2>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }} role="list"
                 aria-label="Available learning topics">
              {TOPICS.map((t) => (
                <button
                  key={t}
                  role="listitem"
                  aria-pressed={selectedTopic === t}
                  onClick={() => {
                    setSelectedTopic(selectedTopic === t ? null : t);
                    inputRef.current?.focus();
                  }}
                  style={{
                    padding: "4px 10px",
                    borderRadius: 99,
                    fontSize: ".78rem",
                    fontWeight: 500,
                    cursor: "pointer",
                    border: "1px solid transparent",
                    background: selectedTopic === t ? "var(--color-primary)" : "var(--color-ai-bubble)",
                    color: selectedTopic === t ? "#fff" : "var(--color-primary)",
                    transition: "background .15s",
                  }}
                >
                  {t.charAt(0).toUpperCase() + t.slice(1)}
                </button>
              ))}
            </div>
          </div>
        </aside>

        {/* ── Main chat ─────────────────────────────────────────────── */}
        <main aria-label="Conversation with Learning Companion"
              style={{ display: "flex", flexDirection: "column", overflow: "hidden" }}>

          {/* Chat log */}
          <div
            ref={logRef}
            id="chat-log"
            role="log"
            aria-label="Conversation history"
            style={{ flex: 1, overflowY: "auto", padding: "20px 24px",
                     display: "flex", flexDirection: "column", gap: 14 }}
          >
            {messages.map((msg) => (
              <div
                key={msg.id}
                role="article"
                aria-label={msg.role === "ai" ? "Assistant message" : "Your message"}
                style={{
                  alignSelf: msg.role === "user" ? "flex-end" : "flex-start",
                  maxWidth: "78%",
                  display: "flex",
                  gap: 10,
                  flexDirection: msg.role === "user" ? "row-reverse" : "row",
                }}
              >
                <div
                  aria-hidden
                  style={{
                    width: 34, height: 34,
                    borderRadius: "50%",
                    display: "flex", alignItems: "center", justifyContent: "center",
                    background: msg.role === "ai" ? "var(--color-primary)" : "#e8f5e9",
                    color: msg.role === "ai" ? "#fff" : "#1b5e20",
                    flexShrink: 0, fontSize: "1rem",
                  }}
                >
                  {msg.role === "ai" ? "✦" : "🧑"}
                </div>
                <div
                  style={{
                    padding: "12px 16px",
                    borderRadius: "var(--radius)",
                    fontSize: ".925rem",
                    lineHeight: 1.6,
                    whiteSpace: "pre-wrap",
                    background: msg.role === "ai" ? "var(--color-ai-bubble)" : "var(--color-primary)",
                    color: msg.role === "ai" ? "var(--color-text)" : "#fff",
                    borderBottomLeftRadius: msg.role === "ai" ? 4 : undefined,
                    borderBottomRightRadius: msg.role === "user" ? 4 : undefined,
                  }}
                >
                  {msg.text || (msg.role === "ai" && isStreaming ? "▋" : "")}
                </div>
              </div>
            ))}
          </div>

          {/* Error toast */}
          {error && (
            <div role="alert" aria-live="assertive"
                 style={{ margin: "0 20px 4px", padding: "8px 14px",
                          background: "#c5221f", color: "#fff", borderRadius: 8,
                          fontSize: ".85rem", fontWeight: 500 }}>
              {error}
            </div>
          )}

          {/* Input bar */}
          <div
            id="chat-input"
            role="region"
            aria-label="Message input"
            style={{ padding: "14px 20px", background: "var(--color-surface)",
                     borderTop: "1px solid var(--color-border)",
                     display: "flex", gap: 10, alignItems: "flex-end" }}
          >
            <label htmlFor="user-textarea" className="sr-only">Type your message</label>
            <textarea
              id="user-textarea"
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={selectedTopic ? `Ask me about ${selectedTopic}…` : "Ask me anything you want to learn…"}
              maxLength={2000}
              rows={1}
              disabled={isStreaming}
              aria-label="Message input"
              style={{
                flex: 1, resize: "none", minHeight: 44, maxHeight: 160,
                padding: "10px 14px", borderRadius: 22,
                border: "1px solid var(--color-border)",
                background: "var(--color-bg)", color: "var(--color-text)",
                fontSize: ".925rem", lineHeight: 1.5, fontFamily: "inherit",
              }}
            />
            <button
              onClick={sendMessage}
              disabled={!input.trim() || isStreaming}
              aria-label="Send message"
              title="Send (Enter)"
              style={{
                width: 44, height: 44, borderRadius: "50%",
                background: !input.trim() || isStreaming ? "var(--color-border)" : "var(--color-primary)",
                color: "#fff", border: "none", cursor: isStreaming ? "not-allowed" : "pointer",
                display: "flex", alignItems: "center", justifyContent: "center",
                transition: "background .15s",
              }}
            >
              {/* Send icon */}
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden focusable={false}>
                <path d="M2 21l21-9L2 3v7l15 2-15 2v7z" fill="currentColor" />
              </svg>
            </button>
          </div>
        </main>
      </div>
    </>
  );
}
