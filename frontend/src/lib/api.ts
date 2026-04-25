/**
 * Type-safe API client for the Learning Companion backend.
 * Uses the Next.js rewrite proxy — no CORS issues, no credentials exposed client-side.
 */

export type KnowledgeLevel = "beginner" | "intermediate" | "advanced";
export type LearningStyle = "example" | "conceptual" | "visual";

export interface UserProfile {
  user_id: string;
  display_name: string;
  knowledge_level: KnowledgeLevel;
  learning_style: LearningStyle;
  topics_studied: string[];
  topics_struggling: string[];
}

export interface ChatRequest {
  session_id: string;
  user_id: string;
  message: string;
  topic?: string;
}

export interface ProgressData {
  user_id: string;
  topics_completed: string[];
  current_level: KnowledgeLevel;
  total_sessions: number;
  understanding_trend: number[];
}

const BASE = "/api";

export async function createUser(
  userId: string,
  displayName: string,
  level: KnowledgeLevel,
  style: LearningStyle
): Promise<{ user_id: string; status: string }> {
  const res = await fetch(`${BASE}/users`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      display_name: displayName,
      knowledge_level: level,
      learning_style: style,
    }),
  });
  if (!res.ok && res.status !== 409) throw new Error(`Create user failed: ${res.status}`);
  return res.json();
}

export async function getProgress(userId: string): Promise<ProgressData> {
  const res = await fetch(`${BASE}/users/${userId}/progress`);
  if (!res.ok) throw new Error(`Progress fetch failed: ${res.status}`);
  return res.json();
}

/**
 * Stream chat tokens via Server-Sent Events.
 * Calls onToken for each partial token, onDone when the stream ends.
 */
export async function streamChat(
  req: ChatRequest,
  onToken: (token: string) => void,
  onDone: () => void,
  onError: (err: string) => void
): Promise<void> {
  try {
    const res = await fetch(`${BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });

    if (!res.ok) {
      const data = await res.json().catch(() => ({ detail: "Request failed" }));
      onError(data.detail ?? `HTTP ${res.status}`);
      return;
    }

    const reader = res.body!.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const chunk = decoder.decode(value, { stream: true });
      for (const line of chunk.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const token = line.slice(6);
        if (token === "[DONE]") { onDone(); return; }
        onToken(token);
      }
    }
    onDone();
  } catch (err) {
    onError(err instanceof Error ? err.message : "Network error");
  }
}
