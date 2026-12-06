"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type CSSProperties, type DragEvent } from "react";
import { GoogleAuthProvider, onAuthStateChanged, signInWithPopup, signOut, type User } from "firebase/auth";

import { AppShell } from "@astryxdesign/core/AppShell";
import { SideNav, SideNavCollapseButton, SideNavHeading, SideNavItem, SideNavSection } from "@astryxdesign/core/SideNav";
import { HStack, VStack, StackItem, Layout, LayoutContent } from "@astryxdesign/core/Layout";
import { Divider } from "@astryxdesign/core/Divider";
import { Timestamp } from "@astryxdesign/core/Timestamp";
import { Text, Heading } from "@astryxdesign/core/Text";
import {
  ChatComposer,
  ChatComposerDrawer,
  ChatDictationButton,
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  useSpeechRecognition,
} from "@astryxdesign/core/Chat";
import { Avatar } from "@astryxdesign/core/Avatar";
import { Card } from "@astryxdesign/core/Card";
import { Markdown } from "@astryxdesign/core/Markdown";
import { Section } from "@astryxdesign/core/Section";
import { Citation, type CitationSource } from "@astryxdesign/core/Citation";
import { Token } from "@astryxdesign/core/Token";
import { Tooltip } from "@astryxdesign/core/Tooltip";
import { CodeBlock } from "@astryxdesign/core/CodeBlock";
import { Button } from "@astryxdesign/core/Button";
import { Icon } from "@astryxdesign/core/Icon";
import { Dialog, DialogHeader } from "@astryxdesign/core/Dialog";
import { AlertDialog } from "@astryxdesign/core/AlertDialog";
import { MoreMenu } from "@astryxdesign/core/MoreMenu";
import { DropdownMenu } from "@astryxdesign/core/DropdownMenu";
import { Toolbar } from "@astryxdesign/core/Toolbar";
import { FileInput } from "@astryxdesign/core/FileInput";
import { TextInput } from "@astryxdesign/core/TextInput";
import { CheckboxInput } from "@astryxdesign/core/CheckboxInput";
import { ProgressBar } from "@astryxdesign/core/ProgressBar";
import { List, ListItem } from "@astryxdesign/core/List";
import { EmptyState } from "@astryxdesign/core/EmptyState";
import { Spinner } from "@astryxdesign/core/Spinner";
import { useResizable, ResizeHandle } from "@astryxdesign/core/Resizable";
import { useToast } from "@astryxdesign/core/Toast";
import { useAnimator, useClipboard, useStreamingText } from "@astryxdesign/core/hooks";
import { VisuallyHidden } from "@astryxdesign/core/VisuallyHidden";

import {
  ArchiveBoxArrowDownIcon,
  ArchiveBoxIcon,
  ArrowDownTrayIcon,
  ArrowLeftIcon,
  ArrowRightIcon,
  ArrowLeftEndOnRectangleIcon,
  ArrowRightStartOnRectangleIcon,
  ArrowUturnLeftIcon,
  BookOpenIcon,
  ChatBubbleLeftIcon,
  ChatBubbleLeftRightIcon,
  ClipboardDocumentCheckIcon,
  ClipboardDocumentIcon,
  DocumentPlusIcon,
  DocumentTextIcon,
  EllipsisHorizontalIcon,
  FolderArrowDownIcon,
  FolderIcon,
  FolderOpenIcon,
  FolderPlusIcon,
  EyeIcon,
  MoonIcon,
  PaperClipIcon,
  PencilSquareIcon,
  PlusIcon,
  SparklesIcon,
  SunIcon,
  TrashIcon,
  XMarkIcon,
  MagnifyingGlassIcon,
} from "@heroicons/react/24/outline";

import { firebaseAuth } from "@/lib/firebase";
import { useColorMode } from "./providers";
import Image from "next/image";
import { VisionWrapperCredit } from "@/components/brand/VisionWrapperCredit";
import { AnswerChart, parseChart } from "./AnswerChart";
import { DocumentViewer, type PassageLocation, type PassageTarget } from "@/components/DocumentViewer";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const LOCAL_AUTH_MODE = process.env.NEXT_PUBLIC_AUTH_MODE === "local";
const ACCEPTED_FILES = ".pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain";
const RECENT_LIMIT = 8;
// Chats shown under each project before "Show all".
const PROJECT_CHAT_LIMIT = 5;

// In local mode the backend runs with AUTH_DISABLED and needs no signed-in user.
const canLoadWorkspace = (user: User | null) => LOCAL_AUTH_MODE || Boolean(user);

type DocumentItem = { file_id: string; filename: string; uploaded_at: number; size_bytes: number };
type Source = { filename?: string; chunk_index?: number; similarity_score?: number; citation_number?: number; chunk_id?: string };
type Message = { id: string; type: "user" | "assistant"; content: string; sources?: Source[]; timestamp?: string; isStreaming?: boolean };

// The API stores UTC times without a zone suffix; mark them as UTC so they show in local time.
function utcIso(value?: string) {
  if (!value) return undefined;
  return /[zZ]|[+-]\d\d:?\d\d$/.test(value) ? value : `${value}Z`;
}
type ChatSession = { session_id: string; project_id: string | null; title: string; message_count: number; updated_at: string; is_archived?: boolean };
// The default project is not shown as one: it holds the conversations outside any project.
type Project = { project_id: string; name: string; document_count: number; conversation_count: number; is_archived?: boolean; is_default?: boolean };

// The project last worked in, so a reload opens the same one.
const PROJECT_STORAGE_KEY = "vw-brain-project";
type UploadStep = "reading" | "uploading" | "indexing" | "done";

// Files per upload batch; the server accepts 20 uploads a minute per user.
const MAX_UPLOAD_FILES = 10;
// A folder can hold more: its files upload one after another, up to this many.
const MAX_FOLDER_FILES = 50;
const isSupportedFile = (file: File) => ["pdf", "docx", "txt"].includes(file.name.split(".").pop()?.toLowerCase() || "");
type UploadBatch = { index: number; total: number };
const UPLOAD_STEP_LABEL: Record<UploadStep, string> = {
  reading: "Reading file",
  uploading: "Uploading",
  indexing: "Building the search index",
  done: "Added to library",
};

// ── Frame (from the Astryx ai-chat template) ────────────────────────────────
// Below this width the library panel collapses into a full-screen dialog.
// Shared by the container query and the JS check in openLibrary.
const MOBILE_MAX_WIDTH = 767;

/** Adds spoken words to the end of a draft, with one space between. */
function appendSpoken(draft: string, spoken: string) {
  const words = spoken.trim();
  if (!words) return draft;
  return draft.trim() ? `${draft.trimEnd()} ${words}` : words;
}

/** What to tell someone when voice input fails, by the browser's error code; null says nothing. */
function voiceErrorMessage(error: string): string | null {
  switch (error) {
    case "aborted":
      return null; // Stopped on purpose, such as by sending.
    case "not-allowed":
      return typeof window !== "undefined" && !window.isSecureContext
        ? "Voice input only works on a secure (https) address."
        : "Microphone access is blocked. Allow it from the icon at the left of the address bar, then tap the mic again.";
    case "service-not-allowed":
      return "Voice input isn't available in this browser. Try Chrome, Edge or Safari.";
    case "audio-capture":
      return "No microphone was found. Connect one, then tap the mic again.";
    case "no-speech":
      return "Didn't hear anything. Tap the mic and try again.";
    case "network":
      return "Voice input needs an internet connection. Check it, then tap the mic again.";
    default:
      return "Voice input stopped unexpectedly. Tap the mic to try again.";
  }
}

const root: CSSProperties = {
  height: "100%",
  width: "100%",
  containerType: "inline-size",
  containerName: "workspace",
};
const chatColumn: CSSProperties = { flex: 1, width: "100%", minWidth: 0, height: "100%" };
const chatLayout: CSSProperties = { flex: 1, minHeight: 0 };
// Holds the chat and the question rail that floats over its right edge.
const chatArea: CSSProperties = { flex: 1, minHeight: 0, position: "relative" };
// AppShell sizes itself to the whole viewport; inside the page column it takes the remaining height instead.
const shellFill: CSSProperties = { flex: 1, minHeight: 0, height: "auto" };
// SideNav pads its header block by --spacing-2; tell the full-bleed Divider so it reaches both edges.
const navHeaderBleed = {
  "--container-padding-inline-start": "var(--spacing-2)",
  "--container-padding-inline-end": "var(--spacing-2)",
} as CSSProperties;
const libraryPanelWidthVar = (size: number | string): CSSProperties =>
  ({ "--library-panel-width": typeof size === "number" ? `${size}px` : size }) as CSSProperties;

const WORKSPACE_CSS = `
.vw-resize-handle { display: flex; }
.vw-chat-beside-handle { padding-inline-end: var(--spacing-2); }
.vw-library-panel {
  overflow: hidden;
  display: flex;
  flex-direction: column;
  width: var(--library-panel-width);
  flex-shrink: 0;
}
/* The question rail replaces the chat's own scrollbar. */
.vw-chat-area .astryx-chat-layout { scrollbar-width: none; }
.vw-chat-area .astryx-chat-layout::-webkit-scrollbar { display: none; }
.vw-question-rail {
  position: absolute;
  inset-inline-end: var(--spacing-2);
  top: calc(50% - var(--spacing-16, 4rem));
  transform: translateY(-50%);
  z-index: 1;
}
.vw-question-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  max-height: 50vh;
  overflow-y: auto;
  scrollbar-width: none;
}
.vw-question-list::-webkit-scrollbar { display: none; }
.vw-question-bar {
  display: flex;
  justify-content: flex-end;
  align-items: center;
  padding: var(--spacing-1) var(--spacing-2);
  border: 0;
  background: none;
  cursor: pointer;
}
/* Bars grow with a transform, which animates more smoothly than width. */
.vw-question-bar::before {
  content: "";
  display: block;
  height: 2px;
  width: 18px;
  border-radius: 1px;
  background: var(--color-text-secondary);
  opacity: 0.45;
  transform: scaleX(0.55);
  transform-origin: right center;
  transition:
    transform 320ms cubic-bezier(0.22, 1, 0.36, 1),
    opacity 240ms ease,
    background-color 240ms ease;
}
.vw-question-bar:hover::before,
.vw-question-bar:focus-visible::before { transform: scaleX(0.8); opacity: 0.9; }
.vw-question-bar[aria-current="true"]::before { transform: scaleX(1); opacity: 1; background-color: var(--color-text-primary); }
.vw-question-bar:focus-visible { outline: 2px solid var(--color-accent); outline-offset: -2px; border-radius: var(--radius-element); }
/* One preview card for the whole rail: fades and slides in, then glides between bars. */
.vw-rail-card {
  position: absolute;
  inset-inline-end: calc(100% + var(--spacing-2));
  width: 300px;
  pointer-events: none;
  opacity: 0;
  transform: translate(8px, -50%) scale(0.97);
  transform-origin: right center;
  transition:
    opacity 180ms ease,
    transform 220ms cubic-bezier(0.22, 1, 0.36, 1);
}
.vw-rail-card[data-open="true"] {
  opacity: 1;
  transform: translate(0, -50%) scale(1);
  transition:
    opacity 200ms ease,
    transform 260ms cubic-bezier(0.22, 1, 0.36, 1),
    top 260ms cubic-bezier(0.22, 1, 0.36, 1);
}
/* The composer drawer's collapsible grid sizes its column to the content; let it shrink so
   long document names truncate inside the composer instead of running past it. */
.astryx-chat-composer-drawer > [id] > * { min-width: 0; }
.vw-composer-docs { min-width: 0; max-width: 100%; }
/* The composer as one row, like a messaging app: attach, the text box, then mic and send. The box
   starts one line tall and grows with the question; the buttons stay on its last line. */
.vw-composer > :has(> * > .astryx-chat-composer-input) {
  flex-direction: row;
  align-items: flex-end;
  gap: var(--spacing-1);
  padding-block: var(--spacing-1-5);
  padding-inline: var(--spacing-2);
  border-radius: var(--radius-chat);
}
.vw-composer > :has(> * > .astryx-chat-composer-input) > * { margin: 0; flex-shrink: 0; }
.vw-composer > :has(> * > .astryx-chat-composer-input) > :has(> .astryx-chat-composer-input) {
  flex: 1;
  flex-shrink: 1;
  min-width: 0;
  align-self: center;
  padding-block: var(--spacing-1);
}
.vw-composer .astryx-chat-composer-input { max-height: 40vh; overflow-y: auto; }
/* Library rows: a small tile naming the file type, coral for PDFs, quiet for the rest. */
.vw-file-tile {
  width: var(--spacing-8);
  height: var(--spacing-9);
  flex-shrink: 0;
  border-radius: var(--radius-inner);
  background: var(--color-background-muted);
  color: var(--color-text-secondary);
  box-shadow: inset 0 0 0 1px var(--color-border);
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-semibold);
}
.vw-file-tile[data-kind="pdf"] {
  background: var(--color-accent-muted);
  color: var(--color-text-accent);
  box-shadow: none;
}
.vw-passage-card { white-space: pre-wrap; }
/* Tables in answers (written by the model, and the table view of a chart): a size smaller than
   the prose, tighter cells, and columns that wrap to fit the bubble instead of forcing a scroll. */
.astryx-chat-message-bubble .astryx-table-header-cell,
.astryx-chat-message-bubble .astryx-table-cell {
  font-size: var(--font-size-sm);
  padding-block: var(--spacing-1);
  padding-inline: var(--spacing-2);
}
.astryx-chat-message-bubble .astryx-table-header-cell { --x-minWidth: 8ch !important; }
/* An answer holding a table or chart takes the column's full width, so neither is squeezed. */
.astryx-chat-message-bubble:has(.astryx-table-scroll-wrapper, .vw-answer-chart) { width: 100%; max-width: 100%; }
/* When something in an answer is still wider than the bubble, a hairline scrollbar with no arrows. */
@supports selector(::-webkit-scrollbar) {
  .astryx-chat-message-bubble ::-webkit-scrollbar { width: 2px; height: 2px; }
  .astryx-chat-message-bubble ::-webkit-scrollbar-button { display: none; }
  .astryx-chat-message-bubble ::-webkit-scrollbar-track { background: transparent; }
  .astryx-chat-message-bubble ::-webkit-scrollbar-thumb { background: var(--color-border-control); border-radius: 1px; }
  .astryx-chat-message-bubble :hover::-webkit-scrollbar-thumb { background: var(--color-text-secondary); }
}
@supports not selector(::-webkit-scrollbar) {
  .astryx-chat-message-bubble * { scrollbar-width: thin; scrollbar-color: var(--color-border-control) transparent; }
}
/* Sidebar rows: their buttons appear on hover, on keyboard focus and while their menu is open,
   so labels get the full width the rest of the time. Touch screens have no hover: always shown. */
.astryx-side-nav-item .vw-row-actions { display: none; }
.astryx-side-nav-item:hover .vw-row-actions,
.astryx-side-nav-item:focus-within .vw-row-actions,
.astryx-side-nav-item[data-menu-open] .vw-row-actions,
.vw-row-actions:has([aria-expanded="true"]) { display: flex; }
@media (hover: none) { .astryx-side-nav-item .vw-row-actions { display: flex; } }
@media (pointer: coarse) { .vw-drop-hint { display: none; } }
/* Cited passage viewer: PDF pages on a muted desk, the passage marked in the accent. */
/* Pages run the full width of the panel; a thin muted gap separates them. It still scrolls,
   by wheel, touch and keys, without a visible scrollbar. */
.vw-pdf-viewer { position: relative; min-height: 0; }
.vw-pdf-scroller { background: var(--color-background-muted); scrollbar-width: none; overflow: auto; overscroll-behavior: contain; }
.vw-pdf-scroller::-webkit-scrollbar { display: none; }
.vw-pdf-scroller[data-pan="ready"] { cursor: grab; }
.vw-pdf-scroller[data-pan="active"] { cursor: grabbing; user-select: none; }
/* Pages wider than the panel (zoomed in) start at its left edge so all of them can be scrolled to;
   narrower ones are centred. The bottom space keeps the last page clear of the zoom bar. */
.vw-pdf-pages { width: max-content; min-width: 100%; padding-block-end: var(--spacing-12); }
/* The zoom bar floats over the bottom of the document. */
.vw-pdf-zoom {
  position: absolute;
  bottom: var(--spacing-3);
  left: 50%;
  transform: translateX(-50%);
  padding: var(--spacing-0-5);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-full);
  background: var(--color-background-popover);
  box-shadow: var(--shadow-med);
}
.vw-pdf-zoom .astryx-button { border-radius: var(--radius-full); }
.vw-pdf-page {
  position: relative;
  flex-shrink: 0;
  background: white;
  overflow: hidden;
}
.vw-pdf-canvas { display: block; width: 100%; height: 100%; }
/* The whole cited chunk, as a bar in the page margin; the highlight marks the lines that back the claim. */
.vw-pdf-band {
  position: absolute;
  left: 2.5%;
  width: 3px;
  padding: 0;
  border-radius: 2px;
  background: var(--color-accent);
  opacity: 0.55;
  pointer-events: none;
}
.vw-pdf-highlight {
  position: absolute;
  padding: 0;
  border-radius: 2px;
  color: transparent;
  background: color-mix(in srgb, var(--color-accent) 32%, transparent);
  mix-blend-mode: multiply;
  pointer-events: none;
  animation: vw-highlight-in 1200ms ease-out;
}
@keyframes vw-highlight-in {
  0%, 35% { background: color-mix(in srgb, var(--color-accent) 65%, transparent); }
}
@media (prefers-reduced-motion: reduce) {
  .vw-pdf-highlight { animation: none; }
}
@media (prefers-reduced-motion: reduce) {
  .vw-question-bar::before, .vw-rail-card, .vw-rail-card[data-open="true"] { transition: opacity 120ms ease; }
}
@container workspace (max-width: ${MOBILE_MAX_WIDTH}px) {
  .vw-question-rail { display: none; }
  .vw-resize-handle { display: none; }
  .vw-chat-beside-handle { padding-inline-end: 0; }
  .vw-library-panel { display: none; }
}
`;

// ── API helpers ─────────────────────────────────────────────────────────────
async function apiRequest(path: string, options: RequestInit = {}, user?: User | null) {
  const headers = new Headers(options.headers);
  if (!(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  if (user) headers.set("Authorization", `Bearer ${await user.getIdToken()}`);
  const response = await fetch(`${API_URL}${path}`, { ...options, headers });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || "The request could not be completed.");
  return body;
}

type StreamEvent = { content?: string; done?: boolean; response?: string; sources?: Source[]; error?: string };

// Streams an answer from the server-sent events endpoint, calling onText with the text so far.
async function askLibrary(
  payload: object,
  user: User | null | undefined,
  onText: (text: string) => void,
): Promise<{ content: string; sources: Source[] }> {
  const headers = new Headers({ "Content-Type": "application/json", Accept: "text/event-stream" });
  if (user) headers.set("Authorization", `Bearer ${await user.getIdToken()}`);
  const response = await fetch(`${API_URL}/rag/search-llm/stream`, { method: "POST", headers, body: JSON.stringify(payload) });
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "The request could not be completed.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let text = "";
  let final: StreamEvent | null = null;
  while (!final) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // Events are separated by a blank line; keep any partial event in the buffer.
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const raw of events) {
      const data = raw.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("");
      if (!data) continue;
      const event = JSON.parse(data) as StreamEvent;
      if (event.error) throw new Error("The assistant could not answer. Please try again.");
      if (event.content) {
        text += event.content;
        onText(text);
      }
      if (event.done) {
        final = event;
        break;
      }
    }
  }
  if (!final) throw new Error("The answer was cut off. Please try again.");
  return { content: final.response ?? text, sources: final.sources ?? [] };
}

function formatBytes(bytes: number) {
  if (!bytes) return "Document";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function cleanAssistantResponse(content: string) {
  return content
    .replace(/^\s*\*\*Direct Answer\*\*\s*:?[ \t]*/i, "")
    .replace(/[【［]\s*(\d+(?:\s*[,，]\s*\d+)*)\s*(?:†\s*L\d+(?:\s*[-–]\s*L?\d+)?)?\s*[】］]/gi, "[$1]");
}

// Prefixes that keep their hyphen when the model joins words with one (pre-fill, self-serve).
const HYPHEN_PREFIXES = new Set([
  "pre", "post", "non", "multi", "self", "sub", "anti", "semi", "cross", "inter", "intra",
  "end", "one", "two", "three", "four", "five", "high", "low", "full", "half", "well",
]);

/**
 * Plain punctuation for answers, including ones saved before the prompt asked for it.
 * The model joins word pairs with special hyphens ("practice‑management", "due‑diligence");
 * those become two words, short or prefix pairs (vw-compliance, e-sign, pre-fill) keep an
 * ordinary hyphen. "**Label** – text" becomes "**Label**: text", number ranges get a hyphen,
 * and any other em or en dash becomes a comma.
 */
// Runs a prose clean-up on the text outside fenced blocks, so chart JSON and code stay intact.
function outsideFences(content: string, tidy: (prose: string) => string) {
  return content
    .split(/(```[\s\S]*?(?:```|$))/g)
    .map((part, index) => (index % 2 ? part : tidy(part)))
    .join("");
}

function tidyAnswer(content: string) {
  return outsideFences(content, tidyProse);
}

function tidyProse(content: string) {
  return content
    .replace(/([\p{L}]+)[‐‑](?=([\p{L}]+))/gu, (_, left: string, right: string) =>
      left.length >= 3 && right.length >= 3 && !HYPHEN_PREFIXES.has(left.toLowerCase())
        ? `${left} `
        : `${left}-`,
    )
    .replace(/[‐‑]/g, "-")
    .replace(/^(\s*)[–—]\s+/gm, "$1- ")
    .replace(/(\*\*[^*\n]+\*\*)[ \t]*[–—][ \t]*/g, "$1: ")
    .replace(/(\d)[ \t]*[–—][ \t]*(\d)/g, "$1-$2")
    .replace(/[ \t]*[–—][ \t]*/g, ", ");
}

// Markdown turns `[n]` markers into citation chips; split grouped `[1, 2]` into `[1][2]`.
function splitCitationGroups(content: string) {
  return outsideFences(content, (prose) => prose.replace(/\[\s*(\d+(?:\s*[,，]\s*\d+)*)\s*\]/g, (_, group: string) =>
    group.split(/[,，]/).map((n) => `[${n.trim()}]`).join(""),
  ));
}

function citationSources(sources?: Source[] | null) {
  const byNumber = new Map<number, CitationSource>();
  const numberedSources = new Set((sources ?? []).map((source) => source.citation_number));
  // Saved conversations come back from the API with `sources: null`.
  (sources ?? []).forEach((source, index) => {
    const number = source.citation_number ?? index + 1;
    // Keep the legacy fallback from taking a number assigned by the backend.
    if (source.citation_number == null && numberedSources.has(number)) return;
    if (!byNumber.has(number)) byNumber.set(number, { title: source.filename || "Document" });
  });
  return byNumber;
}

function errorMessage(error: unknown, fallback: string) {
  return error instanceof Error ? error.message : fallback;
}

// ── Pieces ──────────────────────────────────────────────────────────────────
function CopyAnswerButton({ content }: { content: string }) {
  const { copy, isCopied } = useClipboard({ announce: "Answer copied" });
  const [isHovered, setIsHovered] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const animator = useAnimator(buttonRef);
  const wiggleTimers = useRef<number[]>([]);
  const stopWiggle = () => {
    wiggleTimers.current.forEach((id) => window.clearTimeout(id));
    wiggleTimers.current = [];
  };
  useEffect(() => stopWiggle, []);

  // Hover: the clipboard gives a quick wiggle. Reduce Motion turns these into a fade or nothing.
  // Each step retargets the spring before it settles, so the whole wiggle takes about half a second.
  const wiggle = () => {
    setIsHovered(true);
    if (isCopied) return;
    stopWiggle();
    void animator.animate({ rotate: -24, scale: 1.15 });
    wiggleTimers.current = [
      window.setTimeout(() => void animator.animate({ rotate: 18 }), 150),
      window.setTimeout(() => void animator.animate({ rotate: 0, scale: 1 }), 300),
    ];
  };

  // Copy: squash, then spring back as the check mark appears.
  const handleCopy = () => {
    void copy(content);
    stopWiggle();
    animator.set({ scale: 0.6, rotate: -20 });
    void animator.animate({ scale: 1, rotate: 0 });
  };

  return (
    <Button
      ref={buttonRef}
      label={isCopied ? "Copied" : "Copy answer"}
      variant="ghost"
      size="sm"
      isIconOnly
      // No hover or press fill (Astryx draws it as a background-image overlay): the icon itself reacts instead.
      className="hover:bg-transparent hover:bg-none active:bg-transparent active:bg-none"
      icon={
        <Icon
          icon={isCopied ? ClipboardDocumentCheckIcon : ClipboardDocumentIcon}
          size="sm"
          color={isCopied ? "success" : isHovered ? "primary" : "secondary"}
        />
      }
      onMouseEnter={wiggle}
      onMouseLeave={() => setIsHovered(false)}
      onClick={handleCopy}
    />
  );
}

// Plain-text preview of an answer for the rail's hover card.
function answerPreview(content: string) {
  return tidyAnswer(content)
    .replace(/```[\s\S]*?(?:```|$)/g, "")
    .replace(/\[\d+(?:\s*[,，]\s*\d+)*\]/g, "")
    .replace(/[*_`#>|]+/g, "")
    .replace(/^\s*(?:[-•]|\d+\.)\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim();
}

type RailQuestion = { id: string; question: string; answer: string; documents: string[] };

// Unique document names an answer cited, in citation order.
function citedDocuments(sources?: Source[] | null) {
  return [...new Set((sources ?? []).map((source) => source.filename).filter((name): name is string => Boolean(name)))];
}

// A rail of short bars, one per question, in place of the chat scrollbar. The bar for the question
// in view is longer; hovering shows the question and the start of its answer; clicking scrolls to it.
function QuestionRail({ questions, areaRef }: { questions: RailQuestion[]; areaRef: React.RefObject<HTMLElement | null> }) {
  const [activeIndex, setActiveIndex] = useState(0);

  const getScroller = useCallback(() => areaRef.current?.querySelector<HTMLElement>(".astryx-chat-layout") ?? null, [areaRef]);
  const getQuestionNodes = (scroller: HTMLElement) => [...scroller.querySelectorAll<HTMLElement>('article[data-sender="user"]')];

  useEffect(() => {
    const scroller = getScroller();
    if (!scroller) return;
    const update = () => {
      const nodes = getQuestionNodes(scroller);
      if (!nodes.length) return;
      const atBottom = scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 4;
      if (atBottom) return setActiveIndex(nodes.length - 1);
      // The question in view is the last one whose top has passed a line a third of the way down.
      const line = scroller.getBoundingClientRect().top + scroller.clientHeight / 3;
      let index = 0;
      nodes.forEach((node, i) => {
        if (node.getBoundingClientRect().top <= line) index = i;
      });
      setActiveIndex(index);
    };
    update();
    scroller.addEventListener("scroll", update, { passive: true });
    return () => scroller.removeEventListener("scroll", update);
  }, [getScroller, questions.length]);

  const goTo = (index: number) => {
    const scroller = getScroller();
    const node = scroller && getQuestionNodes(scroller)[index];
    if (!scroller || !node) return;
    const top = node.getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop - 16;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    scroller.scrollTo({ top, behavior: reduceMotion ? "auto" : "smooth" });
    setActiveIndex(index);
  };

  // Preview card: `preview` holds the bar it points at (kept while fading out), `isPreviewOpen` shows it.
  // A short delay before opening avoids flashing the card while the pointer passes over the rail.
  const navRef = useRef<HTMLElement>(null);
  const [preview, setPreview] = useState<{ index: number; top: number } | null>(null);
  const [isPreviewOpen, setIsPreviewOpen] = useState(false);
  const openTimer = useRef<number | undefined>(undefined);
  const closeTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => { window.clearTimeout(openTimer.current); window.clearTimeout(closeTimer.current); }, []);

  const showPreview = (index: number, bar: HTMLElement) => {
    const nav = navRef.current;
    if (!nav) return;
    window.clearTimeout(closeTimer.current);
    const barRect = bar.getBoundingClientRect();
    const top = barRect.top + barRect.height / 2 - nav.getBoundingClientRect().top;
    setPreview({ index, top });
    if (!isPreviewOpen) {
      window.clearTimeout(openTimer.current);
      openTimer.current = window.setTimeout(() => setIsPreviewOpen(true), 90);
    }
  };
  const hidePreview = () => {
    window.clearTimeout(openTimer.current);
    closeTimer.current = window.setTimeout(() => setIsPreviewOpen(false), 140);
  };

  if (!questions.length) return null;
  const shown = preview ? questions[preview.index] : undefined;
  return (
    <nav ref={navRef} aria-label="Questions in this conversation" className="vw-question-rail">
      <ul className="vw-question-list" onScroll={() => setIsPreviewOpen(false)}>
        {questions.map((item, index) => (
          <li key={item.id}>
            <button
              type="button"
              className="vw-question-bar"
              aria-label={`Go to question ${index + 1}: ${item.question}`}
              aria-current={index === activeIndex ? "true" : undefined}
              onClick={() => goTo(index)}
              onMouseEnter={(event) => showPreview(index, event.currentTarget)}
              onMouseLeave={hidePreview}
              onFocus={(event) => showPreview(index, event.currentTarget)}
              onBlur={hidePreview}
            />
          </li>
        ))}
      </ul>
      {/* Visual only: each bar already names its question for assistive technology. */}
      <Card
        aria-hidden
        elevation="med"
        padding={3}
        className="vw-rail-card"
        data-open={isPreviewOpen && shown ? "true" : "false"}
        style={{ top: preview?.top ?? 0 }}
      >
        {shown && (
          <VStack gap={1}>
            <Text weight="semibold" maxLines={1}>{shown.question}</Text>
            {shown.answer && <Text type="supporting" color="secondary" maxLines={3}>{shown.answer}</Text>}
            {/* The documents this answer drew on. */}
            {shown.documents.length > 0 && (
              <VStack gap={0.5} paddingBlockStart={1}>
                {shown.documents.slice(0, 2).map((name) => (
                  <HStack key={name} gap={1} vAlign="center">
                    <Icon icon={DocumentTextIcon} size="sm" color="secondary" />
                    <StackItem size="fill">
                      <Text type="supporting" maxLines={1}>{name}</Text>
                    </StackItem>
                  </HStack>
                ))}
                {shown.documents.length > 2 && (
                  <Text type="supporting" color="secondary">+{shown.documents.length - 2} more</Text>
                )}
              </VStack>
            )}
          </VStack>
        )}
      </Card>
    </nav>
  );
}

// An inline citation number that names its document in an Astryx tooltip instead of the
// browser's own title bubble. Citation always sets `title`, so it is taken off once mounted.
// The tooltip anchors as a sibling: its usual wrapper is a block element, which a paragraph
// may not contain.
// Opens a citation's passage in the library panel; provided per answer. Markdown renumbers
// citations in reading order ([2] [4] shows as 1 2), so it is keyed by the source object
// Markdown hands back, not by the number it shows.
const OpenPassageContext = createContext<((source: CitationSource, shownNumber: number, claim?: string) => void) | null>(null);

/**
 * The sentence of the answer a citation backs: the text of its paragraph or list item up to the
 * citation, without other citation numbers, cut to the last sentence (two if that one is short).
 */
function claimBefore(citation: HTMLElement) {
  const block = citation.closest("li, p, td, th, h1, h2, h3, h4, h5, h6, blockquote") ?? citation.parentElement;
  if (!block) return undefined;
  const range = document.createRange();
  range.setStart(block, 0);
  range.setEndBefore(citation);
  const fragment = range.cloneContents();
  // Citation numbers, and the hidden tooltip descriptions that name each citation's document.
  fragment.querySelectorAll(".astryx-citation, [id$='-description'], [popover], [role='tooltip']").forEach((node) => node.remove());
  // A nested list belongs to its own items, not to this one's claim.
  fragment.querySelectorAll("ul, ol").forEach((node) => node.remove());
  const text = (fragment.textContent ?? "").replace(/\s+/g, " ").trim();
  const sentences = text.split(/(?<=[.!?])\s+/).filter(Boolean);
  if (!sentences.length) return undefined;
  const last = sentences[sentences.length - 1];
  return last.length < 40 && sentences.length > 1 ? `${sentences[sentences.length - 2]} ${last}` : last;
}

function CitedSource({ source, number, variant }: { source: CitationSource; number: number; variant: "label" | "number" }) {
  const openPassage = useContext(OpenPassageContext);
  const anchorRef = useRef<HTMLElement | null>(null);
  const attach = useCallback((element: HTMLElement | null) => {
    element?.removeAttribute("title");
    anchorRef.current = element;
  }, []);
  // A link, so it takes focus and Enter like one; the click opens the passage here instead.
  const citation = openPassage ? (
    <Citation
      ref={attach}
      source={{ ...source, url: `#passage-${number}` }}
      number={number}
      variant={variant}
      onClick={(event: React.MouseEvent<HTMLElement>) => {
        event.preventDefault();
        openPassage(source, number, variant === "number" ? claimBefore(event.currentTarget) : undefined);
      }}
    />
  ) : (
    <Citation ref={attach} source={source} number={number} variant={variant} />
  );
  // A label already shows the document name.
  if (variant === "label") return citation;
  return (
    <>
      {citation}
      <Tooltip
        anchorRef={anchorRef as React.RefObject<HTMLElement>}
        hasHoverIndication={false}
        delay={120}
        content={
          <HStack gap={1} vAlign="center">
            <Icon icon={DocumentTextIcon} size="sm" />
            <Text type="inherit" color="inherit" maxLines={1}>{source.title ?? `Source ${number}`}</Text>
          </HStack>
        }
      />
    </>
  );
}

/** Fenced blocks in answers: ```chart JSON becomes a chart; anything else stays a code block. */
function AnswerCode({ code, language }: { code: string; language?: string }) {
  if (language !== "chart") return <CodeBlock code={code} language={language || "plaintext"} />;
  const spec = parseChart(code);
  if (!spec) {
    // Still streaming in: the JSON is not complete yet.
    if (!code.trim().endsWith("}")) {
      return (
        <HStack gap={2} vAlign="center">
          <Spinner size="sm" />
          <Text type="supporting" color="secondary">Drawing chart…</Text>
        </HStack>
      );
    }
    return null;
  }
  return <AnswerChart spec={spec} />;
}

const markdownComponents = { citation: CitedSource, code: AnswerCode };

function AssistantMessage({
  message, onOpenPassage,
}: { message: Message; onOpenPassage: (source: Source, citation: number, claim?: string) => void }) {
  const sources = citationSources(message.sources);
  const openPassage = (cited: CitationSource, shownNumber: number, claim?: string) => {
    const citation = [...sources].find(([, source]) => source === cited)?.[0];
    if (citation == null) return;
    const list = message.sources ?? [];
    const source = list.find((item, index) => (item.citation_number ?? index + 1) === citation);
    if (source) onOpenPassage(source, shownNumber, claim);
  };
  const sourceRecord = Object.fromEntries([...sources].map(([number, source]) => [String(number), source]));
  // Several cited passages can come from one document: list each document once, under its first citation number.
  const sourceDocuments = [...sources].filter(
    ([, source], index, all) => all.findIndex(([, other]) => other.title === source.title) === index,
  );
  // Reveal streamed text at a steady pace instead of in network-sized bursts. The model often
  // finishes in under a second, so keep revealing until the text has caught up rather than
  // snapping to the end the moment the network stream closes.
  const [isRevealing, setIsRevealing] = useState(Boolean(message.isStreaming));
  const content = tidyAnswer(message.content);
  const displayedText = useStreamingText(content, isRevealing, { speed: "fast" });
  useEffect(() => {
    if (message.isStreaming) setIsRevealing(true);
    else if (displayedText.length >= content.length) setIsRevealing(false);
  }, [message.isStreaming, content.length, displayedText.length]);
  // Time and copy sit at the bottom right of the answer text, once the answer is complete.
  const footer = message.content && !isRevealing ? (
    <HStack gap={1} vAlign="center" hAlign="end">
      {message.timestamp && <Timestamp value={message.timestamp} format="time" />}
      <CopyAnswerButton content={content} />
    </HStack>
  ) : null;
  return (
    <OpenPassageContext.Provider value={openPassage}>
    <ChatMessage sender="assistant">
      {message.content ? (
        // Sized to the answer, so the footer lands at the answer's own bottom right.
        <ChatMessageBubble variant="ghost">
          <VStack gap={1}>
            <Markdown sources={sourceRecord} citationStyle="number" components={markdownComponents}>
              {splitCitationGroups(displayedText)}
            </Markdown>
            {footer}
          </VStack>
        </ChatMessageBubble>
      ) : (
        <ChatMessageBubble variant="ghost">
          <HStack gap={2} vAlign="center">
            <Spinner size="sm" />
            <Text color="secondary">Reading your library…</Text>
          </HStack>
        </ChatMessageBubble>
      )}
      {sourceDocuments.length > 0 && !isRevealing && (
        <ChatMessageBubble variant="ghost" width="100%">
          <VStack gap={2}>
            <Text type="supporting" color="secondary">Sources</Text>
            <HStack gap={2} wrap="wrap">
              {sourceDocuments.map(([number, source]) => (
                <CitedSource key={number} source={source} number={number} variant="label" />
              ))}
            </HStack>
          </VStack>
        </ChatMessageBubble>
      )}
    </ChatMessage>
    </OpenPassageContext.Provider>
  );
}

type LibraryProps = {
  documents: DocumentItem[];
  selected: string[];
  filter: string;
  onFilterChange: (value: string) => void;
  onToggle: (id: string) => void;
  onClearSelection: () => void;
  onDelete: (document: DocumentItem) => void;
  onOpen: (document: DocumentItem) => void;
  onBrowse: () => void;
  onBrowseFolder: () => void;
  onUpload: (files: File[]) => void;
  uploadStep: UploadStep | null;
  uploadProgress: number;
  uploadBatch: UploadBatch | null;
};

function uploadLabel(step: UploadStep, batch: UploadBatch | null) {
  if (!batch || batch.total < 2) return UPLOAD_STEP_LABEL[step];
  if (step === "done") return `Added ${batch.total} documents`;
  return `${UPLOAD_STEP_LABEL[step]} · file ${batch.index + 1} of ${batch.total}`;
}

// The filter appears once the list is long enough to need it.
const FILTER_FROM = 6;

/** "Annual report.pdf" → name "Annual report", kind "PDF". */
function splitFilename(filename: string) {
  const match = filename.match(/^(.*?)\s*\.([a-z0-9]{1,5})$/i);
  return match ? { name: match[1] || filename, kind: match[2].toUpperCase() } : { name: filename, kind: "FILE" };
}

function documentMeta(document: DocumentItem, kind: string) {
  const parts = [kind, formatBytes(document.size_bytes)];
  if (document.uploaded_at) {
    parts.push(new Date(document.uploaded_at * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }));
  }
  return parts.join(" · ");
}

function LibraryRow({
  document, isPicking, isSelected, onToggle, onOpen, onDelete,
}: {
  document: DocumentItem;
  isPicking: boolean;
  isSelected: boolean;
  onToggle: () => void;
  onOpen: () => void;
  onDelete: () => void;
}) {
  const { name, kind } = splitFilename(document.filename);
  return (
    <ListItem
      itemKey={document.file_id}
      isSelected={isPicking && isSelected}
      label={name}
      description={documentMeta(document, kind)}
      // The box limits answers to this document; the rest of the row opens it.
      onClick={onOpen}
      startContent={
        <HStack gap={3} vAlign="center">
          {isPicking && (
            <HStack onClick={(event: React.MouseEvent<HTMLElement>) => event.stopPropagation()}>
              <CheckboxInput label={`Use only chosen documents in answers: ${document.filename}`} isLabelHidden value={isSelected} onChange={onToggle} />
            </HStack>
          )}
          <VStack hAlign="center" vAlign="center" className="vw-file-tile" data-kind={kind.toLowerCase()} aria-hidden>
            <Text type="inherit" color="inherit">{kind}</Text>
          </VStack>
        </HStack>
      }
      endContent={
        <MoreMenu
          label={`Options for ${document.filename}`}
          size="sm"
          items={[
            { label: "Open", icon: EyeIcon, onClick: onOpen },
            { type: "divider" },
            { label: "Delete", icon: TrashIcon, variant: "destructive", onClick: onDelete },
          ]}
        />
      }
    />
  );
}

function LibraryBody({
  documents, selected, filter, onFilterChange, onToggle, onClearSelection, onDelete, onOpen, onBrowse, onBrowseFolder, onUpload, uploadStep, uploadProgress, uploadBatch,
}: LibraryProps) {
  const [isDragging, setIsDragging] = useState(false);
  // With two or more documents, every row has a box: none ticked means answers search them all.
  const isPicking = documents.length > 1;
  const isUploading = uploadStep != null && uploadStep !== "done";
  const isFiltering = documents.length >= FILTER_FROM;
  const visible = isFiltering
    ? documents.filter((document) => document.filename.toLowerCase().includes(filter.toLowerCase()))
    : documents;

  const hasFiles = (event: DragEvent) => Array.from(event.dataTransfer.types).includes("Files");
  const endDrag = () => setIsDragging(false);

  const dropzone = (
    <FileInput
      label="Add documents"
      isLabelHidden={documents.length > 0}
      description={`PDF, DOCX or TXT. Up to ${MAX_UPLOAD_FILES} files at a time, or a whole folder.`}
      placeholder="Drop files here or browse"
      mode="dropzone"
      accept={ACCEPTED_FILES}
      isMultiple
      value={null}
      onChange={(files) => {
        endDrag();
        const list = Array.isArray(files) ? files : files ? [files] : [];
        if (list.length) onUpload(list);
      }}
      isDisabled={isUploading}
    />
  );

  return (
    <StackItem
      size="fill"
      // Files dropped anywhere on the library are added; while they are held over it, the list
      // gives way to a drop target. Capture phase, because the drop target stops drag events
      // from bubbling; the drag has left once the pointer moves to something outside the panel.
      onDragEnterCapture={(event: DragEvent) => {
        if (hasFiles(event) && !isUploading) setIsDragging(true);
      }}
      onDragLeaveCapture={(event: DragEvent) => {
        const next = event.relatedTarget;
        if (!(next instanceof Node) || !event.currentTarget.contains(next)) setIsDragging(false);
      }}
      onDragOver={(event: DragEvent) => {
        if (hasFiles(event)) event.preventDefault();
      }}
      onDropCapture={endDrag}
      onDrop={(event: DragEvent) => {
        // A drop that missed the drop target still adds the files.
        event.preventDefault();
        const files = Array.from(event.dataTransfer.files);
        if (files.length && !isUploading) onUpload(files.slice(0, MAX_UPLOAD_FILES));
      }}
    >
      <VStack height="100%">
      <StackItem size="fill" isScrollable>
      <VStack gap={5} padding={4}>
        {uploadStep && (
          <ProgressBar
            label={uploadLabel(uploadStep, uploadBatch)}
            value={uploadProgress}
            hasValueLabel
            variant={uploadStep === "done" ? "success" : "accent"}
          />
        )}

        {documents.length === 0 || isDragging ? (
          <VStack gap={4}>
            {dropzone}
            {documents.length === 0 && (
              <EmptyState
                isCompact
                icon={<Icon icon={BookOpenIcon} size="lg" color="secondary" />}
                title="No documents yet"
                description="Add a document to start asking questions about it. Every answer links back to the passage it came from."
              />
            )}
          </VStack>
        ) : (
          <>
            <VStack gap={2}>
              <HStack gap={2} vAlign="center" hAlign="between">
                <Text type="label" weight="semibold">Documents</Text>
                <DropdownMenu
                  button={{ label: "Add", variant: "secondary", size: "sm", icon: <Icon icon={PlusIcon} size="sm" />, isDisabled: isUploading }}
                  hasChevron={false}
                  placement="below"
                  alignment="end"
                  items={[
                    { label: "Files", description: `Up to ${MAX_UPLOAD_FILES} at a time`, icon: DocumentPlusIcon, onClick: onBrowse },
                    { label: "Folder", description: `Every PDF, DOCX and TXT file in it, up to ${MAX_FOLDER_FILES}`, icon: FolderOpenIcon, onClick: onBrowseFolder },
                  ]}
                />
              </HStack>
              {isFiltering && (
                <TextInput
                  label="Filter documents"
                  isLabelHidden
                  placeholder="Filter documents"
                  startIcon="search"
                  hasClear
                  size="sm"
                  value={filter}
                  onChange={onFilterChange}
                />
              )}
              <List density="compact" edge="outset">
                {visible.map((document) => (
                  <LibraryRow
                    key={document.file_id}
                    document={document}
                    isPicking={isPicking}
                    isSelected={selected.includes(document.file_id)}
                    onToggle={() => onToggle(document.file_id)}
                    onOpen={() => onOpen(document)}
                    onDelete={() => onDelete(document)}
                  />
                ))}
              </List>
              {!visible.length && (
                <Text type="supporting" color="secondary">No documents match “{filter}”.</Text>
              )}
              {isPicking && (
                <HStack gap={2} vAlign="center" hAlign="between" wrap="wrap">
                  <Text type="supporting" color="secondary">
                    {selected.length
                      ? `Answers search ${selected.length} of ${documents.length} documents.`
                      : `Answers search all ${documents.length} documents. Tick some to limit them.`}
                  </Text>
                  {selected.length > 0 && (
                    <Button label="Use all" variant="ghost" size="sm" onClick={onClearSelection} />
                  )}
                </HStack>
              )}
            </VStack>
          </>
        )}
      </VStack>
      </StackItem>
      {/* What can be added, at the foot of the panel. */}
      {documents.length > 0 && !isDragging && (
        <HStack hAlign="center" paddingInline={4} paddingBlock={3}>
          <Text type="supporting" color="secondary" justify="center" textWrap="balance">
            {`PDF, DOCX or TXT. Up to ${MAX_UPLOAD_FILES} files at a time, or a whole folder.`}
            <Text type="inherit" color="inherit" className="vw-drop-hint"> You can also drop files here.</Text>
          </Text>
        </HStack>
      )}
      </VStack>
    </StackItem>
  );
}

/** Starter questions built from the documents in scope, so the first question is one click away. */
function starterQuestions(documents: DocumentItem[]) {
  const names = documents.map((document) => splitFilename(document.filename).name);
  const questions: string[] = [];
  if (names[0]) questions.push(`Summarise ${names[0]}`);
  if (names[1]) questions.push(`What are the main points in ${names[1]}?`);
  else if (names[0]) questions.push(`What are the main points in ${names[0]}?`);
  if (names[0]) questions.push(`What next steps does ${names[0]} recommend?`);
  return questions;
}

function StartScreen({
  documents, projectName, onAsk, onAdd,
}: { documents: DocumentItem[]; projectName?: string; onAsk: (question: string) => void; onAdd: () => void }) {
  if (!documents.length) {
    return (
      <VStack gap={5} hAlign="center" paddingInline={4} paddingBlockStart={0} paddingBlockEnd={10} width="100%" maxWidth={480}>
        <VStack gap={2} hAlign="center">
          <Heading level={2} type="display-3" justify="center">Start with a document</Heading>
          <Text color="secondary" justify="center" textWrap="balance">
            {`Add a PDF, Word or text file${projectName ? ` to ${projectName}` : ""}, then ask about it. Every answer links each claim to the passage it came from.`}
          </Text>
        </VStack>
        <Button label="Add documents" variant="primary" icon={<Icon icon={PlusIcon} />} onClick={onAdd} />
      </VStack>
    );
  }

  const questions = starterQuestions(documents);
  return (
    <VStack gap={6} paddingInline={4} paddingBlockStart={0} paddingBlockEnd={10} width="100%" maxWidth={520}>
      <VStack gap={2} hAlign="center">
        <Heading level={2} type="display-3" justify="center">Ask your library</Heading>
        <Text color="secondary" justify="center" textWrap="balance">
          {`Answers draw on ${documents.length === 1 ? "your document" : `your ${documents.length} documents`} and link each claim to the passage it came from.`}
        </Text>
      </VStack>
      <VStack gap={2}>
        <Text type="supporting" color="secondary">Try asking</Text>
        <Card padding={1}>
          <List density="compact">
            {questions.map((question) => (
              <ListItem
                key={question}
                label={<Text maxLines={2}>{question}</Text>}
                onClick={() => onAsk(question)}
                endContent={<Icon icon={ArrowRightIcon} size="sm" color="secondary" />}
              />
            ))}
          </List>
        </Card>
      </VStack>
    </VStack>
  );
}

// ── Page ────────────────────────────────────────────────────────────────────
export default function Home() {
  const showToast = useToast();
  const { mode, toggleMode } = useColorMode();
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  // Conversations from every project, newest first; archived ones are kept apart.
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [archivedSessions, setArchivedSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [selectedDocuments, setSelectedDocuments] = useState<string[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [query, setQuery] = useState("");
  // Speaking a question adds it to the draft; the mic only shows in browsers that support it.
  // The plain recognizer rather than useChatDictation, which turns speech it hears as loud into
  // capitals ("caps lock by voice") and would garble a question said firmly.
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);
  const dictation = useSpeechRecognition({
    onStart: () => setVoiceNotice(null),
    onResult: (spoken) => setQuery((draft) => appendSpoken(draft, spoken)),
    onError: ({ error }) => {
      const message = voiceErrorMessage(error);
      if (message) setVoiceNotice(message);
    },
  });
  // Words still being recognised show in the box as they are spoken; they join the draft for
  // good once the browser settles on them.
  const liveWords = dictation.isListening ? dictation.interimTranscript.trim() : "";
  const shownQuery = liveWords ? appendSpoken(query, liveWords) : query;
  const [documentFilter, setDocumentFilter] = useState("");
  const [sessionSearch, setSessionSearch] = useState("");
  const [showAllSessions, setShowAllSessions] = useState(false);
  const [busy, setBusy] = useState(false);
  const [uploadStep, setUploadStep] = useState<UploadStep | null>(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadBatch, setUploadBatch] = useState<UploadBatch | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [authInitialized, setAuthInitialized] = useState(false);
  const [isLoginOpen, setIsLoginOpen] = useState(false);
  const [isLibraryOpen, setIsLibraryOpen] = useState(true);
  const [isNavCollapsed, setIsNavCollapsed] = useState(false);
  const [isLibraryDialogOpen, setIsLibraryDialogOpen] = useState(false);
  const [renameTarget, setRenameTarget] = useState<ChatSession | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [sessionToDelete, setSessionToDelete] = useState<ChatSession | null>(null);
  const [documentToDelete, setDocumentToDelete] = useState<DocumentItem | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  // Create or rename a project: the dialog's mode and the name being typed.
  // For a new project, also the documents picked to go into it (and how many picked files were skipped).
  const [projectDialog, setProjectDialog] = useState<{ mode: "create" | "rename"; name: string; projectId?: string; files: File[]; skipped?: number } | null>(null);
  const [projectToDelete, setProjectToDelete] = useState<Project | null>(null);
  // Sidebar: which projects show their chats, and which show all of them rather than the latest few.
  const [expandedProjects, setExpandedProjects] = useState<string[]>([]);
  const [projectsShowingAll, setProjectsShowingAll] = useState<string[]>([]);
  const [isArchiveOpen, setIsArchiveOpen] = useState(false);
  // The project the latest list requests were for, so a late reply for another project is dropped.
  const activeProjectRef = useRef<string | null>(null);
  activeProjectRef.current = activeProjectId;
  const projectsRef = useRef<Project[]>([]);
  projectsRef.current = projects;
  const rootRef = useRef<HTMLElement>(null);
  const chatAreaRef = useRef<HTMLElement>(null);
  const filePickerRef = useRef<HTMLInputElement>(null);
  // One folder picker: its files go into the library in use, or into the project being created.
  const folderPickerRef = useRef<HTMLInputElement>(null);
  const folderTargetRef = useRef<"library" | "new-project">("library");
  const libraryResize = useResizable({ defaultSize: 360, minSize: 300, maxSize: 560, autoSaveId: "vw-brain-library-panel" });
  const [passageTarget, setPassageTarget] = useState<PassageTarget | null>(null);
  const [passageLocation, setPassageLocation] = useState<PassageLocation | null>(null);
  // Where the passage opened: the side panel, or the full-screen library on narrow screens. Only
  // that one loads the document; the side panel is merely hidden on narrow screens, not removed.
  const [isPassageInDialog, setIsPassageInDialog] = useState(false);

  const notifyError = useCallback(
    (error: unknown, fallback: string) => showToast({ body: errorMessage(error, fallback), type: "error" }),
    [showToast],
  );

  // The user's projects; picks the one to open when none is open yet (the last one used, else the
  // first). Archived projects are listed too, but never opened.
  const loadProjects = useCallback(async () => {
    if (!authInitialized || !canLoadWorkspace(user)) return [];
    try {
      const list: Project[] = (await apiRequest("/projects", {}, user)) || [];
      const open = list.filter((project) => !project.is_archived);
      setProjects(list);
      setActiveProjectId((current) => {
        if (current && open.some((project) => project.project_id === current)) return current;
        const stored = typeof window === "undefined" ? null : window.localStorage.getItem(PROJECT_STORAGE_KEY);
        const home = open.find((project) => project.is_default) ?? open[0];
        return open.find((project) => project.project_id === stored)?.project_id ?? home?.project_id ?? null;
      });
      return list;
    } catch (error) {
      notifyError(error, "Could not load projects.");
      return [];
    }
  }, [user, authInitialized, notifyError]);

  // The documents of the project in use (read from the ref, so an upload that switched project
  // mid-way still refreshes the right list).
  const loadDocuments = useCallback(async () => {
    const projectId = activeProjectRef.current;
    if (!authInitialized || !canLoadWorkspace(user) || !projectId) return;
    try {
      const data = await apiRequest(`/documents/list?project_id=${encodeURIComponent(projectId)}`, {}, user);
      if (activeProjectRef.current === projectId) setDocuments(data.documents || []);
    } catch (error) {
      notifyError(error, "Could not load documents.");
    }
  }, [user, authInitialized, notifyError]);

  const loadSessions = useCallback(async () => {
    if (!authInitialized || !canLoadWorkspace(user)) return;
    try {
      const [open, archived] = await Promise.all([
        apiRequest("/chat/sessions", {}, user),
        apiRequest("/chat/sessions?archived=true", {}, user),
      ]);
      setSessions(open || []);
      setArchivedSessions(archived || []);
    } catch (error) {
      notifyError(error, "Could not load conversations.");
    }
  }, [user, authInitialized, notifyError]);

  useEffect(() => {
    if (!firebaseAuth) {
      setAuthInitialized(true);
      return;
    }
    return onAuthStateChanged(firebaseAuth, (firebaseUser) => {
      setUser(firebaseUser);
      setAuthInitialized(true);
      if (!LOCAL_AUTH_MODE) setIsLoginOpen(!firebaseUser);
    });
  }, []);

  useEffect(() => {
    if (authInitialized && canLoadWorkspace(user)) {
      void loadProjects();
      void loadSessions();
    }
  }, [authInitialized, user, loadProjects, loadSessions]);

  // The project in use is remembered for the next visit and shown open in the sidebar.
  useEffect(() => {
    if (!activeProjectId) return;
    window.localStorage.setItem(PROJECT_STORAGE_KEY, activeProjectId);
    setExpandedProjects((current) => (current.includes(activeProjectId) ? current : [...current, activeProjectId]));
  }, [activeProjectId]);

  useEffect(() => {
    if (authInitialized && canLoadWorkspace(user) && activeProjectId) loadDocuments();
  }, [authInitialized, user, activeProjectId, loadDocuments]);

  const handleSignIn = async () => {
    if (!firebaseAuth) {
      showToast({ body: "Firebase sign-in is not configured.", type: "error" });
      return;
    }
    try {
      await signInWithPopup(firebaseAuth, new GoogleAuthProvider());
      setIsLoginOpen(false);
    } catch (error) {
      notifyError(error, "Could not sign in.");
    }
  };

  const handleSignOut = () => {
    if (firebaseAuth) signOut(firebaseAuth);
    setMessages([]);
    setActiveSessionId(null);
    setSessions([]);
    setArchivedSessions([]);
    setDocuments([]);
    setSelectedDocuments([]);
  };

  // Match the container-query breakpoint by measuring the root, not the viewport.
  const openLibrary = () => {
    // Show the document list, not a passage left open from an earlier citation.
    setPassageTarget(null);
    const width = rootRef.current?.offsetWidth ?? Infinity;
    if (width <= MOBILE_MAX_WIDTH) setIsLibraryDialogOpen(true);
    else setIsLibraryOpen(true);
  };

  // Straight to the file picker, like an attachment pin; the library opens beside it to show the
  // upload's progress.
  const attachDocuments = () => {
    openLibrary();
    filePickerRef.current?.click();
  };

  const toggleLibrary = () => {
    const width = rootRef.current?.offsetWidth ?? Infinity;
    if (width <= MOBILE_MAX_WIDTH) setIsLibraryDialogOpen(true);
    else setIsLibraryOpen((isOpen) => !isOpen);
  };

  // Authenticated GET for the passage viewer; it reads the response itself (JSON or file bytes).
  const apiFetch = useCallback(
    async (path: string, signal?: AbortSignal) => {
      const headers = new Headers();
      if (user) headers.set("Authorization", `Bearer ${await user.getIdToken()}`);
      return fetch(`${API_URL}${path}`, { headers, signal });
    },
    [user],
  );

  // A citation opens its document in the library panel, at the cited passage.
  const libraryWidth = libraryResize.size;
  const resizeLibrary = libraryResize.resize;
  const openPassage = useCallback(
    (source: Source, citation: number, claim?: string) => {
      setPassageTarget({ chunkId: source.chunk_id, filename: source.filename, citation, claim, requestId: Date.now() });
      const width = rootRef.current?.offsetWidth ?? Infinity;
      setIsPassageInDialog(width <= MOBILE_MAX_WIDTH);
      if (width <= MOBILE_MAX_WIDTH) {
        setIsLibraryDialogOpen(true);
        return;
      }
      setIsLibraryOpen(true);
      // Pages need room to be readable.
      if (typeof libraryWidth === "number" && libraryWidth < 480) resizeLibrary(480);
    },
    [libraryWidth, resizeLibrary],
  );

  // A library row opens its whole document in the same viewer, at the first page.
  const openDocument = useCallback(
    (document: DocumentItem) => {
      setPassageTarget({ documentId: document.file_id, filename: document.filename, requestId: Date.now() });
      const width = rootRef.current?.offsetWidth ?? Infinity;
      setIsPassageInDialog(width <= MOBILE_MAX_WIDTH);
      if (width > MOBILE_MAX_WIDTH && typeof libraryWidth === "number" && libraryWidth < 480) resizeLibrary(480);
    },
    [libraryWidth, resizeLibrary],
  );

  // Switch to another project: answers then use only its documents, so the library and the
  // document choice start over. The open chat is closed unless the caller keeps it (it moved along).
  const enterProject = (projectId: string, keepConversation = false) => {
    if (!keepConversation) {
      setActiveSessionId(null);
      setMessages([]);
    }
    if (projectId === activeProjectRef.current) return;
    activeProjectRef.current = projectId;
    setActiveProjectId(projectId);
    setSelectedDocuments([]);
    setPassageTarget(null);
    setDocumentFilter("");
    setDocuments([]);
  };

  // A new chat in a project, or (with no project given) among the conversations outside projects.
  const startNewConversation = (projectId?: string) => {
    setActiveSessionId(null);
    setMessages([]);
    const target = projectId ?? projectsRef.current.find((project) => project.is_default)?.project_id;
    if (target) enterProject(target);
  };

  const toggleProjectExpanded = (projectId: string, isExpanded: boolean) =>
    setExpandedProjects((current) => (isExpanded ? [...current.filter((id) => id !== projectId), projectId] : current.filter((id) => id !== projectId)));

  // A conversation opens in its own project, so follow-up questions search that project's documents.
  const openConversation = async (session: ChatSession) => {
    const sessionId = session.session_id;
    if (session.project_id && session.project_id !== activeProjectRef.current) enterProject(session.project_id);
    setBusy(true);
    try {
      const data = await apiRequest(`/chat/sessions/${sessionId}`, {}, user);
      setActiveSessionId(sessionId);
      setMessages(
        (data.messages || []).map((message: { id: number; type: "user" | "assistant"; content: string; sources?: Source[]; timestamp?: string }) => ({
          id: String(message.id),
          type: message.type,
          content: message.type === "assistant" ? cleanAssistantResponse(message.content) : message.content,
          sources: message.sources,
          timestamp: utcIso(message.timestamp),
        })),
      );
    } catch (error) {
      notifyError(error, "Could not open conversation.");
    } finally {
      setBusy(false);
    }
  };

  const confirmDeleteSession = async () => {
    if (!sessionToDelete) return;
    const sessionId = sessionToDelete.session_id;
    setSessionToDelete(null);
    try {
      await apiRequest(`/chat/sessions/${sessionId}`, { method: "DELETE" }, user);
      if (activeSessionId === sessionId) startNewConversation();
      await Promise.all([loadSessions(), loadProjects()]);
    } catch (error) {
      notifyError(error, "Could not delete conversation.");
    }
  };

  const startRename = (session: ChatSession) => {
    setRenameTarget(session);
    setRenameValue(session.title);
  };

  const commitRename = async () => {
    const target = renameTarget;
    const trimmed = renameValue.trim();
    setRenameTarget(null);
    if (!target || !trimmed || trimmed === target.title) return;
    setSessions((current) => current.map((s) => (s.session_id === target.session_id ? { ...s, title: trimmed } : s)));
    try {
      await apiRequest(`/chat/sessions/${target.session_id}/title`, { method: "PUT", body: JSON.stringify({ title: trimmed }) }, user);
    } catch (error) {
      notifyError(error, "Could not rename conversation.");
      await loadSessions();
    }
  };

  const setSessionArchived = async (session: ChatSession, archived: boolean) => {
    try {
      await apiRequest(`/chat/sessions/${session.session_id}/archive`, { method: "PUT", body: JSON.stringify({ archived }) }, user);
      if (archived && activeSessionId === session.session_id) startNewConversation();
      await Promise.all([loadSessions(), loadProjects()]);
      showToast({ body: archived ? `Archived “${session.title}”` : `Restored “${session.title}”` });
    } catch (error) {
      notifyError(error, archived ? "Could not archive the conversation." : "Could not restore the conversation.");
    }
  };

  const moveSession = async (session: ChatSession, project: Project) => {
    try {
      await apiRequest(`/chat/sessions/${session.session_id}/project`, { method: "PUT", body: JSON.stringify({ project_id: project.project_id }) }, user);
      // The open chat goes with it, so its next questions search the new project's documents.
      if (activeSessionId === session.session_id) enterProject(project.project_id, true);
      if (!project.is_default) toggleProjectExpanded(project.project_id, true);
      await Promise.all([loadSessions(), loadProjects()]);
      showToast({ body: project.is_default ? `Moved “${session.title}” to Conversations` : `Moved “${session.title}” to ${project.name}` });
    } catch (error) {
      notifyError(error, "Could not move the conversation.");
    }
  };

  const exportSession = async (session: ChatSession) => {
    try {
      const data = await apiRequest(`/chat/sessions/${session.session_id}/export`, {}, user);
      const lines: string[] = [
        `Conversation: ${data.title}`,
        `Exported:     ${new Date().toLocaleString()}`,
        `Created:      ${new Date(data.created_at).toLocaleString()}`,
        `Updated:      ${new Date(data.updated_at).toLocaleString()}`,
        "",
        "=".repeat(60),
        "",
      ];
      for (const msg of data.messages || []) {
        lines.push(`[${msg.type === "user" ? "You" : "vw-brain AI"}]  ${new Date(msg.timestamp).toLocaleString()}`);
        lines.push(msg.content);
        if (msg.sources?.length) {
          lines.push("", "Sources:");
          msg.sources.forEach((src: Source, i: number) => {
            lines.push(`  [${src.citation_number ?? i + 1}] ${src.filename || "Document"}${src.chunk_index != null ? ` (chunk ${src.chunk_index})` : ""}`);
          });
        }
        lines.push("", "-".repeat(60), "");
      }
      const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `${session.title.replace(/[^a-z0-9]/gi, "_").toLowerCase()}_export.txt`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      notifyError(error, "Could not export conversation.");
    }
  };

  // A conversation saved into its project's library as a text document: each question with its
  // answer, citation markers and chart blocks removed, and the documents the answer drew on.
  // Later answers can then search it like any other document.
  const saveSessionToLibrary = async (session: ChatSession) => {
    try {
      const data = await apiRequest(`/chat/sessions/${session.session_id}/export`, {}, user);
      const lines: string[] = [data.title, `Saved from a conversation on ${new Date().toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" })}.`, ""];
      for (const msg of data.messages || []) {
        if (msg.type === "user") {
          lines.push(`Question: ${msg.content.trim()}`, "");
          continue;
        }
        const answer = tidyAnswer(msg.content || "")
          .replace(/```[\s\S]*?(?:```|$)/g, "")
          .replace(/\s*\[\d+(?:\s*[,，]\s*\d+)*\]/g, "")
          .trim();
        lines.push(`Answer: ${answer}`);
        const files = [...new Set(((msg.sources || []) as Source[]).map((src) => src.filename).filter(Boolean))];
        if (files.length) lines.push(`Sources: ${files.join(", ")}`);
        lines.push("");
      }
      const name = `${(data.title || "Conversation").replace(/[\\/:*?"<>|]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 80)} (chat).txt`;
      const file = new File([lines.join("\n")], name, { type: "text/plain" });
      await uploadDocuments([file], { projectId: session.project_id ?? undefined });
    } catch (error) {
      notifyError(error, "Could not save the conversation to the library.");
    }
  };

  // Uploads go one at a time: each file is parsed and embedded on the server before the next.
  // One bar covers the whole batch, moving through each file's stages in turn.
  const uploadDocuments = async (picked: File[], options: { projectId?: string; limit?: number } = {}) => {
    const limit = options.limit ?? MAX_UPLOAD_FILES;
    const supported = picked.filter(isSupportedFile);
    const skipped = picked.length - supported.length;
    if (skipped) {
      showToast({
        body: `${skipped === 1 ? "1 file was" : `${skipped} files were`} skipped: only PDF, DOCX and TXT files can be added.`,
        type: "error",
      });
    }
    const files = supported.slice(0, limit);
    if (supported.length > limit) {
      showToast({ body: `Adding the first ${limit} files. Add the rest in another batch.`, type: "error" });
    }
    if (!files.length) return;

    const total = files.length;
    // Files go to the project the upload started in, even if another is opened meanwhile.
    const uploadProject = options.projectId ?? activeProjectRef.current;
    const added: string[] = [];
    const failed: string[] = [];
    let fileProgress = 0;
    const show = (index: number) => {
      setUploadBatch({ index, total });
      setUploadProgress(((index + fileProgress / 100) / total) * 100);
      setUploadStep(fileProgress < 30 ? "reading" : fileProgress < 65 ? "uploading" : "indexing");
    };

    for (const [index, file] of files.entries()) {
      // The server does not report progress, so advance through the stages while the request runs.
      fileProgress = 0;
      show(index);
      const timer = setInterval(() => {
        fileProgress += fileProgress < 30 ? 4 : fileProgress < 60 ? 2.5 : fileProgress < 80 ? 1.5 : fileProgress < 90 ? 0.6 : 0;
        show(index);
      }, 120);
      const formData = new FormData();
      formData.append("file", file);
      try {
        await apiRequest(`/documents/upload-pdf${uploadProject ? `?project_id=${encodeURIComponent(uploadProject)}` : ""}`, { method: "POST", body: formData }, user);
        added.push(file.name);
      } catch (error) {
        failed.push(`${file.name}: ${errorMessage(error, "upload failed")}`);
      } finally {
        clearInterval(timer);
      }
      if (added.length) await loadDocuments();
    }

    if (added.length) {
      setUploadBatch({ index: total - 1, total: added.length });
      setUploadProgress(100);
      setUploadStep("done");
      showToast({ body: added.length === 1 ? `Added ${added[0]} to your library` : `Added ${added.length} documents to your library` });
    }
    if (failed.length) {
      showToast({
        body: failed.length === 1 ? `Couldn't add ${failed[0]}` : `Couldn't add ${failed.length} files. ${failed.join("; ")}`,
        type: "error",
      });
    }
    setTimeout(
      () => {
        setUploadStep(null);
        setUploadProgress(0);
        setUploadBatch(null);
      },
      added.length ? 1800 : 0,
    );
  };

  const confirmDeleteDocument = async () => {
    if (!documentToDelete) return;
    const documentId = documentToDelete.file_id;
    setDocumentToDelete(null);
    try {
      await apiRequest(`/documents/delete/${documentId}`, { method: "DELETE" }, user);
      setSelectedDocuments((current) => current.filter((id) => id !== documentId));
      await loadDocuments();
    } catch (error) {
      notifyError(error, "Could not delete document.");
    }
  };

  const submitQuery = async (value: string) => {
    const trimmedQuery = value.trim();
    if (!trimmedQuery || busy) return;
    const assistantMessageId = crypto.randomUUID();
    setMessages((current) => [...current, { id: crypto.randomUUID(), type: "user", content: trimmedQuery, timestamp: new Date().toISOString() }]);
    setQuery("");
    setBusy(true);
    let hasPlaceholder = false;
    try {
      let sessionId = activeSessionId;
      if (!sessionId) {
        const session = await apiRequest("/chat/sessions", { method: "POST", body: JSON.stringify({ title: trimmedQuery.slice(0, 48), project_id: activeProjectId }) }, user);
        sessionId = session.session_id as string;
        setActiveSessionId(sessionId);
      }
      await apiRequest(`/chat/sessions/${sessionId}/messages`, {
        method: "POST",
        body: JSON.stringify({ content: trimmedQuery, message_type: "user" }),
      }, user);
      setMessages((current) => [...current, { id: assistantMessageId, type: "assistant", content: "", timestamp: new Date().toISOString(), isStreaming: true }]);
      hasPlaceholder = true;
      const data = await askLibrary(
        // session_id lets the server read earlier turns, so a follow-up ("and for other dependents?") is understood.
        { query: trimmedQuery, top_k: 5, document_ids: selectedDocuments.length ? selectedDocuments : null, project_id: activeProjectId, session_id: sessionId },
        user,
        (text) => setMessages((current) => current.map((message) =>
          message.id === assistantMessageId ? { ...message, content: cleanAssistantResponse(text) } : message,
        )),
      );
      const content = cleanAssistantResponse(data.content);
      setMessages((current) => current.map((message) =>
        message.id === assistantMessageId ? { ...message, content, sources: data.sources, isStreaming: false } : message,
      ));
      await apiRequest(`/chat/sessions/${sessionId}/messages`, {
        method: "POST",
        body: JSON.stringify({ content, message_type: "assistant", sources: data.sources }),
      }, user);
      await loadSessions();
    } catch (error) {
      if (hasPlaceholder) setMessages((current) => current.filter((message) => message.id !== assistantMessageId));
      notifyError(error, "The assistant could not answer.");
    } finally {
      setBusy(false);
    }
  };

  const activeProjectItem = projects.find((project) => project.project_id === activeProjectId) ?? null;
  // The project in use, or null among the conversations outside projects.
  const activeProject = activeProjectItem && !activeProjectItem.is_default ? activeProjectItem : null;

  const openNewProject = () => setProjectDialog({ mode: "create", name: "", files: [] });

  // Files picked for a new project: supported ones only, each once, at most a folder's worth.
  const addProjectFiles = (picked: File[]) =>
    setProjectDialog((current) => {
      if (!current) return current;
      const key = (file: File) => `${file.webkitRelativePath || file.name}:${file.size}`;
      const known = new Set(current.files.map(key));
      const fresh = picked.filter(isSupportedFile).filter((file) => !known.has(key(file)));
      return {
        ...current,
        files: [...current.files, ...fresh].slice(0, MAX_FOLDER_FILES),
        skipped: picked.length - picked.filter(isSupportedFile).length,
      };
    });

  const pickFolder = (target: "library" | "new-project") => {
    folderTargetRef.current = target;
    folderPickerRef.current?.click();
  };

  const commitProjectDialog = async () => {
    if (!projectDialog) return;
    const name = projectDialog.name.trim();
    if (!name) return;
    const { mode, files } = projectDialog;
    setProjectDialog(null);
    try {
      if (mode === "create") {
        const created: Project = await apiRequest("/projects", { method: "POST", body: JSON.stringify({ name }) }, user);
        setProjects((current) => [...current, created]);
        enterProject(created.project_id);
        if (files.length) {
          // The library opens beside the chat to show the upload's progress.
          openLibrary();
          showToast({ body: `Created ${created.name}. Adding ${files.length} ${files.length === 1 ? "document" : "documents"}…` });
          void uploadDocuments(files, { projectId: created.project_id, limit: MAX_FOLDER_FILES });
        } else {
          showToast({ body: `Created ${created.name}. Add documents to start asking.` });
        }
      } else if (projectDialog.projectId) {
        const renamed: Project = await apiRequest(`/projects/${projectDialog.projectId}`, { method: "PUT", body: JSON.stringify({ name }) }, user);
        setProjects((current) => current.map((project) => (project.project_id === renamed.project_id ? renamed : project)));
      }
    } catch (error) {
      notifyError(error, mode === "create" ? "Could not create the project." : "Could not rename the project.");
    }
  };

  // Ask with up-to-date counts, so the confirmation says exactly what will go.
  const askDeleteProject = async (project: Project) => {
    const list = await loadProjects();
    const current = list.find((item) => item.project_id === project.project_id);
    if (current) setProjectToDelete(current);
  };

  const setProjectArchived = async (project: Project, archived: boolean) => {
    try {
      await apiRequest(`/projects/${project.project_id}/archive`, { method: "PUT", body: JSON.stringify({ archived }) }, user);
      const list = await loadProjects();
      if (archived && project.project_id === activeProjectRef.current) {
        const home = list.find((item) => item.is_default);
        if (home) enterProject(home.project_id);
      }
      if (!archived) toggleProjectExpanded(project.project_id, true);
      showToast({ body: archived ? `Archived ${project.name}` : `Restored ${project.name}` });
    } catch (error) {
      notifyError(error, archived ? "Could not archive the project." : "Could not restore the project.");
    }
  };

  const confirmDeleteProject = async () => {
    if (!projectToDelete) return;
    const target = projectToDelete;
    setProjectToDelete(null);
    try {
      await apiRequest(`/projects/${target.project_id}`, { method: "DELETE" }, user);
      const list = await loadProjects();
      if (target.project_id === activeProjectRef.current) {
        const home = list.find((project) => project.is_default);
        if (home) enterProject(home.project_id);
      }
      await loadSessions();
      showToast({ body: `Deleted ${target.name}` });
    } catch (error) {
      notifyError(error, "Could not delete the project.");
    }
  };

  const toggleDocument = (id: string) =>
    setSelectedDocuments((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]));

  const homeProject = projects.find((project) => project.is_default) ?? null;
  const openProjects = projects.filter((project) => !project.is_archived && !project.is_default);
  const archivedProjects = projects.filter((project) => project.is_archived && !project.is_default);
  const visibleProjectIds = new Set([...openProjects, ...(homeProject ? [homeProject] : [])].map((project) => project.project_id));
  // A chat in an archived project stays hidden with its project until the project is restored.
  const sidebarSessions = sessions.filter((session) => session.project_id != null && visibleProjectIds.has(session.project_id));
  const looseSessions = sidebarSessions.filter((session) => session.project_id === homeProject?.project_id);
  const searchTerm = sessionSearch.trim().toLowerCase();
  const filteredSessions = sidebarSessions.filter((s) => s.title.toLowerCase().includes(searchTerm));
  const visibleLooseSessions = showAllSessions ? looseSessions : looseSessions.slice(0, RECENT_LIMIT);
  const archivedCount = archivedProjects.length + archivedSessions.length;
  const projectNameOf = (projectId: string | null) => {
    const project = projects.find((item) => item.project_id === projectId);
    return !project || project.is_default ? "Not in a project" : project.name;
  };
  const activeSession = sessions.find((s) => s.session_id === activeSessionId);
  const questionCount = messages.filter((message) => message.type === "user").length;
  const railQuestions: RailQuestion[] = messages.flatMap((message, index) => {
    if (message.type !== "user") return [];
    const reply = messages[index + 1];
    const answer = reply?.type === "assistant" ? reply : undefined;
    return [{
      id: message.id,
      question: message.content,
      answer: answer ? answerPreview(answer.content) : "",
      documents: citedDocuments(answer?.sources),
    }];
  });
  const selectedDocumentItems = documents.filter((d) => selectedDocuments.includes(d.file_id));
  const isSignedOut = !LOCAL_AUTH_MODE && !user;

  const libraryProps: LibraryProps = {
    documents,
    selected: selectedDocuments,
    filter: documentFilter,
    onFilterChange: setDocumentFilter,
    onToggle: toggleDocument,
    onClearSelection: () => setSelectedDocuments([]),
    onDelete: setDocumentToDelete,
    onOpen: openDocument,
    onBrowse: () => filePickerRef.current?.click(),
    onBrowseFolder: () => pickFolder("library"),
    onUpload: uploadDocuments,
    uploadStep,
    uploadProgress,
    uploadBatch,
  };

  const accountName = user?.displayName || user?.email || (LOCAL_AUTH_MODE ? "Local workspace" : "Not signed in");
  const accountDetail = LOCAL_AUTH_MODE ? "Local development" : user?.email || "Sign in to see your library";

  const navCollapse = { isCollapsed: isNavCollapsed, onCollapsedChange: setIsNavCollapsed, hasButton: false };

  // Right-clicking a sidebar row opens its options menu, in place of the browser's menu.
  useEffect(() => {
    const openRowMenu = (event: MouseEvent) => {
      const row = event.target instanceof Element ? event.target.closest(".astryx-side-nav-item") : null;
      const trigger = row?.querySelector<HTMLButtonElement>('.vw-row-actions [aria-haspopup="menu"]');
      if (!row || !trigger) return;
      event.preventDefault();
      // Show the row's buttons first, so the menu opens beside its trigger.
      row.setAttribute("data-menu-open", "");
      requestAnimationFrame(() => {
        trigger.click();
        requestAnimationFrame(() => row.removeAttribute("data-menu-open"));
      });
    };
    document.addEventListener("contextmenu", openRowMenu);
    return () => document.removeEventListener("contextmenu", openRowMenu);
  }, []);

  // One conversation row, used under its project and in the recent list.
  const renderSessionItem = (session: ChatSession) => {
    const moveTargets = [...openProjects, ...(homeProject ? [homeProject] : [])].filter((project) => project.project_id !== session.project_id);
    return (
      <SideNavItem
        key={session.session_id}
        label={session.title}
        icon={ChatBubbleLeftIcon}
        isSelected={session.session_id === activeSessionId}
        onClick={() => void openConversation(session)}
        actions={
          <HStack className="vw-row-actions">
          <MoreMenu
            label={`Options for ${session.title}`}
            size="sm"
            items={[
              { label: "Rename", icon: PencilSquareIcon, onClick: () => startRename(session) },
              ...(moveTargets.length
                ? [{
                    label: "Move to",
                    icon: FolderArrowDownIcon,
                    items: moveTargets.map((project) => ({
                      label: project.is_default ? "Conversations" : project.name,
                      icon: project.is_default ? ChatBubbleLeftRightIcon : FolderIcon,
                      onClick: () => void moveSession(session, project),
                    })),
                  }]
                : []),
              { label: "Save to library", icon: DocumentPlusIcon, onClick: () => void saveSessionToLibrary(session) },
              { label: "Export as text", icon: ArrowDownTrayIcon, onClick: () => void exportSession(session) },
              { label: "Archive", icon: ArchiveBoxArrowDownIcon, onClick: () => void setSessionArchived(session, true) },
              { type: "divider" as const },
              { label: "Delete", icon: TrashIcon, variant: "destructive" as const, onClick: () => setSessionToDelete(session) },
            ]}
          />
          </HStack>
        }
      />
    );
  };

  const sideNav = (
    <SideNav
      // The collapse button lives in the heading (top right), not at the bottom of the nav.
      collapsible={navCollapse}
      // Heading padded so its divider lines up with the chat and library header lines.
      header={<VStack gap={2} style={navHeaderBleed}><VStack paddingBlock={1}><SideNavHeading
        heading="VW Brain"
        headerEndContent={isNavCollapsed ? undefined : <SideNavCollapseButton collapsible={navCollapse} label="Collapse sidebar" size="sm" />}
        icon={
            <Image
              src={mode === "dark" ? "/brand/visionwrapper-symbol-white.png" : "/brand/visionwrapper-symbol-black.png"}
              alt="VisionWrapper"
              width={28}
              height={28}
            />
          } /></VStack><Divider isFullBleed /></VStack>}
      topContent={
        isNavCollapsed ? (
          <VStack gap={2} hAlign="center">
            <SideNavCollapseButton collapsible={navCollapse} label="Expand sidebar" size="sm" />
            <Button label="New conversation" isIconOnly icon={<Icon icon={PlusIcon} />} onClick={() => startNewConversation()} />
            <Button
              label="Search conversations"
              variant="ghost"
              isIconOnly
              icon={<Icon icon={MagnifyingGlassIcon} />}
              onClick={() => {
                setIsNavCollapsed(false);
                // The search box only exists once the sidebar is open.
                window.setTimeout(() => document.querySelector<HTMLInputElement>('input[placeholder="Search…"]')?.focus(), 50);
              }}
            />
          </VStack>
        ) : (
        <HStack gap={2} vAlign="center">
          <StackItem size="fill">
            <TextInput
              label="Search conversations"
              isLabelHidden
              placeholder="Search…"
              startIcon="search"
              hasClear
              value={sessionSearch}
              onChange={setSessionSearch}
            />
          </StackItem>
          <Button
            label="New conversation"
            isIconOnly
            icon={<Icon icon={PlusIcon} />}
            onClick={() => startNewConversation()}
          />
        </HStack>
        )
      }
      footer={
        isNavCollapsed ? (
          // Collapsed rail: just the light/dark switch and the account avatar.
          <VStack gap={2} hAlign="center" padding={2}>
            <Button
              label={mode === "light" ? "Switch to dark mode" : "Switch to light mode"}
              variant="ghost"
              size="sm"
              isIconOnly
              icon={<Icon icon={mode === "light" ? MoonIcon : SunIcon} />}
              onClick={toggleMode}
            />
            <Avatar name={accountName} src={user?.photoURL ?? undefined} size="sm" />
          </VStack>
        ) : (
        <HStack gap={2} vAlign="center" padding={2}>
          <Avatar name={accountName} src={user?.photoURL ?? undefined} size="sm" tooltip={false} />
          <StackItem size="fill">
            <VStack gap={0}>
              <Text type="label" weight="semibold" maxLines={1}>{accountName}</Text>
              <Text type="supporting" color="secondary" maxLines={1}>{accountDetail}</Text>
            </VStack>
          </StackItem>
          <Button
            label={mode === "light" ? "Switch to dark mode" : "Switch to light mode"}
            variant="ghost"
            size="sm"
            isIconOnly
            icon={<Icon icon={mode === "light" ? MoonIcon : SunIcon} />}
            onClick={toggleMode}
          />
          {user && firebaseAuth ? (
            <Button label="Sign out" variant="ghost" size="sm" isIconOnly icon={<Icon icon={ArrowRightStartOnRectangleIcon} />} onClick={handleSignOut} />
          ) : !LOCAL_AUTH_MODE && firebaseAuth ? (
            <Button label="Sign in" variant="ghost" size="sm" isIconOnly icon={<Icon icon={ArrowLeftEndOnRectangleIcon} />} onClick={() => setIsLoginOpen(true)} />
          ) : null}
        </HStack>
        )
      }>
      {/* Collapsed, the rail keeps only its actions: a column of identical folder and chat icons says nothing. */}
      {isNavCollapsed ? null : searchTerm ? (
        <SideNavSection title="Matching conversations">
          {filteredSessions.map((session) => renderSessionItem(session))}
          {!isNavCollapsed && !filteredSessions.length && (
            <VStack paddingInline={2} paddingBlock={1}>
              <Text type="supporting" color="secondary">No conversations match “{sessionSearch.trim()}”.</Text>
            </VStack>
          )}
        </SideNavSection>
      ) : (
        <>
          <SideNavSection
            title="Projects"
            endContent={isNavCollapsed ? undefined : (
              <Button label="New project" variant="ghost" size="sm" isIconOnly icon={<Icon icon={FolderPlusIcon} />} onClick={openNewProject} />
            )}>
            {openProjects.map((project) => {
              const chats = sidebarSessions.filter((session) => session.project_id === project.project_id);
              const isExpanded = expandedProjects.includes(project.project_id);
              const isShowingAll = projectsShowingAll.includes(project.project_id);
              const shownChats = isShowingAll ? chats : chats.slice(0, PROJECT_CHAT_LIMIT);
              const isActive = project.project_id === activeProjectId;
              return (
                <SideNavItem
                  key={project.project_id}
                  label={project.name}
                  icon={isExpanded ? FolderOpenIcon : FolderIcon}
                  // The project's start screen is open: no chat of it is.
                  isSelected={isActive && !activeSessionId}
                  onClick={() => {
                    startNewConversation(project.project_id);
                    toggleProjectExpanded(project.project_id, true);
                  }}
                  collapsible={{ isCollapsed: !isExpanded, onCollapsedChange: (isCollapsed) => toggleProjectExpanded(project.project_id, !isCollapsed) }}
                  actions={
                    <HStack className="vw-row-actions">
                    <Button
                      label={`New chat in ${project.name}`}
                      variant="ghost"
                      size="sm"
                      isIconOnly
                      icon={<Icon icon={PlusIcon} size="sm" />}
                      onClick={() => {
                        startNewConversation(project.project_id);
                        toggleProjectExpanded(project.project_id, true);
                      }}
                    />
                    <MoreMenu
                      label={`Options for ${project.name}`}
                      size="sm"
                      items={[
                        { label: "New chat", icon: PlusIcon, onClick: () => startNewConversation(project.project_id) },
                        {
                          label: "Add documents",
                          icon: DocumentPlusIcon,
                          onClick: () => {
                            startNewConversation(project.project_id);
                            openLibrary();
                          },
                        },
                        { label: "Rename", icon: PencilSquareIcon, onClick: () => setProjectDialog({ mode: "rename", name: project.name, projectId: project.project_id, files: [] }) },
                        { label: "Archive", icon: ArchiveBoxArrowDownIcon, onClick: () => void setProjectArchived(project, true) },
                        { type: "divider" },
                        { label: "Delete", icon: TrashIcon, variant: "destructive", onClick: () => void askDeleteProject(project) },
                      ]}
                    />
                    </HStack>
                  }>
                  {shownChats.map((session) => renderSessionItem(session))}
                  {!chats.length && (
                    <SideNavItem label="New chat" icon={PlusIcon} onClick={() => startNewConversation(project.project_id)} />
                  )}
                  {chats.length > PROJECT_CHAT_LIMIT && (
                    <SideNavItem
                      label={isShowingAll ? "Show less" : `Show all ${chats.length}`}
                      icon={EllipsisHorizontalIcon}
                      onClick={() =>
                        setProjectsShowingAll((current) =>
                          isShowingAll ? current.filter((id) => id !== project.project_id) : [...current, project.project_id],
                        )
                      }
                    />
                  )}
                </SideNavItem>
              );
            })}
            {!openProjects.length && (
              <SideNavItem label="New project" icon={FolderPlusIcon} onClick={openNewProject} />
            )}
            {archivedCount > 0 && (
              <SideNavItem
                label="Archived"
                icon={ArchiveBoxIcon}
                endContent={<Text type="supporting" color="secondary">{archivedCount}</Text>}
                onClick={() => setIsArchiveOpen(true)}
              />
            )}
          </SideNavSection>
          {/* Conversations outside any project come last. */}
          <SideNavSection title="Conversations">
            {visibleLooseSessions.map((session) => renderSessionItem(session))}
            {!isNavCollapsed && !looseSessions.length && (
              <VStack paddingInline={2} paddingBlock={1}>
                <Text type="supporting" color="secondary">Conversations outside projects will appear here.</Text>
              </VStack>
            )}
            {!isNavCollapsed && looseSessions.length > RECENT_LIMIT && (
              <Button
                label={showAllSessions ? "Show less" : `Show ${looseSessions.length - RECENT_LIMIT} more`}
                variant="ghost"
                size="sm"
                onClick={() => setShowAllSessions((v) => !v)}
              />
            )}
          </SideNavSection>
        </>
      )}
    </SideNav>
  );

  // One line, like a messaging app: what the question will search is said in the placeholder
  // instead of a header row above the text box.
  const composerPlaceholder = isSignedOut
    ? "Sign in to ask your library"
    : selectedDocumentItems.length
      ? `Ask about the ${selectedDocumentItems.length === 1 ? "selected document" : `${selectedDocumentItems.length} selected documents`}…`
      : documents.length === 0
        ? "Add documents, then ask a question…"
        : `Ask a question about your ${documents.length === 1 ? "document" : `${documents.length} documents`}…`;

  const composer = (
    <ChatComposer
      value={shownQuery}
      onChange={(next) => {
        // Keep only the settled text: words still being recognised are added back on display.
        setQuery(liveWords && next.endsWith(liveWords) ? next.slice(0, -liveWords.length).trimEnd() : next);
        setVoiceNotice(null);
      }}
      onSubmit={(value) => {
        // Sending ends the dictation, so late words don't land in the emptied box.
        if (dictation.isListening) dictation.abort();
        setVoiceNotice(null);
        void submitQuery(value);
      }}
      status={voiceNotice ? { type: "warning", message: voiceNotice } : undefined}
      className="vw-composer"
      placeholder={composerPlaceholder}
      isDisabled={busy || isSignedOut}
      drawer={
        selectedDocumentItems.length > 0 ? (
          <ChatComposerDrawer count={selectedDocumentItems.length} label="Documents">
            <HStack gap={1} wrap="wrap" className="vw-composer-docs">
              {selectedDocumentItems.length === 1 ? (
                // Long names are cut to the composer's width; the tooltip shows the whole name.
                <Tooltip content={selectedDocumentItems[0].filename} hasHoverIndication={false} delay={300}>
                  <Token
                    label={selectedDocumentItems[0].filename}
                    icon={<Icon icon={DocumentTextIcon} size="sm" />}
                    onRemove={() => toggleDocument(selectedDocumentItems[0].file_id)}
                  />
                </Tooltip>
              ) : (
                // Several documents: one token, so the composer stays one line tall. The tooltip
                // names them; the library panel is where single ones are ticked or unticked.
                <Tooltip
                  content={
                    <VStack gap={0.5}>
                      {selectedDocumentItems.map((document) => (
                        <Text key={document.file_id} type="inherit" color="inherit">{document.filename}</Text>
                      ))}
                    </VStack>
                  }
                  hasHoverIndication={false}
                  delay={300}
                >
                  <Token
                    label={`${selectedDocumentItems.length} documents`}
                    icon={<Icon icon={DocumentTextIcon} size="sm" />}
                    onClick={openLibrary}
                    onRemove={() => setSelectedDocuments([])}
                  />
                </Tooltip>
              )}
            </HStack>
          </ChatComposerDrawer>
        ) : undefined
      }
      headerActions={
        <Button
          label="Attach documents"
          tooltip="Attach documents"
          variant="ghost"
          size="sm"
          isIconOnly
          icon={<Icon icon={PaperClipIcon} size="sm" />}
          isDisabled={isSignedOut}
          onClick={attachDocuments}
        />
      }
      sendActions={<ChatDictationButton dictation={dictation} size="sm" label="Ask by voice" />}
    />
  );

  // Header of the library panel while it shows a cited passage: back to the list, where we are,
  // and close. A plain row rather than a Toolbar: the name takes the space left between the two
  // buttons and truncates, where a Toolbar keeps its content whole and wraps onto a second row.
  // Same padding and divider as the chat header, so both header lines meet.
  const renderPassageHeader = (onClose: () => void, closeLabel: string) => passageTarget ? (
    <Section variant="transparent" dividers={["bottom"]} padding={0}>
    <HStack gap={2} vAlign="center" paddingInline={3} paddingBlock={2}>
      <Button
        label="Back to library"
        variant="ghost"
        size="sm"
        isIconOnly
        icon={<Icon icon={ArrowLeftIcon} size="sm" />}
        onClick={() => setPassageTarget(null)}
      />
      <StackItem size="fill">
        <VStack gap={0}>
          <Text type="label" weight="semibold" maxLines={1}>
            {passageLocation?.filename ?? passageTarget.filename ?? "Document"}
          </Text>
          <Text type="supporting" color="secondary" maxLines={1}>
            {passageTarget.citation
              ? `Source ${passageTarget.citation}${passageLocation?.page ? ` · page ${passageLocation.page}` : ""}`
              : passageLocation?.pageCount
                ? `${passageLocation.pageCount} ${passageLocation.pageCount === 1 ? "page" : "pages"}`
                : "Document"}
          </Text>
        </VStack>
      </StackItem>
      <Button label={closeLabel} variant="ghost" size="sm" isIconOnly icon={<Icon icon={XMarkIcon} size="sm" />} onClick={onClose} />
    </HStack>
    </Section>
  ) : null;

  const emptyConversation = (
    <StartScreen
      documents={selectedDocumentItems.length ? selectedDocumentItems : documents}
      projectName={activeProject?.name}
      onAsk={(question) => void submitQuery(question)}
      onAdd={attachDocuments}
    />
  );

  return (
    <VStack height="100dvh">
    {/* The shell fills what the credit strip leaves; the strip spans the full window width. */}
    <AppShell sideNav={sideNav} style={shellFill}>
      <VStack ref={rootRef} style={root}>
        <style>{WORKSPACE_CSS}</style>
        <input
          ref={filePickerRef}
          type="file"
          accept={ACCEPTED_FILES}
          multiple
          hidden
          aria-hidden
          tabIndex={-1}
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = "";
            if (files.length) void uploadDocuments(files);
          }}
        />
        <input
          ref={(element) => {
            folderPickerRef.current = element;
            // Folder picking has no React prop; set the attribute browsers read.
            element?.setAttribute("webkitdirectory", "");
          }}
          type="file"
          multiple
          hidden
          aria-hidden
          tabIndex={-1}
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = "";
            if (!files.length) return;
            if (folderTargetRef.current === "new-project") addProjectFiles(files);
            else void uploadDocuments(files, { limit: MAX_FOLDER_FILES });
          }}
        />
        <VisuallyHidden as="h1">vw-brain research desk</VisuallyHidden>
        <HStack height="100%">
          {/* Chat column flexes to fill the space the library leaves */}
          <VStack style={chatColumn} className={isLibraryOpen ? "vw-chat-beside-handle" : undefined}>
            <Section variant="transparent" dividers={["bottom"]} padding={0}>
              {/* Same icon + label + supporting line and padding as the library toolbar, so both header lines meet. */}
              <HStack gap={2} vAlign="center" paddingInline={3} paddingBlock={2}>
                <Icon icon={ChatBubbleLeftRightIcon} size="sm" color="secondary" />
                <StackItem size="fill">
                  <VStack gap={0}>
                    <Text as="h2" type="label" weight="semibold" maxLines={1}>
                      {activeSession?.title || "New conversation"}
                    </Text>
                    <Text type="supporting" color="secondary" maxLines={1}>
                      {questionCount
                        ? `${activeProject ? `${activeProject.name} · ` : ""}${questionCount} ${questionCount === 1 ? "question" : "questions"}`
                        : "Ask anything about your documents"}
                    </Text>
                  </VStack>
                </StackItem>
                {messages.length > 0 && (
                  <StackItem>
                    <Button
                      label={activeProject ? `New chat in ${activeProject.name}` : "New conversation"}
                      variant="ghost"
                      size="sm"
                      isIconOnly
                      icon={<Icon icon={PencilSquareIcon} size="sm" />}
                      onClick={() => startNewConversation(activeProjectItem?.project_id)}
                    />
                  </StackItem>
                )}
                <StackItem>
                  <Button label="Library" variant="ghost" size="sm" icon={<Icon icon={BookOpenIcon} size="sm" />} onClick={toggleLibrary} />
                </StackItem>
              </HStack>
            </Section>
            {/* No scroll-to-bottom button: its slot sat empty above the composer and doubled the gap. Auto-scroll still works. */}
            <VStack ref={chatAreaRef} style={chatArea} className="vw-chat-area">
            <ChatLayout density="spacious" style={chatLayout} composer={composer} scrollButton={null}>
              <ChatMessageList isStreaming={busy} emptyState={emptyConversation}>
                {messages.map((message) =>
                  message.type === "user" ? (
                    <ChatMessage key={message.id} sender="user">
                      <ChatMessageBubble>{message.content}</ChatMessageBubble>
                    </ChatMessage>
                  ) : (
                    <AssistantMessage key={message.id} message={message} onOpenPassage={openPassage} />
                  ),
                )}
              </ChatMessageList>
            </ChatLayout>
            <QuestionRail questions={railQuestions} areaRef={chatAreaRef} />
            </VStack>
          </VStack>

          {/* Desktop split pane: resize handle + library panel */}
          {isLibraryOpen && (
            <>
              <ResizeHandle
                direction="horizontal"
                resizable={libraryResize.props}
                isReversed
                pillPlacement="start"
                hasDivider
                label="Resize library panel"
                className="vw-resize-handle"
              />
              <Card variant="transparent" height="100%" padding={0} className="vw-library-panel" style={libraryPanelWidthVar(libraryResize.size)}>
                {passageTarget && !isPassageInDialog ? (
                  <>
                    {renderPassageHeader(() => setIsLibraryOpen(false), "Close library")}
                    <DocumentViewer target={passageTarget} apiFetch={apiFetch} onLocate={setPassageLocation} />
                  </>
                ) : (
                <>
                <Toolbar
                  label="Library actions"
                  dividers={["bottom"]}
                  startContent={
                    <HStack gap={2} vAlign="center">
                      <Icon icon={BookOpenIcon} size="sm" color="secondary" />
                      <VStack gap={0}>
                        <Text type="label" weight="semibold">Library</Text>
                        <Text type="supporting" color="secondary">
                          {`${documents.length} ${documents.length === 1 ? "document" : "documents"}${activeProject ? ` in ${activeProject.name}` : ""}`}
                        </Text>
                      </VStack>
                    </HStack>
                  }
                  endContent={
                    <Button label="Close library" variant="ghost" size="sm" isIconOnly icon={<Icon icon={XMarkIcon} size="sm" />} onClick={() => setIsLibraryOpen(false)} />
                  }
                />
                <LibraryBody {...libraryProps} />
                </>
                )}
              </Card>
            </>
          )}
        </HStack>
      </VStack>

      {/* Narrow screens: the library opens full screen */}
      <Dialog isOpen={isLibraryDialogOpen} onOpenChange={setIsLibraryDialogOpen} purpose="info" variant="fullscreen">
        <Layout
          header={
            passageTarget && isPassageInDialog ? (
              renderPassageHeader(() => setIsLibraryDialogOpen(false), "Close")
            ) : (
              <DialogHeader
                title="Library"
                subtitle={`${documents.length} ${documents.length === 1 ? "document" : "documents"}${activeProject ? ` in ${activeProject.name}` : ""}`}
                hasDivider
                onOpenChange={setIsLibraryDialogOpen}
              />
            )
          }
          content={
            <LayoutContent padding={0}>
              {/* The dialog keeps its content mounted while closed; load the document only when it shows. */}
              {passageTarget && isPassageInDialog && isLibraryDialogOpen ? (
                <VStack height="100%">
                  <DocumentViewer target={passageTarget} apiFetch={apiFetch} onLocate={setPassageLocation} />
                </VStack>
              ) : (
                <VStack height="100%">
                  <LibraryBody {...libraryProps} />
                </VStack>
              )}
            </LayoutContent>
          }
        />
      </Dialog>

      <Dialog isOpen={projectDialog != null} onOpenChange={(isOpen) => !isOpen && setProjectDialog(null)} purpose="form" width={projectDialog?.mode === "create" ? 520 : undefined}>
        <VStack gap={4}>
          <DialogHeader
            title={projectDialog?.mode === "rename" ? "Rename project" : "New project"}
            subtitle={projectDialog?.mode === "rename" ? undefined : "A project keeps its own documents and conversations. Answers only use the documents in it."}
            hasDivider={false}
            onOpenChange={(isOpen) => !isOpen && setProjectDialog(null)}
          />
          <TextInput
            label="Name"
            placeholder="For example, Client onboarding"
            value={projectDialog?.name ?? ""}
            onChange={(name) => setProjectDialog((current) => (current ? { ...current, name } : current))}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void commitProjectDialog();
              }
            }}
            hasAutoFocus
          />
          {projectDialog?.mode === "create" && (
            <VStack gap={2}>
              <FileInput
                label="Documents (optional)"
                description="PDF, DOCX or TXT files, or a whole folder of them."
                placeholder="Drop files here or browse"
                mode="dropzone"
                accept={ACCEPTED_FILES}
                isMultiple
                value={null}
                onChange={(picked) => addProjectFiles(Array.isArray(picked) ? picked : picked ? [picked] : [])}
              />
              <HStack gap={2} vAlign="center">
                <StackItem size="static">
                  <Button label="Choose a folder" variant="secondary" size="sm" icon={<Icon icon={FolderOpenIcon} size="sm" />} onClick={() => pickFolder("new-project")} />
                </StackItem>
                <StackItem size="fill">
                  <Text type="supporting" color="secondary">{`Adds every PDF, DOCX and TXT file inside, up to ${MAX_FOLDER_FILES}.`}</Text>
                </StackItem>
              </HStack>
              {projectDialog.files.length > 0 && (
                <VStack gap={1}>
                  <HStack gap={2} vAlign="center" hAlign="between">
                    <Text type="label" weight="semibold">
                      {`${projectDialog.files.length} ${projectDialog.files.length === 1 ? "document" : "documents"} to add`}
                    </Text>
                    <Button label="Clear" variant="ghost" size="sm" onClick={() => setProjectDialog((current) => (current ? { ...current, files: [], skipped: 0 } : current))} />
                  </HStack>
                  <List>
                    {projectDialog.files.slice(0, 4).map((file) => (
                      <ListItem
                        key={`${file.webkitRelativePath || file.name}:${file.size}`}
                        startContent={<Icon icon={DocumentTextIcon} color="secondary" />}
                        label={file.name}
                        description={file.webkitRelativePath ? file.webkitRelativePath.split("/").slice(0, -1).join(" / ") : formatBytes(file.size)}
                        endContent={
                          <Button
                            label={`Remove ${file.name}`}
                            variant="ghost"
                            size="sm"
                            isIconOnly
                            icon={<Icon icon={XMarkIcon} size="sm" />}
                            onClick={() => setProjectDialog((current) => (current ? { ...current, files: current.files.filter((item) => item !== file) } : current))}
                          />
                        }
                      />
                    ))}
                  </List>
                  {projectDialog.files.length > 4 && (
                    <Text type="supporting" color="secondary">{`and ${projectDialog.files.length - 4} more`}</Text>
                  )}
                </VStack>
              )}
              {Boolean(projectDialog.skipped) && (
                <Text type="supporting" color="secondary">
                  {`${projectDialog.skipped} ${projectDialog.skipped === 1 ? "file was" : "files were"} left out: only PDF, DOCX and TXT files can be added.`}
                </Text>
              )}
              <Text type="supporting" color="secondary">You can add more later from the project&apos;s library, with Add or by dropping files on it.</Text>
            </VStack>
          )}
          <HStack gap={2} hAlign="end">
            <Button label="Cancel" variant="ghost" onClick={() => setProjectDialog(null)} />
            <Button
              label={projectDialog?.mode === "rename" ? "Save" : projectDialog?.files.length ? `Create and add ${projectDialog.files.length}` : "Create project"}
              variant="primary"
              isDisabled={!projectDialog?.name.trim()}
              onClick={() => void commitProjectDialog()}
            />
          </HStack>
        </VStack>
      </Dialog>

      <AlertDialog
        isOpen={projectToDelete != null}
        onOpenChange={(isOpen) => !isOpen && setProjectToDelete(null)}
        title={`Delete ${projectToDelete?.name ?? "this project"}?`}
        description={projectToDelete
          ? `Its ${projectToDelete.document_count} ${projectToDelete.document_count === 1 ? "document" : "documents"} and ${projectToDelete.conversation_count} ${projectToDelete.conversation_count === 1 ? "conversation" : "conversations"} will be removed. This cannot be undone.`
          : ""}
        actionLabel="Delete project"
        onAction={() => void confirmDeleteProject()}
      />

      <Dialog isOpen={isArchiveOpen} onOpenChange={setIsArchiveOpen} purpose="info" width={520}>
        <VStack gap={4}>
          <DialogHeader
            title="Archived"
            subtitle="Archived projects and conversations stay out of the sidebar. Restore one to use it again."
            hasDivider={false}
            onOpenChange={setIsArchiveOpen}
          />
          {archivedCount === 0 ? (
            <Text color="secondary">Nothing is archived.</Text>
          ) : (
            <VStack gap={4}>
              {archivedProjects.length > 0 && (
                <VStack gap={1}>
                  <Text type="label" weight="semibold" color="secondary">Projects</Text>
                  <List>
                    {archivedProjects.map((project) => (
                      <ListItem
                        key={project.project_id}
                        startContent={<Icon icon={FolderIcon} color="secondary" />}
                        label={project.name}
                        description={`${project.document_count} ${project.document_count === 1 ? "document" : "documents"} · ${project.conversation_count} ${project.conversation_count === 1 ? "chat" : "chats"}`}
                        endContent={
                          <HStack gap={1}>
                            <Button label="Restore" size="sm" variant="secondary" icon={<Icon icon={ArrowUturnLeftIcon} />} onClick={() => void setProjectArchived(project, false)} />
                            <Button label={`Delete ${project.name}`} size="sm" variant="ghost" isIconOnly icon={<Icon icon={TrashIcon} />} onClick={() => void askDeleteProject(project)} />
                          </HStack>
                        }
                      />
                    ))}
                  </List>
                </VStack>
              )}
              {archivedSessions.length > 0 && (
                <VStack gap={1}>
                  <Text type="label" weight="semibold" color="secondary">Conversations</Text>
                  <List>
                    {archivedSessions.map((session) => (
                      <ListItem
                        key={session.session_id}
                        startContent={<Icon icon={ChatBubbleLeftIcon} color="secondary" />}
                        label={session.title}
                        description={projectNameOf(session.project_id)}
                        endContent={
                          <HStack gap={1}>
                            <Button label="Restore" size="sm" variant="secondary" icon={<Icon icon={ArrowUturnLeftIcon} />} onClick={() => void setSessionArchived(session, false)} />
                            <Button label={`Delete ${session.title}`} size="sm" variant="ghost" isIconOnly icon={<Icon icon={TrashIcon} />} onClick={() => setSessionToDelete(session)} />
                          </HStack>
                        }
                      />
                    ))}
                  </List>
                </VStack>
              )}
            </VStack>
          )}
        </VStack>
      </Dialog>

      <Dialog isOpen={renameTarget != null} onOpenChange={(isOpen) => !isOpen && setRenameTarget(null)} purpose="form">
        <VStack gap={4}>
          <DialogHeader title="Rename conversation" hasDivider={false} onOpenChange={(isOpen) => !isOpen && setRenameTarget(null)} />
          <TextInput
            label="Title"
            value={renameValue}
            onChange={setRenameValue}
            onKeyDown={(event) => {
              // Handle Enter here so the key press does not reach the menu button focus returns to.
              if (event.key === "Enter") {
                event.preventDefault();
                void commitRename();
              }
            }}
            hasAutoFocus
          />
          <HStack gap={2} hAlign="end">
            <Button label="Cancel" variant="ghost" onClick={() => setRenameTarget(null)} />
            <Button label="Save" variant="primary" isDisabled={!renameValue.trim()} onClick={() => void commitRename()} />
          </HStack>
        </VStack>
      </Dialog>

      <AlertDialog
        isOpen={sessionToDelete != null}
        onOpenChange={(isOpen) => !isOpen && setSessionToDelete(null)}
        title="Delete conversation?"
        description={`“${sessionToDelete?.title ?? "This conversation"}” and its messages will be removed. This cannot be undone.`}
        actionLabel="Delete"
        onAction={() => void confirmDeleteSession()}
      />

      <AlertDialog
        isOpen={documentToDelete != null}
        onOpenChange={(isOpen) => !isOpen && setDocumentToDelete(null)}
        title="Delete document?"
        description={`“${documentToDelete?.filename ?? "This document"}” will be removed from your library and from search. This cannot be undone.`}
        actionLabel="Delete"
        onAction={() => void confirmDeleteDocument()}
      />

      {!LOCAL_AUTH_MODE && firebaseAuth && (
        <Dialog isOpen={isLoginOpen} onOpenChange={setIsLoginOpen} purpose="required" width={420}>
          <VStack gap={4} padding={2}>
            <Icon icon={SparklesIcon} size="lg" color="accent" />
            <VStack gap={2}>
              <Heading level={2}>Welcome to vw-brain</Heading>
              <Text color="secondary">
                Sign in with Google to reach your private document library and ask questions across it.
              </Text>
            </VStack>
            <Button label="Continue with Google" variant="primary" width="100%" onClick={() => void handleSignIn()} />
          </VStack>
        </Dialog>
      )}
    </AppShell>
    <VisionWrapperCredit mode={mode} />
    </VStack>
  );
}
