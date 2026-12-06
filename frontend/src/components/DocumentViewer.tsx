"use client";

import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import type { PDFDocumentProxy } from "pdfjs-dist";

import { HStack, StackItem, VStack } from "@astryxdesign/core/Layout";
import { Card } from "@astryxdesign/core/Card";
import { EmptyState } from "@astryxdesign/core/EmptyState";
import { Icon } from "@astryxdesign/core/Icon";
import { Spinner } from "@astryxdesign/core/Spinner";
import { Text } from "@astryxdesign/core/Text";
import { Button } from "@astryxdesign/core/Button";
import {
  DocumentTextIcon, ExclamationTriangleIcon, MagnifyingGlassMinusIcon, MagnifyingGlassPlusIcon,
} from "@heroicons/react/24/outline";

/**
 * The passage a citation points to, or a whole document opened from the library (`documentId`
 * without `chunkId`). `requestId` changes on every click, so a repeat click scrolls again.
 */
export type PassageTarget = {
  chunkId?: string;
  documentId?: string;
  filename?: string;
  citation?: number;
  requestId: number;
  /** The sentence of the answer the citation backs, used to find the exact lines in the chunk. */
  claim?: string;
};

/** Where the passage was found, for the panel header. */
export type PassageLocation = { filename: string; page?: number; pageCount?: number };

type ApiFetch = (path: string, signal?: AbortSignal) => Promise<Response>;

type Chunk = { text: string; document_id: string; filename?: string; chunk_index?: number };
/** A highlight box as fractions of its page, so it holds at any rendered size. */
type Box = { left: number; top: number; width: number; height: number };
type PageSize = { width: number; height: number };
/** What a page shows: the lines that back the claim, and the extent of the whole cited chunk. */
type PageMarks = { focus: Box[]; band: { top: number; bottom: number } | null };

type ViewerState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "passage"; passage: string; note: string }
  | { status: "pdf"; pdf: PDFDocumentProxy; pages: PageSize[]; marks: Map<number, PageMarks>; firstPage: number | null; isWhole?: boolean };

let pdfjsModule: Promise<typeof import("pdfjs-dist")> | null = null;
function loadPdfjs() {
  pdfjsModule ??= import("pdfjs-dist").then((pdfjs) => {
    pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();
    return pdfjs;
  });
  return pdfjsModule;
}

// Stored chunks are cleaned text (whitespace, hyphenation, page markers), so both sides are
// compared on letters and digits alone.
const normalize = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");

// Extraction marks page breaks as "--- Page 19 ---" inside chunks; the PDF itself has no such text.
const stripPageMarkers = (text: string) => text.replace(/-{2,}\s*Page\s+\d+\s*-{2,}/gi, " ").replace(/\s{2,}/g, " ").trim();

/** Finds the chunk in the document's text: whole if it can, else from anchors near its two ends. */
function locate(haystack: string, needle: string): [number, number] | null {
  if (!needle) return null;
  const direct = haystack.indexOf(needle);
  if (direct >= 0) return [direct, direct + needle.length];

  const probe = Math.min(40, needle.length);
  let start = -1;
  for (let offset = 0; offset + probe <= needle.length; offset += 20) {
    const at = haystack.indexOf(needle.slice(offset, offset + probe));
    if (at >= 0) {
      start = Math.max(0, at - offset);
      break;
    }
  }
  let end = -1;
  for (let offset = needle.length; offset - probe >= 0; offset -= 20) {
    const at = haystack.indexOf(needle.slice(offset - probe, offset), Math.max(0, start));
    if (at >= 0) {
      end = at + probe + (needle.length - offset);
      break;
    }
  }
  if (start < 0 && end < 0) return null;
  if (start < 0) start = Math.max(0, end - needle.length);
  if (end <= start || end - start > needle.length * 1.5) end = start + needle.length;
  return [start, Math.min(end, haystack.length)];
}

// Words that say nothing about which line a claim came from.
const STOP_WORDS = new Set(
  ("the and for with from that this these those are was were been being has have had its into than then also can will may " +
    "must not our your their they them which who what when where how all any each per via such more most other some only " +
    "both between within without about over under after before while there here very just like use used using")
    .split(" "),
);

/** The distinctive words of a text, roughly stemmed so "filings" meets "filing". */
function keywords(text: string) {
  const words = new Set<string>();
  for (const word of text.toLowerCase().split(/[^\p{L}\p{N}]+/u)) {
    if (word.length < 3 || STOP_WORDS.has(word)) continue;
    words.add(word.length > 4 ? word.replace(/(ing|ed|es|s)$/, "") : word);
  }
  return words;
}

/**
 * How telling each word is in this document, from 0 (on every line) to 1 (on one line), so a
 * common word such as "filing" cannot stretch a highlight on its own.
 */
function wordWeights(allPieces: { raw: string }[]) {
  const lines = new Map<string, number>();
  for (const piece of allPieces) keywords(piece.raw).forEach((word) => lines.set(word, (lines.get(word) ?? 0) + 1));
  const scale = Math.log(allPieces.length + 1);
  return (word: string) => Math.log((allPieces.length + 1) / ((lines.get(word) ?? 0) + 1)) / scale;
}

// What one character of highlight costs: a line has to add telling words to be worth including.
const LENGTH_COST = 1 / 130;

/**
 * The run of text pieces in the chunk that best covers the claim's words: at most a few lines,
 * trimmed to start and end on a matching piece. Null when nothing matches clearly enough.
 */
function focusRun(pieces: { raw: string }[], claim: string | undefined, weight: (word: string) => number): [number, number] | null {
  if (!claim) return null;
  const wanted = keywords(claim);
  if (wanted.size < 2) return null;
  const words = pieces.map((piece) => keywords(piece.raw));
  // Enough of the claim's words to be sure: 30% of them, but never more than 4, since a long
  // claim is often backed by a short line or table row.
  const required = Math.min(4, Math.max(2, Math.ceil(wanted.size * 0.3)));
  let best: { score: number; covered: number; start: number; end: number } | null = null;
  for (let start = 0; start < pieces.length; start += 1) {
    if (![...words[start]].some((word) => wanted.has(word))) continue;
    const covered = new Set<string>();
    let length = 0;
    for (let end = start; end < pieces.length; end += 1) {
      length += pieces[end].raw.length;
      if (length > 360 && end > start) break;
      words[end].forEach((word) => wanted.has(word) && covered.add(word));
      if (![...words[end]].some((word) => wanted.has(word))) continue;
      let score = -length * LENGTH_COST;
      covered.forEach((word) => (score += weight(word)));
      if (covered.size >= required && (!best || score > best.score)) best = { score, covered: covered.size, start, end };
    }
  }
  return best ? [best.start, best.end] : null;
}

/** Joins boxes on the same line into one, so a highlighted line reads as a single stroke. */
function mergeLines(boxes: Box[]) {
  const sorted = [...boxes].sort((a, b) => a.top - b.top || a.left - b.left);
  const merged: Box[] = [];
  for (const box of sorted) {
    const last = merged[merged.length - 1];
    if (last && Math.abs(last.top - box.top) < 0.004 && box.left <= last.left + last.width + 0.02) {
      const right = Math.max(last.left + last.width, box.left + box.width);
      last.height = Math.max(last.height, box.height);
      last.width = right - last.left;
    } else {
      merged.push({ ...box });
    }
  }
  return merged;
}

async function readError(response: Response, fallback: string) {
  const body = await response.json().catch(() => ({}));
  return typeof body.detail === "string" ? body.detail : fallback;
}

type Opened = { state: ViewerState; location: PassageLocation };

/** A whole document from the library: PDFs page by page, text files as text. */
async function openDocument(documentId: string, filename: string, apiFetch: ApiFetch, signal: AbortSignal): Promise<Opened> {
  const location = { filename };
  const response = await apiFetch(`/documents/${encodeURIComponent(documentId)}/file`, signal);
  if (!response.ok) {
    const message = response.status === 404
      ? "The original file isn't stored for this document. Upload it again to view it here."
      : await readError(response, "The document could not be opened.");
    return { state: { status: "error", message }, location };
  }
  const type = response.headers.get("content-type") ?? "";
  if (type.startsWith("text/")) {
    return { state: { status: "passage", passage: await response.text(), note: "" }, location };
  }
  if (!type.includes("pdf")) {
    return {
      state: { status: "error", message: "Word documents can't be shown here yet. Answers still use them, and citations show the passage they quote." },
      location,
    };
  }
  const [pdfjs, data] = await Promise.all([loadPdfjs(), response.arrayBuffer()]);
  const pdf = await pdfjs.getDocument({ data }).promise;
  const pages: PageSize[] = [];
  for (let number = 1; number <= pdf.numPages; number += 1) {
    const viewport = (await pdf.getPage(number)).getViewport({ scale: 1 });
    pages.push({ width: viewport.width, height: viewport.height });
  }
  if (signal.aborted) {
    void pdf.destroy();
    throw new DOMException("Superseded", "AbortError");
  }
  return { state: { status: "pdf", pdf, pages, marks: new Map(), firstPage: null, isWhole: true }, location: { filename, pageCount: pages.length } };
}

async function openPassage(target: PassageTarget, apiFetch: ApiFetch, signal: AbortSignal): Promise<Opened> {
  const fallbackName = target.filename ?? "Document";
  if (!target.chunkId && target.documentId) return openDocument(target.documentId, fallbackName, apiFetch, signal);
  if (!target.chunkId) {
    return {
      state: { status: "error", message: "This answer was saved without a link to its passage." },
      location: { filename: fallbackName },
    };
  }

  const chunkResponse = await apiFetch(`/documents/chunks/${encodeURIComponent(target.chunkId)}`, signal);
  if (!chunkResponse.ok) {
    return {
      state: { status: "error", message: await readError(chunkResponse, "The cited passage could not be found. Its document may have been removed.") },
      location: { filename: fallbackName },
    };
  }
  const raw = (await chunkResponse.json()) as Chunk;
  const chunk = { ...raw, text: stripPageMarkers(raw.text) };
  const filename = chunk.filename ?? fallbackName;

  const fileResponse = await apiFetch(`/documents/${encodeURIComponent(chunk.document_id)}/file`, signal);
  if (!fileResponse.ok) {
    const note = fileResponse.status === 404
      ? "The original file isn't stored for this document yet. Upload it again to see the passage in place."
      : await readError(fileResponse, "The document could not be opened.");
    return { state: { status: "passage", passage: chunk.text, note }, location: { filename } };
  }
  if (!(fileResponse.headers.get("content-type") ?? "").includes("pdf")) {
    return {
      state: { status: "passage", passage: chunk.text, note: "Only PDFs open in place. Here is the cited passage." },
      location: { filename },
    };
  }

  const [pdfjs, data] = await Promise.all([loadPdfjs(), fileResponse.arrayBuffer()]);
  const pdf = await pdfjs.getDocument({ data }).promise;
  if (signal.aborted) {
    void pdf.destroy();
    throw new DOMException("Superseded", "AbortError");
  }

  // Lay the whole text out as one string, remembering which box each piece came from.
  const pages: PageSize[] = [];
  const pieces: { page: number; start: number; end: number; box: Box; raw: string }[] = [];
  let text = "";
  for (let number = 1; number <= pdf.numPages; number += 1) {
    const page = await pdf.getPage(number);
    const viewport = page.getViewport({ scale: 1 });
    pages.push({ width: viewport.width, height: viewport.height });
    const content = await page.getTextContent();
    for (const item of content.items) {
      if (!("str" in item)) continue;
      const piece = normalize(item.str);
      if (!piece) continue;
      const tx = pdfjs.Util.transform(viewport.transform, item.transform);
      const height = Math.hypot(tx[2], tx[3]);
      pieces.push({
        raw: item.str,
        page: number,
        start: text.length,
        end: text.length + piece.length,
        box: {
          left: tx[4] / viewport.width,
          top: (tx[5] - height) / viewport.height,
          width: item.width / viewport.width,
          height: (height * 1.2) / viewport.height,
        },
      });
      text += piece;
    }
  }

  // The chunk's pieces, then the few lines in it that back the claim.
  const range = locate(text, normalize(chunk.text));
  const inChunk = range ? pieces.filter((piece) => piece.end > range[0] && piece.start < range[1]) : [];
  const run = focusRun(inChunk, target.claim, wordWeights(pieces));
  const focused = run ? inChunk.slice(run[0], run[1] + 1) : inChunk;

  const marks = new Map<number, PageMarks>();
  const marksOf = (page: number) => {
    const existing = marks.get(page);
    if (existing) return existing;
    const created: PageMarks = { focus: [], band: null };
    marks.set(page, created);
    return created;
  };
  // A margin band shows the whole chunk only when the highlight is narrower than it.
  if (run) {
    for (const piece of inChunk) {
      const entry = marksOf(piece.page);
      const bottom = piece.box.top + piece.box.height;
      entry.band = entry.band
        ? { top: Math.min(entry.band.top, piece.box.top), bottom: Math.max(entry.band.bottom, bottom) }
        : { top: piece.box.top, bottom };
    }
  }
  for (const piece of focused) marksOf(piece.page).focus.push(piece.box);
  for (const entry of marks.values()) entry.focus = mergeLines(entry.focus);

  const focusPages = [...marks.entries()].filter(([, entry]) => entry.focus.length).map(([page]) => page);
  const firstPage = focusPages.length ? Math.min(...focusPages) : null;
  return {
    state: { status: "pdf", pdf, pages, marks, firstPage },
    location: { filename, page: firstPage ?? undefined },
  };
}

// Zoom is relative to the panel's width: 1 fits a page edge to edge.
const ZOOM_STEPS = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4];
const MIN_ZOOM = ZOOM_STEPS[0];
const MAX_ZOOM = ZOOM_STEPS[ZOOM_STEPS.length - 1];
const clampZoom = (zoom: number) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
// Browsers refuse or blank canvases past about 16.7M pixels (iOS Safari); a page that would be
// larger at a high zoom is drawn at the most that fits and stretched the rest of the way.
const MAX_CANVAS_PIXELS = 16_000_000;

/**
 * One page, drawn at exactly one canvas pixel per screen pixel. `pixelWidth` is in device pixels,
 * and the page's CSS size is derived from it, so the browser never resamples the canvas (a
 * resampled canvas is what makes text look soft, notably at 125% and 150% display scaling).
 */
function PdfPage({
  pdf, number, size, pixelWidth, dpr, marks, isFirstMatch,
}: {
  pdf: PDFDocumentProxy; number: number; size: PageSize; pixelWidth: number; dpr: number;
  marks: PageMarks | undefined; isFirstMatch: boolean;
}) {
  const pageRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isNear, setIsNear] = useState(isFirstMatch);
  const pixelHeight = Math.round((pixelWidth * size.height) / size.width);

  // Draw pages only while they are near the view, so long documents open quickly and zoomed-in
  // pages far away give their memory back.
  useEffect(() => {
    const element = pageRef.current;
    if (!element) return;
    const observer = new IntersectionObserver(([entry]) => setIsNear(entry.isIntersecting), { rootMargin: "1200px 1200px" });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (!isNear || !pixelWidth) {
      canvas.width = 0;
      canvas.height = 0;
      return;
    }
    let cancelled = false;
    let task: { cancel: () => void; promise: Promise<void> } | null = null;
    const fit = Math.min(1, Math.sqrt(MAX_CANVAS_PIXELS / (pixelWidth * pixelHeight)));
    const drawWidth = Math.floor(pixelWidth * fit);
    const drawHeight = Math.floor(pixelHeight * fit);
    // While zooming, the old drawing stays up (stretched) until the new one is ready; a short wait
    // keeps a pinch from starting a render on every step.
    const timer = window.setTimeout(() => {
      void pdf.getPage(number).then((page) => {
        if (cancelled) return;
        const viewport = page.getViewport({ scale: drawWidth / size.width });
        const buffer = document.createElement("canvas");
        buffer.width = drawWidth;
        buffer.height = drawHeight;
        task = page.render({ canvas: buffer, viewport });
        task.promise
          .then(() => {
            if (cancelled) return;
            canvas.width = drawWidth;
            canvas.height = drawHeight;
            canvas.getContext("2d")?.drawImage(buffer, 0, 0);
          })
          .catch(() => undefined)
          .finally(() => {
            buffer.width = 0;
            buffer.height = 0;
          });
      });
    }, canvas.width ? 120 : 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      task?.cancel();
    };
  }, [isNear, pixelWidth, pixelHeight, pdf, number, size.width]);

  return (
    <section
      ref={pageRef}
      aria-label={`Page ${number}`}
      className="vw-pdf-page"
      style={{ width: `${pixelWidth / dpr}px`, height: `${pixelHeight / dpr}px` }}
    >
      <canvas ref={canvasRef} className="vw-pdf-canvas" />
      {marks?.band && (
        <mark
          aria-hidden
          className="vw-pdf-band"
          style={{ top: `${marks.band.top * 100}%`, height: `${(marks.band.bottom - marks.band.top) * 100}%` }}
        />
      )}
      {(marks?.focus ?? []).map((box, index) => (
        <mark
          key={index}
          aria-hidden
          className="vw-pdf-highlight"
          data-first={isFirstMatch && index === 0 ? "true" : undefined}
          style={{
            left: `${box.left * 100}%`,
            top: `${box.top * 100}%`,
            width: `${box.width * 100}%`,
            height: `${box.height * 100}%`,
          }}
        />
      ))}
    </section>
  );
}

export function DocumentViewer({
  target, apiFetch, onLocate,
}: { target: PassageTarget; apiFetch: ApiFetch; onLocate: (location: PassageLocation) => void }) {
  const [state, setState] = useState<ViewerState>({ status: "loading" });
  const [width, setWidth] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [dpr, setDpr] = useState(() => (typeof window === "undefined" ? 1 : window.devicePixelRatio || 1));
  const [isPanning, setIsPanning] = useState(false);
  const scrollerRef = useRef<HTMLElement>(null);
  // The point that stays under the pointer (or the panel's centre) while the zoom changes.
  const zoomAnchorRef = useRef<{ x: number; y: number; left: number; top: number; from: number } | null>(null);
  const scrolledForRef = useRef<ViewerState | null>(null);
  const onLocateRef = useRef(onLocate);
  onLocateRef.current = onLocate;
  const apiFetchRef = useRef(apiFetch);
  apiFetchRef.current = apiFetch;

  useEffect(() => {
    const controller = new AbortController();
    setState({ status: "loading" });
    onLocateRef.current({ filename: target.filename ?? "Document" });
    openPassage(target, apiFetchRef.current, controller.signal)
      .then(({ state: next, location }) => {
        if (controller.signal.aborted) {
          if (next.status === "pdf") void next.pdf.destroy();
          return;
        }
        setState(next);
        onLocateRef.current(location);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted || (error instanceof DOMException && error.name === "AbortError")) return;
        setState({ status: "error", message: "The document could not be opened." });
      });
    return () => controller.abort();
    // Re-open on every click, including a repeat click on the same citation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target.requestId]);

  // Release the previous document when another one replaces it.
  useEffect(() => {
    if (state.status !== "pdf") return;
    const { pdf } = state;
    return () => void pdf.destroy();
  }, [state]);

  // Pages are drawn at the panel's width, and redrawn when it is resized.
  useLayoutEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller || state.status !== "pdf") return;
    let frame = 0;
    // At zoom 1 pages span the panel edge to edge; the fractional width keeps them pixel-exact.
    const measure = () => setWidth(scroller.getBoundingClientRect().width);
    measure();
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    });
    observer.observe(scroller);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [state.status]);

  // Redraw when the display scale changes (browser zoom, or the window moving to another screen).
  useEffect(() => {
    const query = window.matchMedia(`(resolution: ${dpr}dppx)`);
    const update = () => setDpr(window.devicePixelRatio || 1);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, [dpr]);

  // Page width in device pixels. A page narrower than the panel is centred, so the space either
  // side is kept to whole device pixels too.
  const panelPixels = Math.round(width * dpr);
  let pagePixels = Math.round(width * zoom * dpr);
  if (pagePixels < panelPixels && (panelPixels - pagePixels) % 2) pagePixels -= 1;
  const pageWidth = pagePixels / dpr;

  const zoomTo = (next: number, point?: { clientX: number; clientY: number }) => {
    const scroller = scrollerRef.current;
    const target = clampZoom(Math.round(next * 100) / 100);
    if (!scroller || target === zoom) return;
    const rect = scroller.getBoundingClientRect();
    const x = point ? point.clientX - rect.left : rect.width / 2;
    const y = point ? point.clientY - rect.top : rect.height / 2;
    zoomAnchorRef.current ??= { x, y, left: scroller.scrollLeft + x, top: scroller.scrollTop + y, from: pageWidth };
    setZoom(target);
  };
  const zoomStep = (direction: 1 | -1) => {
    const next = direction > 0
      ? ZOOM_STEPS.find((step) => step > zoom + 0.01)
      : [...ZOOM_STEPS].reverse().find((step) => step < zoom - 0.01);
    zoomTo(next ?? (direction > 0 ? MAX_ZOOM : MIN_ZOOM));
  };

  // Keep the anchored point in place after a zoom.
  useLayoutEffect(() => {
    const scroller = scrollerRef.current;
    const anchor = zoomAnchorRef.current;
    if (!scroller || !anchor) return;
    zoomAnchorRef.current = null;
    if (!anchor.from) return;
    const ratio = pageWidth / anchor.from;
    scroller.scrollLeft = anchor.left * ratio - anchor.x;
    scroller.scrollTop = anchor.top * ratio - anchor.y;
  }, [pageWidth]);

  // Ctrl + wheel, and a trackpad pinch (which browsers send as one), zoom around the pointer.
  const zoomRef = useRef(zoomTo);
  zoomRef.current = zoomTo;
  const currentZoomRef = useRef(zoom);
  currentZoomRef.current = zoom;
  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller || state.status !== "pdf") return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
      zoomRef.current(currentZoomRef.current * Math.exp(-delta * 0.0025), event);
    };
    scroller.addEventListener("wheel", onWheel, { passive: false });
    return () => scroller.removeEventListener("wheel", onWheel);
  }, [state.status]);

  // When a page is wider than the panel, drag with the mouse to move around it.
  const canPan = pagePixels > panelPixels;
  const panRef = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const onPointerDown = (event: ReactPointerEvent<HTMLElement>) => {
    const scroller = scrollerRef.current;
    if (!canPan || !scroller || event.pointerType !== "mouse" || event.button !== 0) return;
    panRef.current = { x: event.clientX, y: event.clientY, left: scroller.scrollLeft, top: scroller.scrollTop };
    scroller.setPointerCapture(event.pointerId);
    setIsPanning(true);
  };
  const onPointerMove = (event: ReactPointerEvent<HTMLElement>) => {
    const scroller = scrollerRef.current;
    const pan = panRef.current;
    if (!scroller || !pan) return;
    scroller.scrollLeft = pan.left - (event.clientX - pan.x);
    scroller.scrollTop = pan.top - (event.clientY - pan.y);
  };
  const endPan = () => {
    panRef.current = null;
    setIsPanning(false);
  };

  // Bring the passage into view, a third of the way down the panel, once per opened document.
  useEffect(() => {
    const scroller = scrollerRef.current;
    if (state.status !== "pdf" || !width || !scroller || scrolledForRef.current === state) return;
    scrolledForRef.current = state;
    const mark = scroller.querySelector<HTMLElement>("[data-first='true']");
    if (!mark) {
      scroller.scrollTo({ top: 0, left: 0 });
      return;
    }
    const markRect = mark.getBoundingClientRect();
    const scrollerRect = scroller.getBoundingClientRect();
    scroller.scrollTo({
      top: scroller.scrollTop + markRect.top - scrollerRect.top - scroller.clientHeight / 3,
      left: Math.max(0, scroller.scrollLeft + markRect.left - scrollerRect.left - scroller.clientWidth / 8),
      behavior: "smooth",
    });
  }, [state, width]);

  if (state.status === "loading") {
    return (
      <StackItem size="fill">
        <VStack height="100%" hAlign="center" vAlign="center" gap={2}>
          <Spinner size="md" />
          <Text type="supporting" color="secondary">{target.chunkId ? "Opening the cited passage…" : "Opening the document…"}</Text>
        </VStack>
      </StackItem>
    );
  }

  if (state.status === "error") {
    return (
      <StackItem size="fill">
        <VStack height="100%" vAlign="center" padding={4}>
          <EmptyState
            isCompact
            icon={<Icon icon={ExclamationTriangleIcon} size="lg" color="secondary" />}
            title={target.chunkId ? "Couldn't open this passage" : "Couldn't open this document"}
            description={state.message}
          />
        </VStack>
      </StackItem>
    );
  }

  if (state.status === "passage") {
    return (
      <StackItem size="fill" isScrollable>
        <VStack gap={3} padding={4}>
          {state.note && <Text type="supporting" color="secondary">{state.note}</Text>}
          <Card padding={3} className="vw-passage-card">
            <HStack gap={2} vAlign="start">
              <Icon icon={DocumentTextIcon} size="sm" color="accent" />
              <StackItem size="fill">
                <Text>{state.passage}</Text>
              </StackItem>
            </HStack>
          </Card>
        </VStack>
      </StackItem>
    );
  }

  return (
    <StackItem size="fill" className="vw-pdf-viewer">
      <VStack height="100%">
        {state.firstPage == null && !state.isWhole && (
          <VStack padding={3}>
            <Text type="supporting" color="secondary">
              The exact passage couldn&apos;t be matched in this file, so the document opens at the start.
            </Text>
          </VStack>
        )}
        <StackItem
          size="fill"
          isScrollable
          ref={scrollerRef}
          className="vw-pdf-scroller"
          data-pan={canPan ? (isPanning ? "active" : "ready") : undefined}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endPan}
          onPointerCancel={endPan}
        >
          <VStack gap={1} hAlign="center" className="vw-pdf-pages">
            {state.pages.map((size, index) => (
              <PdfPage
                key={index}
                pdf={state.pdf}
                number={index + 1}
                size={size}
                pixelWidth={pagePixels}
                dpr={dpr}
                marks={state.marks.get(index + 1)}
                isFirstMatch={state.firstPage === index + 1}
              />
            ))}
          </VStack>
        </StackItem>
        <HStack gap={0.5} vAlign="center" className="vw-pdf-zoom">
          <Button
            label="Zoom out"
            variant="ghost"
            size="sm"
            isIconOnly
            icon={<Icon icon={MagnifyingGlassMinusIcon} size="sm" />}
            isDisabled={zoom <= MIN_ZOOM}
            onClick={() => zoomStep(-1)}
          />
          <Button
            label="Fit to width"
            tooltip="Fit to width"
            variant="ghost"
            size="sm"
            onClick={() => zoomTo(1)}
          >
            {`${Math.round(zoom * 100)}%`}
          </Button>
          <Button
            label="Zoom in"
            variant="ghost"
            size="sm"
            isIconOnly
            icon={<Icon icon={MagnifyingGlassPlusIcon} size="sm" />}
            isDisabled={zoom >= MAX_ZOOM}
            onClick={() => zoomStep(1)}
          />
        </HStack>
      </VStack>
    </StackItem>
  );
}
