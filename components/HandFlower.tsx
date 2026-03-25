"use client";

import { useEffect, useRef, useState } from "react";
import {
  HandLandmarker,
  FilesetResolver,
  type HandLandmarkerResult,
} from "@mediapipe/tasks-vision";

// Tune these to match your hand size on camera
const CLOSED_DIST = 0.12;
const OPEN_DIST = 0.38;
const LERP_FACTOR = 0.12;

function calcOpenness(landmarks: Array<{ x: number; y: number }>): number {
  const wrist = landmarks[0];
  const tipIndices = [4, 8, 12, 16, 20];
  const avgDist =
    tipIndices.reduce((sum, i) => {
      const tip = landmarks[i];
      return sum + Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
    }, 0) / tipIndices.length;
  return Math.min(1, Math.max(0, (avgDist - CLOSED_DIST) / (OPEN_DIST - CLOSED_DIST)));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// Hand landmark connections (MediaPipe hand topology)
const HAND_CONNECTIONS: [number, number][] = [
  [0,1],[1,2],[2,3],[3,4],       // thumb
  [0,5],[5,6],[6,7],[7,8],       // index
  [0,9],[9,10],[10,11],[11,12],  // middle
  [0,13],[13,14],[14,15],[15,16],// ring
  [0,17],[17,18],[18,19],[19,20],// pinky
  [5,9],[9,13],[13,17],          // knuckle bar
];

const PREVIEW_W = 320;
const PREVIEW_H = 240;

export default function HandFlower() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const framesRef = useRef<HTMLImageElement[]>([]);
  const opennessRef = useRef(0);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const rafRef = useRef<number>(0);
  const lastLandmarksRef = useRef<Array<{ x: number; y: number; z: number }> | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading...");

  useEffect(() => {
    let cancelled = false;
    let stream: MediaStream | null = null;

    const resize = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d")!;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = window.innerWidth * dpr;
      canvas.height = window.innerHeight * dpr;
      canvas.style.width = window.innerWidth + "px";
      canvas.style.height = window.innerHeight + "px";
      ctx.scale(dpr, dpr);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
    };

    async function init() {
      try {
        // 1. Load frames
        setStatusMsg("Loading flower frames...");
        const images: HTMLImageElement[] = [];
        let frameCount = 0;

        await new Promise<void>((resolve) => {
          function tryLoad(n: number) {
            if (cancelled) return resolve();
            const img = new Image();
            img.src = `/frames/${String(n).padStart(4, "0")}.png`;
            img.onload = () => {
              images.push(img);
              frameCount = n;
              tryLoad(n + 1);
            };
            img.onerror = () => resolve();
          }
          tryLoad(1);
        });

        if (cancelled) return;
        if (frameCount === 0) {
          setStatus("error");
          setStatusMsg("No frames found in /public/frames/");
          return;
        }

        framesRef.current = images;
        setStatusMsg(`Starting camera...`);

        // 2. Webcam
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: 640, height: 480 },
        });
        if (cancelled) {
          stream.getTracks().forEach(t => t.stop());
          return;
        }

        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();

        // 3. MediaPipe
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numHands: 1,
        });

        if (cancelled) {
          landmarker.close();
          stream.getTracks().forEach(t => t.stop());
          return;
        }

        landmarkerRef.current = landmarker;
        setStatus("ready");

        // 4. Loop
        const canvas = canvasRef.current!;
        const ctx = canvas.getContext("2d")!;
        resize();
        window.addEventListener("resize", resize);

        let lastTime = 0;
        function loop(time: number) {
          if (cancelled) return;
          rafRef.current = requestAnimationFrame(loop);

          if (video.readyState >= 2 && time !== lastTime) {
            lastTime = time;
            const result = landmarker.detectForVideo(video, time);
            if (result.landmarks.length > 0) {
              lastLandmarksRef.current = result.landmarks[0];
              const target = calcOpenness(result.landmarks[0]);
              opennessRef.current = lerp(opennessRef.current, target, LERP_FACTOR);
            } else {
              lastLandmarksRef.current = null;
              opennessRef.current = lerp(opennessRef.current, 0, LERP_FACTOR * 0.5);
            }
          }

          const frames = framesRef.current;
          if (frames.length === 0) return;

          const idx = Math.round((1 - opennessRef.current) * (frames.length - 1));
          const frame = frames[Math.max(0, Math.min(idx, frames.length - 1))];

          const cssW = window.innerWidth;
          const cssH = window.innerHeight;
          const scale = Math.max(cssW / frame.naturalWidth, cssH / frame.naturalHeight);
          const w = frame.naturalWidth * scale;
          const h = frame.naturalHeight * scale;
          const x = (cssW - w) / 2;
          const y = (cssH - h) / 2;

          ctx.clearRect(0, 0, cssW, cssH);
          ctx.drawImage(frame, x, y, w, h);

          // Preview
          const preview = previewCanvasRef.current;
          if (preview) {
            const pc = preview.getContext("2d")!;
            pc.save();
            pc.translate(PREVIEW_W, 0);
            pc.scale(-1, 1);
            pc.drawImage(video, 0, 0, PREVIEW_W, PREVIEW_H);
            pc.restore();

            const lm = lastLandmarksRef.current;
            if (lm) {
              pc.strokeStyle = "#4ade80";
              pc.lineWidth = 1.5;
              for (const [a, b] of HAND_CONNECTIONS) {
                pc.beginPath();
                pc.moveTo((1 - lm[a].x) * PREVIEW_W, lm[a].y * PREVIEW_H);
                pc.lineTo((1 - lm[b].x) * PREVIEW_W, lm[b].y * PREVIEW_H);
                pc.stroke();
              }
            }
          }
        }
        rafRef.current = requestAnimationFrame(loop);

      } catch (err) {
        if (!cancelled) {
          console.error(err);
          setStatus("error");
          setStatusMsg(String(err));
        }
      }
    }

    init();

    return () => {
      cancelled = true;
      window.removeEventListener("resize", resize);
      cancelAnimationFrame(rafRef.current);
      landmarkerRef.current?.close();
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  return (
    <>
      {/* Hidden webcam video */}
      <video
        ref={videoRef}
        className="hidden"
        muted
        playsInline
      />

      {/* Main canvas */}
      <canvas
        ref={canvasRef}
        className="fixed inset-0 w-full h-full"
        style={{ background: "black" }}
      />

      {/* Preview: webcam + landmarks, bottom-right */}
      <canvas
        ref={previewCanvasRef}
        width={PREVIEW_W}
        height={PREVIEW_H}
        className="fixed bottom-5 right-5 rounded-2xl"
        style={{
          boxShadow: "0 0 0 1px rgba(255,255,255,0.12), 0 8px 32px rgba(0,0,0,0.6)",
        }}
      />

      {/* Status overlay — hidden once ready */}
      {status !== "ready" && (
        <div className="fixed inset-0 flex items-center justify-center">
          <p
            className="text-white text-sm font-mono px-4 text-center"
            style={{ opacity: 0.7 }}
          >
            {statusMsg}
          </p>
        </div>
      )}
    </>
  );
}
