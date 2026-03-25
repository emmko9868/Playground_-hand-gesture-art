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
const TOTAL_FRAMES = 120; // will be overridden by actual loaded count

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

export default function HandFlower() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const framesRef = useRef<HTMLImageElement[]>([]);
  const opennessRef = useRef(0);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const rafRef = useRef<number>(0);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [statusMsg, setStatusMsg] = useState("Loading...");

  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        // 1. Load frames
        setStatusMsg("Loading flower frames...");
        const images: HTMLImageElement[] = [];
        let frameCount = 0;

        // Probe how many frames exist (binary search would be faster but
        // simple linear probe is fine for up to ~500 frames)
        await new Promise<void>((resolve) => {
          function tryLoad(n: number) {
            const img = new Image();
            const padded = String(n).padStart(4, "0");
            img.src = `/frames/${padded}.png`;
            img.onload = () => {
              images.push(img);
              frameCount = n;
              tryLoad(n + 1);
            };
            img.onerror = () => {
              resolve();
            };
          }
          tryLoad(1);
        });

        if (cancelled) return;

        if (frameCount === 0) {
          setStatus("error");
          setStatusMsg("No frames found in /public/frames/. Run ffmpeg extraction first.");
          return;
        }

        framesRef.current = images;
        setStatusMsg(`Loaded ${frameCount} frames. Starting camera...`);

        // 2. Webcam
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: 640, height: 480 },
        });
        if (cancelled) { stream.getTracks().forEach((t) => t.stop()); return; }

        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();

        // 3. MediaPipe HandLandmarker
        setStatusMsg("Loading hand detection model...");
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numHands: 1,
        });
        if (cancelled) { stream.getTracks().forEach((t) => t.stop()); return; }

        landmarkerRef.current = landmarker;
        setStatus("ready");
        setStatusMsg("");

        // 4. Render loop
        const canvas = canvasRef.current!;
        const ctx = canvas.getContext("2d")!;
        let lastTime = 0;

        function resize() {
          canvas.width = window.innerWidth;
          canvas.height = window.innerHeight;
        }
        resize();
        window.addEventListener("resize", resize);

        function loop(time: number) {
          if (cancelled) return;
          rafRef.current = requestAnimationFrame(loop);

          // Detect hand
          if (video.readyState >= 2 && time !== lastTime) {
            lastTime = time;
            const result: HandLandmarkerResult = landmarker.detectForVideo(video, time);
            if (result.landmarks.length > 0) {
              const target = calcOpenness(result.landmarks[0]);
              opennessRef.current = lerp(opennessRef.current, target, LERP_FACTOR);
            } else {
              // Slowly close when no hand detected
              opennessRef.current = lerp(opennessRef.current, 0, LERP_FACTOR * 0.5);
            }
          }

          // Draw frame
          const frames = framesRef.current;
          if (frames.length === 0) return;

          const idx = Math.round(opennessRef.current * (frames.length - 1));
          const frame = frames[Math.max(0, Math.min(idx, frames.length - 1))];

          // Cover-fit the frame onto canvas
          const scaleX = canvas.width / frame.naturalWidth;
          const scaleY = canvas.height / frame.naturalHeight;
          const scale = Math.max(scaleX, scaleY);
          const w = frame.naturalWidth * scale;
          const h = frame.naturalHeight * scale;
          const x = (canvas.width - w) / 2;
          const y = (canvas.height - h) / 2;

          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(frame, x, y, w, h);
        }

        rafRef.current = requestAnimationFrame(loop);

        return () => {
          window.removeEventListener("resize", resize);
        };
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
      cancelAnimationFrame(rafRef.current);
      landmarkerRef.current?.close();
      const video = videoRef.current;
      if (video?.srcObject) {
        (video.srcObject as MediaStream).getTracks().forEach((t) => t.stop());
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
