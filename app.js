import {
  FilesetResolver,
  HandLandmarker
} from "./vendor/mediapipe/vision_bundle.mjs?v=0.10.35";

const camera = document.querySelector("#camera");
const canvas = document.querySelector("#handsCanvas");
const ctx = canvas.getContext("2d", { alpha: true, desynchronized: true });
const trigger = document.querySelector("#cameraTrigger");
const placeholder = document.querySelector("#cameraPlaceholder");
const gestureState = document.querySelector("#gestureState");
const foldVideo = document.querySelector("#foldVideo");

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]
];

let handLandmarker;
let stream;
let running = false;
let lastVideoTime = -1;
let smoothedClose = 0;
let targetClose = 0;
let hasHand = false;

foldVideo.addEventListener("loadedmetadata", () => {
  foldVideo.pause();
  foldVideo.currentTime = 0;
});

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

function withTimeout(promise, milliseconds) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error("MODEL_TIMEOUT")), milliseconds))
  ]);
}

function getHandCloseProgress(points) {
  const palm = Math.max(distance(points[0], points[9]), 0.04);
  const fingertips = [4, 8, 12, 16, 20];
  const bases = [2, 5, 9, 13, 17];
  const extension = fingertips.reduce((sum, tip, index) => {
    return sum + distance(points[tip], points[0]) / Math.max(distance(points[bases[index]], points[0]), palm * .72);
  }, 0) / fingertips.length;
  const openAmount = Math.min(1, Math.max(0, (extension - 1.25) / .9));
  const pinchDistance = distance(points[4], points[8]) / palm;
  const pinchAmount = 1 - Math.min(1, Math.max(0, (pinchDistance - .18) / .72));
  return Math.min(1, Math.max(0, Math.max(1 - openAmount, pinchAmount * .96)));
}

function drawHand(points) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Math.max(2, canvas.width / 210);
  ctx.strokeStyle = "#d7ff51";
  ctx.fillStyle = "#111111";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const [from, to] of CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(points[from].x * canvas.width, points[from].y * canvas.height);
    ctx.lineTo(points[to].x * canvas.width, points[to].y * canvas.height);
    ctx.stroke();
  }

  for (const point of points) {
    ctx.beginPath();
    ctx.arc(point.x * canvas.width, point.y * canvas.height, Math.max(2.6, canvas.width / 120), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function updateFoldVideo() {
  if (!hasHand || !foldVideo.duration) return;
  const delta = targetClose - smoothedClose;
  const followSpeed = Math.abs(delta) > .12 ? .82 : .66;
  smoothedClose += delta * followSpeed;
  const desiredTime = smoothedClose * Math.max(0, foldVideo.duration - .04);
  const frameTime = Math.round(desiredTime * 24) / 24;
  if (Math.abs(foldVideo.currentTime - frameTime) > .02) {
    foldVideo.currentTime = frameTime;
  }
}

async function detect() {
  if (!running) return;

  if (camera.readyState >= 2 && camera.currentTime !== lastVideoTime) {
    lastVideoTime = camera.currentTime;
    const result = handLandmarker.detect(camera);
    const points = result.landmarks?.[0];

    if (points) {
      hasHand = true;
      targetClose = getHandCloseProgress(points);
      drawHand(points);
      gestureState.textContent = targetClose > .68 ? "聚拢" : targetClose < .28 ? "张开" : "折叠中";
    } else {
      hasHand = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      gestureState.textContent = "未检测到手，请靠近镜头";
    }
  }

  updateFoldVideo();
  requestAnimationFrame(detect);
}

async function createLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "./vendor/mediapipe/wasm"
  );
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "./assets/models/hand_landmarker.task"
    },
    runningMode: "IMAGE",
    numHands: 1,
    minHandDetectionConfidence: .2,
    minHandPresenceConfidence: .2,
    minTrackingConfidence: .2
  });
}

async function startCamera() {
  if (window.__gestureStarting) return;
  window.__gestureStarting = true;

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    gestureState.textContent = "请通过本地启动器打开";
    window.__gestureStarting = false;
    return;
  }

  try {
    stream = await window.ensureCamera(trigger);
    if (!stream) {
      window.__gestureStarting = false;
      return;
    }
    canvas.width = camera.videoWidth || 640;
    canvas.height = camera.videoHeight || 360;
    gestureState.textContent = "正在加载手势识别";

    handLandmarker ||= await withTimeout(createLandmarker(), 20000);
    gestureState.textContent = "伸出一只手";
    running = true;
    detect();
  } catch (error) {
    console.error(error);
    window.__gestureStarting = false;
    trigger.disabled = false;
    gestureState.textContent = error.name === "NotAllowedError"
      ? "摄像头权限已被拒绝"
      : error.name === "NotFoundError"
        ? "没有检测到摄像头"
        : error.message === "MODEL_TIMEOUT"
          ? "手势模型加载超时，请重试"
          : "连接失败，请重试";
  }
}

function stopCamera() {
  running = false;
  hasHand = false;
  stream = null;
  window.__gestureStarting = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  window.stopCamera();
}

window.startCameraApp = startCamera;
window.stopCameraApp = stopCamera;
if (window.__cameraStream) startCamera();

window.addEventListener("beforeunload", () => {
  stream?.getTracks().forEach(track => track.stop());
});
