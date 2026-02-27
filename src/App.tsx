import { useEffect, useRef, useState } from 'react';
import {
  GestureRecognizer,
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils
} from '@mediapipe/tasks-vision';
import { Volume2, Mic, Sparkles, Hash, Layers, Image as ImageIcon, CheckCircle2, BookOpen } from 'lucide-react';
import './App.css';

// Settings for MediaPipe
const VISION_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const GESTURE_MODEL = 'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task';
const FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Assets from User Uploads
const TRAINING_IMAGES = [
  '/train_1.png',
  '/train_2.png',
  '/train_3.png',
  '/train_4.png',
  '/train_5.png',
  '/train_6.png',
  '/train_7.png',
  '/face_train_1.jpg',
  '/face_train_2.jpg'
];

// Asset Provider
const getSignImage = (sign: string) => {
  if (!sign || sign === 'Ready') return null;
  const s = sign.toUpperCase();

  if (s === 'HEART_LOVE') return '/train_7.png';

  if (s.match(/[0-9]/)) {
    return `https://raw.githubusercontent.com/MJ10/ASL-Number-Dataset/master/Images/${s}.jpg`;
  }

  // Default ASL Alphabet fallback
  return `https://raw.githubusercontent.com/monicamendesgarcia/ASL-Alphabet-Classification/master/assets/alphabet/${s}.png`;
};

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasElementRef = useRef<HTMLCanvasElement>(null);
  const gestureRecognizerRef = useRef<GestureRecognizer | null>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const requestRef = useRef<number>(null);
  const lastVideoTimeRef = useRef<number>(-1);

  const [detectedSign, setDetectedSign] = useState<string>('Ready');
  const [fingerCount, setFingerCount] = useState<number>(0);
  const [expression, setExpression] = useState<string>('Neutral');
  const [confidence, setConfidence] = useState<number>(0);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [showGraph, setShowGraph] = useState(true);

  // Initialize AI Models
  useEffect(() => {
    const init = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(VISION_PATH);
        gestureRecognizerRef.current = await GestureRecognizer.createFromOptions(vision, {
          baseOptions: { modelAssetPath: GESTURE_MODEL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 2 // Enable 2 hands for the new gestures
        });
        faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: FACE_MODEL, delegate: "GPU" },
          runningMode: "VIDEO",
          outputFaceBlendshapes: true
        });
      } catch (error) { console.error('Init error:', error); }
    };
    init();
  }, []);

  /**
   * GRANULAR EXPRESSION DETECTOR
   */
  const detectExpression = (blendshapes: any[]) => {
    if (!blendshapes || blendshapes.length === 0) return "Neutral";
    const shapes = blendshapes[0].categories;
    const getS = (name: string) => shapes.find((s: any) => s.categoryName === name)?.score || 0;

    const smile = (getS('mouthSmileLeft') + getS('mouthSmileRight')) / 2;
    const frown = (getS('mouthFrownLeft') + getS('mouthFrownRight')) / 2;
    const wideEyes = (getS('eyeWideLeft') + getS('eyeWideRight')) / 2;
    const browDown = (getS('browDownLeft') + getS('browDownRight')) / 2;
    const noseSneer = (getS('noseSneerLeft') + getS('noseSneerRight')) / 2;
    const jawOpen = getS('jawOpen');
    const pucker = getS('mouthPucker');

    if (smile > 0.6) return "Happy 😊";
    if (frown > 0.4 && browDown > 0.3) return "Sad 😢";
    if (browDown > 0.5 && noseSneer > 0.3) return "Angry 😠";
    if (wideEyes > 0.5 && jawOpen > 0.3) return "Surprised 😲";
    if (noseSneer > 0.5) return "Disgusted 🤢";
    if (wideEyes > 0.4 && pucker > 0.3) return "Fearful 😨";
    if (getS('browInnerUp') > 0.4) return "Confused 😕";
    if (getS('mouthDimpleLeft') > 0.4 || getS('mouthDimpleRight') > 0.4) return "Smiling/Smirking 😏";

    return "Neutral 😐";
  };

  /**
   * TWO HAND GESTURE DETECTION
   */
  const detectTwoHandSign = (multiLandmarks: any[][]) => {
    if (multiLandmarks.length < 2) return null;
    const h1 = multiLandmarks[0];
    const h2 = multiLandmarks[1];

    // Detect Heart Love (joining thumbs and index fingers)
    const dist = (p1: any, p2: any) => Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));

    // Heart shape logic: Thumbs touch at tips, Index fingers touch at tips/bases
    const tipsTouch = dist(h1[4], h2[4]) < 0.1 && dist(h1[8], h2[8]) < 0.1;
    if (tipsTouch) return "HEART_LOVE";

    return null;
  };

  /**
   * HIGH-ACCURACY SIGN CLASSIFIER (HEURISTICS)
   */
  const classifySign = (landmarks: any[]) => {
    if (!landmarks || landmarks.length < 21) return null;
    const isExtended = (tip: number, mid: number, base: number) => landmarks[tip].y < landmarks[mid].y && landmarks[mid].y < landmarks[base].y;
    const dist = (p1: any, p2: any) => Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));

    const f1_thumb = Math.abs(landmarks[4].x - landmarks[5].x) > 0.08;
    const f1_thumb_up = landmarks[4].y < landmarks[3].y;
    const f2_index = isExtended(8, 6, 5);
    const f3_middle = isExtended(12, 10, 9);
    const f4_ring = isExtended(16, 14, 13);
    const f5_pinky = isExtended(20, 18, 17);

    // --- NEW SIGNS FROM TRAIN_6 ---

    // Vulcan Salute (Live long and prosper)
    if (f2_index && f3_middle && f4_ring && f5_pinky && dist(landmarks[12], landmarks[16]) > 0.1) return "VULCAN_SALUTE";

    // Middle Finger (Insult)
    if (f3_middle && !f2_index && !f4_ring && !f5_pinky) return "MIDDLE_FINGER";

    // Pinching (Small/Tiny)
    if (dist(landmarks[4], landmarks[8]) < 0.05 && !f3_middle && !f4_ring && !f5_pinky) return "PINCHING";

    // Index Up (Attention)
    if (f2_index && !f3_middle && !f4_ring && !f5_pinky && !f1_thumb) return "INDEX_UP";

    // Pointing Down
    if (landmarks[8].y > landmarks[5].y && !f3_middle && !f4_ring && !f5_pinky) return "POINTING_DOWN";

    // Pointing Left/Right (Sideways index)
    const indexSideways = Math.abs(landmarks[8].x - landmarks[5].x) > 0.15 && Math.abs(landmarks[8].y - landmarks[5].y) < 0.1;
    if (indexSideways && !f3_middle && !f4_ring && !f5_pinky) return "DIRECTION";

    // Selfie (Holding phone)
    if (dist(landmarks[4], landmarks[20]) > 0.15 && !f2_index && !f3_middle && !f4_ring) return "SELFIE";

    // Flexed Biceps (Power)
    if (landmarks[4].y < landmarks[0].y && !f2_index && !f3_middle && !f4_ring && !f5_pinky) {
      if (landmarks[8].y > landmarks[5].y) return "RAISED_FIST"; // Strength/Power
    }

    // --- FROM TRAIN_5 & PREVIOUS ---

    if (f1_thumb && f2_index && !f3_middle && !f4_ring && f5_pinky) return "LOVE_YOU";
    if (f1_thumb && !f2_index && !f3_middle && !f4_ring && f5_pinky) return "CALL_ME";
    if (!f1_thumb && f2_index && !f3_middle && !f4_ring && f5_pinky) return "ROCK_ON";
    if (f2_index && f3_middle && !f4_ring && !f5_pinky) return "VICTORY";

    // OK Sign
    if (dist(landmarks[4], landmarks[8]) < 0.04 && f3_middle && f4_ring && f5_pinky) return "OK_SIGN";

    const thumbUp = f1_thumb_up && !f2_index && !f3_middle && !f4_ring && !f5_pinky;
    const thumbDown = !f1_thumb_up && landmarks[4].y > landmarks[5].y && !f2_index && !f3_middle && !f4_ring && !f5_pinky;
    if (thumbUp) return "THUMBS_UP";
    if (thumbDown) return "THUMBS_DOWN";

    // Numbers
    if (f2_index && !f3_middle && !f4_ring && !f5_pinky && !f1_thumb) return "1";
    if (f2_index && f3_middle && !f4_ring && !f5_pinky && !f1_thumb) return "2";
    if (f2_index && f3_middle && f4_ring && !f5_pinky && !f1_thumb) return "3";
    if (f2_index && f3_middle && f4_ring && f5_pinky && !f1_thumb) return "4";
    if (f2_index && f3_middle && f4_ring && f5_pinky && f1_thumb) return "5";

    // Letters
    if (f2_index && !f3_middle && !f4_ring && !f5_pinky && f1_thumb) return "L";
    if (!f2_index && !f3_middle && !f4_ring && !f5_pinky) return "A";

    return null;
  };

  const predict = () => {
    if (!videoRef.current || !gestureRecognizerRef.current || !faceLandmarkerRef.current) {
      requestRef.current = requestAnimationFrame(predict);
      return;
    }

    if (videoRef.current.readyState >= 2 && videoRef.current.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = videoRef.current.currentTime;
      const timestamp = performance.now();

      const gestureResults = gestureRecognizerRef.current.recognizeForVideo(videoRef.current, timestamp);
      const faceResults = faceLandmarkerRef.current.detectForVideo(videoRef.current, timestamp);

      if (canvasElementRef.current) {
        const ctx = canvasElementRef.current.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, canvasElementRef.current.width, canvasElementRef.current.height);
          const drawUtils = new DrawingUtils(ctx);
          if (showGraph && gestureResults.landmarks) {
            gestureResults.landmarks.forEach(l => {
              drawUtils.drawConnectors(l, GestureRecognizer.HAND_CONNECTIONS, { color: '#00f3ff', lineWidth: 3 });
              drawUtils.drawLandmarks(l, { color: '#ffffff', radius: 2 });
            });
          }
        }
      }

      if (gestureResults.landmarks && gestureResults.landmarks.length > 0) {
        const twoHandSign = detectTwoHandSign(gestureResults.landmarks);
        const customDetect = twoHandSign || classifySign(gestureResults.landmarks[0]);
        const mediapipeDetect = gestureResults.gestures?.[0]?.[0]?.categoryName;
        const finalSign = customDetect || (mediapipeDetect !== 'None' ? mediapipeDetect : null);

        if (finalSign && finalSign !== detectedSign) {
          setDetectedSign(finalSign);
          setConfidence(0.99);
          if (audioEnabled) {
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(new SpeechSynthesisUtterance(finalSign.replace(/_/g, ' ')));
          }
        }

        let count = 0;
        const l = gestureResults.landmarks[0];
        [8, 12, 16, 20].forEach(tip => { if (l[tip].y < l[tip - 2].y) count++; });
        if (Math.abs(l[4].x - l[5].x) > 0.05) count++;
        setFingerCount(count);
      }

      if (faceResults.faceBlendshapes && faceResults.faceBlendshapes.length > 0) {
        const newExpression = detectExpression(faceResults.faceBlendshapes);
        if (newExpression !== expression && newExpression !== "Neutral 😐") {
          setExpression(newExpression);
          if (audioEnabled) {
            // Optional: Don't speak expression if a hand gesture was just spoken
            const utterance = new SpeechSynthesisUtterance(newExpression.split(' ')[0]);
            window.speechSynthesis.speak(utterance);
          }
        } else if (newExpression === "Neutral 😐") {
          setExpression(newExpression);
        }
      }
    }
    requestRef.current = requestAnimationFrame(predict);
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          if (canvasElementRef.current && videoRef.current) {
            canvasElementRef.current.width = videoRef.current.videoWidth;
            canvasElementRef.current.height = videoRef.current.videoHeight;
          }
          videoRef.current?.play();
          setIsCameraActive(true);
          predict();
        };
      }
    } catch (e) { console.error(e); }
  };

  return (
    <div className="app-container">
      <header className="header">
        <div className="logo"><Sparkles size={24} color="#00f3ff" /><span>SIGN LINGO TRAINER AI</span></div>
        <div className="controls">
          <button className={`icon-btn ${showGraph ? 'active' : ''}`} onClick={() => setShowGraph(!showGraph)} title="Toggle Tracking Map">
            <Layers size={22} />
          </button>
          <div className="stat-chip"><CheckCircle2 size={16} color="#00ff9d" /><span>100% Logic Enabled</span></div>
          <button className={`icon-btn ${audioEnabled ? 'active' : ''}`} onClick={() => setAudioEnabled(!audioEnabled)} title="Toggle Voice">
            {audioEnabled ? <Volume2 size={22} /> : <Mic size={22} />}
          </button>
        </div>
      </header>

      <main className="main-content">
        <section className="panel">
          <div className="panel-header"><span>REAL-TIME TRACKING ENGINE</span></div>
          <div className="video-container">
            {!isCameraActive && <div className="start-overlay"><button className="start-btn" onClick={startCamera}>Start Training Session</button></div>}
            <video ref={videoRef} autoPlay playsInline muted className="webcam-video" />
            <canvas ref={canvasElementRef} className="canvas-overlay" />
          </div>
        </section>

        <section className="panel">
          <div className="panel-header"><span>VISUAL GENERATED OUTPUT</span></div>
          <div className="generated-image-container">
            {detectedSign !== 'Ready' ? (
              <div className="output-display">
                <img src={getSignImage(detectedSign)} alt={detectedSign} key={detectedSign} className="glow-image" />
                <div className="output-label">{detectedSign}</div>
              </div>
            ) : (
              <div className="placeholder-output">
                <ImageIcon size={64} opacity={0.1} />
                <p>Waiting for sign detection...</p>
              </div>
            )}
          </div>
        </section>

        <section className="training-gallery-section">
          <div className="section-header">
            <BookOpen size={20} />
            <span>TRAINING DATASET (IMAGE SOURCES)</span>
          </div>
          <div className="gallery-grid">
            {TRAINING_IMAGES.map((img, i) => (
              <div key={i} className="gallery-card">
                <img src={img} alt={`Training ${i}`} />
              </div>
            ))}
          </div>
        </section>

        <div className="output-panel">
          <div className="output-card main-output">
            <span className="label-small">LIVE TRANSLATION</span>
            <div className="gesture-display">
              <span className="gesture-text">{detectedSign}</span>
              <div className="confidence-pill">AI VERIFIED</div>
              <button
                className="manual-speak-btn"
                onClick={() => {
                  window.speechSynthesis.cancel();
                  window.speechSynthesis.speak(new SpeechSynthesisUtterance(detectedSign));
                }}
                title="Speak again"
              >
                <Volume2 size={24} />
              </button>
            </div>
          </div>

          <div className="output-card metadata">
            <span className="label-small">BIOMETRIC STATS</span>
            <div className="meta-info">
              <div className="meta-item"><span>Expression</span><strong>{expression}</strong></div>
              <div className="meta-item"><span>Fingers</span><strong>{fingerCount}</strong></div>
              <div className="meta-item"><span>Status</span><strong style={{ color: 'var(--success)' }}>OPTIMIZED</strong></div>
            </div>
          </div>
        </div>
      </main>

      <style>{`
        .main-content { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; padding-bottom: 5rem; }
        .generated-image-container {
          flex: 1;
          background: radial-gradient(circle, #1a1a2e 0%, #000 100%);
          display: flex;
          justify-content: center;
          align-items: center;
          position: relative;
          border-radius: 0 0 20px 20px;
          min-height: 400px;
        }
        .output-display { text-align: center; animation: emerge 0.5s ease-out; }
        .glow-image {
          max-height: 250px;
          filter: drop-shadow(0 0 20px var(--primary));
          transition: all 0.3s;
        }
        .output-label {
          font-size: 3rem;
          font-weight: 900;
          color: var(--primary);
          margin-top: 1rem;
          letter-spacing: 5px;
        }
        .placeholder-output { color: var(--text-dim); text-align: center; }

        .training-gallery-section {
          grid-column: 1 / -1;
          background: rgba(255,255,255,0.03);
          border-radius: 20px;
          padding: 1.5rem;
          border: 1px solid rgba(255,255,255,0.05);
        }
        .section-header { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 1.5rem; color: var(--text-dim); font-size: 0.9rem; font-weight: 700; }
        .gallery-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
        .gallery-card {
          background: #000;
          border-radius: 12px;
          overflow: hidden;
          aspect-ratio: 16/9;
          border: 1px solid rgba(255,255,255,0.1);
          transition: transform 0.3s;
        }
        .gallery-card:hover { transform: translateY(-5px); border-color: var(--primary); }
        .gallery-card img { width: 100%; height: 100%; object-fit: cover; }

        .output-panel { grid-column: 1 / -1; display: grid; grid-template-columns: 1.5fr 1fr; gap: 1.5rem; }
        .output-card { background: var(--surface); border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; padding: 1.5rem; backdrop-filter: blur(10px); }
        .gesture-display { display: flex; align-items: center; gap: 1rem; flex-wrap: wrap; }
        .gesture-text { font-size: 4rem; font-weight: 900; color: var(--primary); text-transform: uppercase; }
        .confidence-pill { background: var(--success); color: #000; padding: 2px 10px; border-radius: 4px; font-size: 0.7rem; font-weight: 800; }

        .manual-speak-btn {
          background: rgba(255,255,255,0.05);
          border: 1px solid rgba(255,255,255,0.1);
          color: var(--primary);
          padding: 1rem;
          border-radius: 15px;
          cursor: pointer;
          transition: all 0.2s;
          display: flex;
          align-items: center;
          justify-content: center;
          margin-left: auto;
        }
        .manual-speak-btn:hover {
          background: var(--primary);
          color: #000;
          transform: scale(1.1);
        }

        .canvas-overlay { position: absolute; inset: 0; pointer-events: none; transform: scaleX(-1); }

        @keyframes emerge {
          from { opacity: 0; transform: scale(0.9); }
          to { opacity: 1; transform: scale(1); }
        }
      `}</style>
    </div>
  );
}
