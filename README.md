# AI Sign Language Translator 🚀

A futuristic web application that translates Sign Language gestures into text and speech in real-time using Artificial Intelligence and Computer Vision.

## Features ✨
- **Real-time Gesture Recognition**: Powered by Google MediaPipe.
- **3D Avatar Visualization**: Interactive 3D hand tracking that mirrors your movements.
- **Text-to-Speech**: Instantly vocalizes detected signs.
- **Futuristic UI**: Glassmorphism and Neon aesthetics.

## How to Run 🏃‍♂️

1.  Open a terminal in this folder.
2.  Install dependencies (if you haven't):
    ```bash
    npm install
    ```
3.  Start the development server:
    ```bash
    npm run dev
    ```
4.  Open the link shown (usually `http://localhost:5173`) in your browser.
5.  Allow camera access when prompted.

## Supported Gestures ✋
The current AI model recognizes a set of standard gestures including:
- 👍 **Thumb_Up**
- 👎 **Thumb_Down**
- ✌️ **Victory**
- ☝️ **Pointing_Up**
- ✊ **Closed_Fist**
- ✋ **Open_Palm**
- 🤟 **ILoveYou**

## Technologies 🛠️
- **React + Vite** (Frontend)
- **MediaPipe** (AI/Computer Vision)
- **Three.js / React Three Fiber** (3D Rendering)
- **Web Speech API** (Audio Output)
