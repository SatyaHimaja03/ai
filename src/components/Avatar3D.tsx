import { useRef, useMemo } from 'react';
import { useFrame } from '@react-three/fiber';
import { PerspectiveCamera, OrbitControls, Environment, ContactShadows } from '@react-three/drei';
import * as THREE from 'three';

// MediaPipe Hand Landmark Connections
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8], // Index
    [0, 9], [9, 10], [10, 11], [11, 12], // Middle
    [0, 13], [13, 14], [14, 15], [15, 16], // Ring
    [0, 17], [17, 18], [18, 19], [19, 20] // Pinky
];

interface Avatar3DProps {
    handLandmarks: any[][]; // MediaPipe results.landmarks (array of arrays)
    faceLandmarks: any[];   // MediaPipe face landmarks
}

const Joint = ({ position, color = "#00f3ff" }: { position: [number, number, number], color?: string }) => {
    return (
        <mesh position={position}>
            <sphereGeometry args={[0.012, 16, 16]} />
            <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.5} toneMapped={false} />
        </mesh>
    );
};

const Bone = ({ start, end, color = "#bd00ff" }: { start: [number, number, number], end: [number, number, number], color?: string }) => {
    const startVec = new THREE.Vector3(...start);
    const endVec = new THREE.Vector3(...end);
    const direction = new THREE.Vector3().subVectors(endVec, startVec);
    const length = direction.length();

    if (length < 0.001) return null;

    const position = new THREE.Vector3().addVectors(startVec, endVec).multiplyScalar(0.5);
    const quaternion = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    quaternion.setFromUnitVectors(up, direction.clone().normalize());

    return (
        <mesh position={position} quaternion={quaternion}>
            <cylinderGeometry args={[0.004, 0.004, length, 8]} />
            <meshStandardMaterial color={color} transparent opacity={0.4} />
        </mesh>
    );
};

const Hand = ({ landmarks, color }: { landmarks: any[], color: string }) => {
    const points = landmarks.map(l => [
        (l.x - 0.5) * -2.5,
        (0.5 - l.y) * 2.5,
        -l.z * 2.5
    ] as [number, number, number]);

    return (
        <group>
            {points.map((pos, i) => (
                <Joint key={`joint-${i}`} position={pos} color={color} />
            ))}
            {HAND_CONNECTIONS.map(([startIdx, endIdx], i) => (
                <Bone
                    key={`bone-${i}`}
                    start={points[startIdx]}
                    end={points[endIdx]}
                    color={color}
                />
            ))}
        </group>
    );
};

const Face = ({ landmarks }: { landmarks: any[] }) => {
    // Only sample some points for performance and clarity
    // MediaPipe Face Mesh has 468 points. We'll show a "Digital Mask"
    const points = landmarks.map(l => [
        (l.x - 0.5) * -2.5,
        (0.5 - l.y) * 2.1, // Slight offset for head position
        -l.z * 2.0 + 0.2    // Bring forward slightly
    ] as [number, number, number]);

    return (
        <group>
            {points.map((pos, i) => (
                // Draw every 5th point to avoid clutter
                i % 5 === 0 && <mesh key={`face-${i}`} position={pos}>
                    <sphereGeometry args={[0.005, 8, 8]} />
                    <meshStandardMaterial color="#ffffff" transparent opacity={0.3} />
                </mesh>
            ))}
        </group>
    );
};

export default function Avatar3D({ handLandmarks, faceLandmarks }: Avatar3DProps) {
    return (
        <>
            <PerspectiveCamera makeDefault position={[0, 0, 2.5]} />
            <OrbitControls enableZoom={false} enablePan={false} />

            <ambientLight intensity={0.5} />
            <spotLight position={[10, 10, 10]} angle={0.15} penumbra={1} intensity={1} castShadow />
            <pointLight position={[-10, -10, -10]} intensity={1} color="#bd00ff" />

            <Environment preset="city" />

            <group position={[0, -0.2, 0]}>
                {handLandmarks && handLandmarks.map((landmarks, i) => (
                    <Hand
                        key={`hand-${i}`}
                        landmarks={landmarks}
                        color={i === 0 ? "#00f3ff" : "#00ff9d"}
                    />
                ))}

                {faceLandmarks && faceLandmarks.length > 0 && (
                    <Face landmarks={faceLandmarks} />
                )}
            </group>

            <ContactShadows resolution={1024} scale={10} blur={4} opacity={0.5} far={10} color="#000000" />
        </>
    );
}
