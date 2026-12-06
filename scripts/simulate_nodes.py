"""
simulate_nodes.py — Local UDP CSI Packet Simulator
===================================================
Simulates 3 ESP32-S3 receiver nodes sending raw CSI and vitals packets over UDP
to 127.0.0.1:4444, for running the backend and dashboard without hardware.

The "survivor" is a clean sine on every subcarrier of nodes 1 and 2. It
exercises the data path and the dashboard; it says nothing about how well
detection works on real CSI.

Usage:
    python scripts/simulate_nodes.py
    python scripts/simulate_nodes.py --rate 33 --port 4444
    python scripts/simulate_nodes.py --bpm 16 --onset 30
    python scripts/simulate_nodes.py --no-survivor
"""

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from trifi.protocol import (  # noqa: E402
    CSI_MAGIC_RAW,
    CSI_MAGIC_VITALS,
    FLAG_PRESENCE,
    RAW_HEADER_FMT,
    VITALS_FMT,
)

N_SUB = 64
DEFAULT_PORT = 4444
NODE_IDS = (1, 2, 3)
BREATHING_NODES = (1, 2)
# The backend calibrates each node on 15 windows of 100 frames with 50% overlap
# (pipeline.CALIB_WINDOWS, config.window_frames): about 800 frames, ~24 s at 33 Hz.
# Start the survivor after that so the baseline is an empty room.
DEFAULT_ONSET_S = 30.0


def create_raw_packet(node_id: int, seq: int, amplitude: np.ndarray, rssi: int) -> bytes:
    real = np.clip(np.round(amplitude), -127, 127).astype(np.int8)
    iq = np.zeros(2 * len(real), dtype=np.int8)
    iq[1::2] = real  # ESP-IDF order: (imag, real)
    header = struct.pack(
        RAW_HEADER_FMT,
        CSI_MAGIC_RAW,
        node_id,
        1,  # n_antennas
        len(real),  # n_subcarriers
        2437,  # freq_mhz (channel 6)
        seq,
        rssi,
        -92,  # noise_floor
        0,  # reserved
    )
    return header + iq.tobytes()


def create_vitals_packet(node_id: int, breathing_bpm: float, motion: float, rssi: int,
                         timestamp_ms: int) -> bytes:
    present = breathing_bpm > 0
    return struct.pack(
        VITALS_FMT,
        CSI_MAGIC_VITALS,
        node_id,
        FLAG_PRESENCE if present else 0,  # flags
        int(breathing_bpm * 100),  # breathing_bpm x 100
        0,  # heart_rate x 10000
        rssi,
        1 if present else 0,  # n_persons
        motion,  # motion_energy
        0.8 if present else 0.1,  # presence_score
        timestamp_ms & 0xFFFFFFFF,  # timestamp_ms
        0,  # reserved
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TRI-FI local CSI node simulator")
    parser.add_argument("--host", default="127.0.0.1", help="Target UDP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Target UDP port (default: 4444)")
    parser.add_argument("--rate", type=int, default=33, help="CSI packets per second per node (default: 33)")
    parser.add_argument("--survivor", action=argparse.BooleanOptionalAction, default=True,
                        help="Add a breathing signal on nodes 1 and 2 after --onset (default: on)")
    parser.add_argument("--onset", type=float, default=DEFAULT_ONSET_S,
                        help=f"Seconds of empty room before the survivor (default: {DEFAULT_ONSET_S:g})")
    parser.add_argument("--bpm", type=float, default=16.0, help="Simulated breathing rate (default: 16)")
    parser.add_argument("--duration", type=float, default=0, help="Run duration in seconds (0 = forever)")
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("--rate must be positive")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.host, args.port)

    print("=" * 60)
    print("  TRI-FI — Local CSI Node Simulator")
    print("=" * 60)
    print(f"  Target:     {args.host}:{args.port}")
    print(f"  Rate:       {args.rate} packets/s per node ({args.rate * len(NODE_IDS)} packets/s total)")
    print(f"  Nodes:      {', '.join(map(str, NODE_IDS))}")
    if args.survivor:
        print(f"  Survivor:   {args.bpm:g} breaths/min on nodes 1 and 2 from t={args.onset:g}s")
    else:
        print("  Survivor:   off (empty room)")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    k = np.arange(N_SUB)
    base_amp = {nid: 25.0 + 8.0 * np.sin(k / 5.0 + nid) for nid in NODE_IDS}
    rssi_map = {1: -48, 2: -52, 3: -58}
    seq_map = dict.fromkeys(NODE_IDS, 0)
    breath_hz = args.bpm / 60.0

    dt = 1.0 / args.rate
    start_time = time.time()
    last_vitals_time = start_time
    total_sent = 0

    try:
        while True:
            now = time.time()
            elapsed = now - start_time
            if args.duration > 0 and elapsed >= args.duration:
                break

            has_survivor = args.survivor and elapsed >= args.onset

            for nid in NODE_IDS:
                seq_map[nid] += 1
                amp = base_amp[nid] + np.random.normal(0, 0.4, N_SUB)
                if has_survivor and nid in BREATHING_NODES:
                    amp += 6.0 * np.sin(2 * np.pi * breath_hz * elapsed)
                sock.sendto(create_raw_packet(nid, seq_map[nid], amp, rssi_map[nid]), dest)
                total_sent += 1

            if now - last_vitals_time >= 1.0:
                last_vitals_time = now
                for nid in NODE_IDS:
                    bpm = args.bpm if (has_survivor and nid in BREATHING_NODES) else 0.0
                    motion = 0.25 if has_survivor else 0.02
                    pkt = create_vitals_packet(nid, bpm, motion, rssi_map[nid], int(elapsed * 1000))
                    sock.sendto(pkt, dest)
                    total_sent += 1

                state = f"sending survivor signal ({args.bpm:g}/min)" if has_survivor else "empty room"
                print(f"[{elapsed:6.1f}s] Sent {total_sent:6d} packets | {state}   ", end="\r")

            time.sleep(dt)

    except KeyboardInterrupt:
        print("\nSimulator stopped by user.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
