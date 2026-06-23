#!/usr/bin/env python3
"""
Entry point for the hand gesture recognition application.

Usage:
    python main.py                  # Run with default settings
    python main.py --config cfg.json  # Run with custom config
    python main.py --generate-config  # Save default config to file
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time hand gesture recognition using MediaPipe",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to a JSON configuration file.",
    )
    parser.add_argument(
        "--generate-config",
        action="store_true",
        help="Generate a default config file (default_config.json) and exit.",
    )
    parser.add_argument(
        "--camera", "-d",
        type=int,
        default=None,
        help="Camera device index (overrides config).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring.",
    )
    args = parser.parse_args()

    from src.config import AppConfig

    # Generate config mode
    if args.generate_config:
        cfg = AppConfig()
        out_path = "default_config.json"
        cfg.save(out_path)
        print(f"Default configuration saved to {out_path}")
        return

    # Load config
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Error: Config file not found: {config_path}")
            sys.exit(1)
        config = AppConfig.load(config_path)
        print(f"Loaded config from {config_path}")
    else:
        config = AppConfig()

    # CLI overrides
    if args.camera is not None:
        config.camera.device_index = args.camera
    if args.no_mirror:
        config.camera.mirror = False

    # Run
    from src.app import GestureApp

    app = GestureApp(config)

    # Example: register a callback to print events
    def on_gesture(event):
        print(f"  [{event.handedness}] {event.gesture} ({event.confidence:.0%})")

    app.event_bus.register(on_gesture)

    app.run()


if __name__ == "__main__":
    main()
