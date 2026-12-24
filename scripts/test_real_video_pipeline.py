import sys
import time
import re
from collections import Counter
from src.common import Frame
from src.common import BehaviorType
from pathlib import Path
from datetime import datetime, timedelta
import math
import cv2

from src.surveillance_pipeline import SurveillancePipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_PATH = PROJECT_ROOT / "assets" / "sample.mp4"

CAMERA_ID = 0
MAX_FRAMES = 1325 #30

def instrument_method(owner, method_name, timing_totals):
    """Measure cumulative execution time of an existing pipeline method."""

    original_method = getattr(owner, method_name)

    def timed_method(*args, **kwargs):
        start = time.perf_counter()

        try:
            return original_method(*args, **kwargs)
        finally:
            timing_totals[method_name] += time.perf_counter() - start

    setattr(owner, method_name, timed_method)


def main():
    print("=" * 65)
    print("RISKGUARD-AI - REAL VIDEO PIPELINE INTEGRATION TEST")
    print("=" * 65)

    # Fighting diagnostics
    total_interaction_pairs = 0
    total_fighting_candidates = 0
    total_fighting_behaviors = 0

    unique_fighting_pairs = set()
    fighting_confidences = []
    fighting_evidence_counts = Counter()

    # Risk diagnostics
    risk_level_counts = Counter()
    fighting_risk_contributions = []
    fighting_risk_confidences = []

    #Per-engine timing
    stage_timings = Counter()

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Sample video not found: {VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )
    video_fps = capture.get(cv2.CAP_PROP_FPS)

    if not math.isfinite(video_fps) or video_fps <= 0:
        capture.release()
        raise RuntimeError("Invalid video FPS.")

    video_start_time = datetime.now()

    pipeline = None
    processed_frames = 0
    total_detections = 0
    total_tracks = 0
    total_identities = 0
    total_behaviors = 0
    total_risks = 0

    start_time = time.perf_counter()

    try:
        print(f"\nVideo: {VIDEO_PATH.name}")
        print(f"Camera ID: {CAMERA_ID}")
        print(f"Maximum frames: {MAX_FRAMES}")

        # Initialize the actual detection, tracking, Re-ID,
        # scene, behavior and risk engines.
        print("\nInitializing surveillance pipeline...")
        pipeline = SurveillancePipeline()
        pipeline.register_camera(CAMERA_ID)

        instrument_method(
            pipeline.detector,
            "detect",
            stage_timings,
        )

        instrument_method(
            pipeline.tracking_reid_pipeline,
            "process",
            stage_timings,
        )

        instrument_method(
            pipeline.scene_engine,
            "process",
            stage_timings,
        )

        instrument_method(
            pipeline.behavior_engine,
            "process",
            stage_timings,
        )

        instrument_method(
            pipeline.risk_engine,
            "process",
            stage_timings,
        )

        print("Pipeline initialized successfully.")

        while processed_frames < MAX_FRAMES:
            success, image = capture.read()

            if not success:
                print("\nEnd of video reached.")
                break


            timestamp = video_start_time + timedelta(
                seconds=processed_frames / video_fps
            )



            frame = Frame(
                frame_id=processed_frames,
                camera_id=CAMERA_ID,
                image=image,
                timestamp=timestamp,
            )

            result = pipeline.process_frame(frame)

            detections = result["detections"]
            tracks = result["tracks"]
            identities = result["identity_assignments"]
            behaviors = result["behaviors"]
            risks = result["risks"]

            # Collect FightingDetector outputs for this frame.
            candidates = pipeline.behavior_engine.fighting_candidates

            total_interaction_pairs += len(candidates)

            for candidate in candidates:
                if not candidate["candidate"]:
                    continue

                total_fighting_candidates += 1

                pair_key = (
                    candidate["camera_id"],
                    *candidate["track_ids"],
                )

                unique_fighting_pairs.add(pair_key)

                confidence = candidate["fighting_likelihood"]
                fighting_confidences.append(confidence)

                fighting_evidence_counts.update(
                    candidate["evidence"]
                )

            # Count individual track observations classified as fighting.
            for behavior in behaviors.values():
                if behavior.behavior_type == BehaviorType.FIGHTING:
                    total_fighting_behaviors += 1

            # Collect risk-level distribution and fighting contributions.
            for risk in risks.values():
                risk_level_counts[risk.risk_level.value] += 1

                for reason in risk.reasons:
                    match = re.search(
                        r"Fighting detected "
                        r"\(confidence: ([0-9.]+), "
                        r"\+([0-9.]+)\)",
                        reason,
                    )

                    if match:
                        fighting_risk_confidences.append(
                            float(match.group(1))
                        )

                        fighting_risk_contributions.append(
                            float(match.group(2))
                        )

            total_detections += len(detections)
            total_tracks += len(tracks)
            total_identities += len(identities)
            total_behaviors += len(behaviors)
            total_risks += len(risks)

            processed_frames += 1

            print(
                f"\nFrame {frame.frame_id + 1}/{MAX_FRAMES}"
            )
            print(f"  Detections: {len(detections)}")
            print(f"  Active tracks: {len(tracks)}")
            print(f"  Identity assignments: {len(identities)}")
            print(f"  Behavior results: {len(behaviors)}")
            print(f"  Risk results: {len(risks)}")

            for key, risk in risks.items():
                print(f"  Risk {key}: {risk.risk_score:.2f} "
                      f"({risk.risk_level.value})")

        elapsed = time.perf_counter() - start_time

        print("\n" + "=" * 65)
        print("REAL VIDEO PIPELINE SUMMARY")
        print("=" * 65)

        print(f"Processed frames: {processed_frames}")
        print(f"Total detections: {total_detections}")
        print(f"Total active-track observations: {total_tracks}")
        print(f"Total identity assignments: {total_identities}")
        print(f"Total behavior results: {total_behaviors}")
        print(f"Total risk results: {total_risks}")

        print("\n--- Fighting Analysis ---")

        print(f"Interaction pair observations: {total_interaction_pairs}")
        print(f"Fighting candidate observations: {total_fighting_candidates}")
        print(f"Unique candidate pairs: {len(unique_fighting_pairs)}")
        print(f"Fighting behavior track observations: {total_fighting_behaviors}")

        if fighting_confidences:
            print(
                f"Candidate confidence minimum: "
                f"{min(fighting_confidences):.4f}"
            )
            print(
                f"Candidate confidence maximum: "
                f"{max(fighting_confidences):.4f}"
            )
            print(
                f"Candidate confidence average: "
                f"{sum(fighting_confidences) / len(fighting_confidences):.4f}"
            )
        else:
            print("No fighting candidates detected.")

        print("\nFighting evidence counts:")

        if fighting_evidence_counts:
            for evidence, count in fighting_evidence_counts.items():
                print(f"  {evidence}: {count}")
        else:
            print("  No supporting fighting evidence recorded.")

        print("\n--- Fighting Risk Contributions ---")

        print(
            f"Fighting-related risk observations: "
            f"{len(fighting_risk_contributions)}"
        )

        if fighting_risk_contributions:
            print(
                f"Average fighting contribution: "
                f"{sum(fighting_risk_contributions) / len(fighting_risk_contributions):.2f}"
            )

            print(
                f"Average fighting confidence in RiskEngine: "
                f"{sum(fighting_risk_confidences) / len(fighting_risk_confidences):.4f}"
            )
        else:
            print("No fighting-related risk contributions recorded.")

        print("\n--- Risk Level Distribution ---")

        for level in ("low", "medium", "high", "critical"):
            print(f"  {level.upper()}: {risk_level_counts[level]}")

        print("\n--- Engine Processing Time ---")

        for stage, elapsed_time in stage_timings.items():
            average_time = (
                elapsed_time / processed_frames
                if processed_frames else 0.0
            )

            print(
                f"  {stage}: {elapsed_time:.2f} seconds "
                f"(average {average_time * 1000:.2f} ms/frame)"
            )
        print(f"Processing time: {elapsed:.2f} seconds")

        if elapsed > 0:
            print(f"Average processing FPS: {processed_frames / elapsed:.2f}")

        if processed_frames == 0:
            raise RuntimeError("No video frames were processed.")

        print("\nReal video integration test completed.")

    finally:
        capture.release()

        if pipeline is not None:
            pipeline.reset()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()