from trackers.base_tracker import BaseTracker
from predictors.base import AIPredictor
import argparse
from structlog import get_logger

logger = get_logger(__name__)

DEFAULT_TRACKER_TYPE = "bytetrack_ultralytics"


class TrackerFactory:
    # How to configure:
    # In TrapperAI Manager, in provider settings, add "tracker_config" key in "Model config"
    # To choose the tracker, add "tracker_type" key in "tracker_config"
    # To configure the tracker, add other keys in "tracker_config"
    # For example:
    # {
    #     "tracker_config": {
    #         "tracker_type": "bytetrack",
    #         "track_activation_threshold": 0.25,
    #         "lost_track_buffer": 30,
    #         "minimum_matching_threshold": 0.8,
    #         "minimum_consecutive_frames": 1,
    #     }
    # }

    # ByteTrack configuration (Supervision)
    # Tracker type: bytetrack_sv
    # Parameters:
    # track_activation_threshold (float): Detection confidence threshold
    #     for track activation. Increasing track_activation_threshold improves accuracy
    #     and stability but might miss true detections. Decreasing it increases
    #     completeness but risks introducing noise and instability.
    # lost_track_buffer (int): Number of frames to buffer when a track is lost.
    #     Increasing lost_track_buffer enhances occlusion handling, significantly
    #     reducing the likelihood of track fragmentation or disappearance caused
    #     by brief detection gaps.
    # minimum_matching_threshold (float): Threshold for matching tracks with detections.
    #     Increasing minimum_matching_threshold improves accuracy but risks fragmentation.
    #     Decreasing it improves completeness but risks false positives and drift.
    # minimum_consecutive_frames (int): Number of consecutive frames that an object must
    #     be tracked before it is considered a 'valid' track.
    #     Increasing minimum_consecutive_frames prevents the creation of accidental tracks from
    #     false detection or double detection, but risks missing shorter tracks.
    # Default values:
    BYTETRACK_CONFIG = {
        "track_activation_threshold": 0.25,
        "lost_track_buffer": 30,
        "minimum_matching_threshold": 0.8,
        "minimum_consecutive_frames": 1,
    }

    # ByteTrack Ultralytics configuration
    # Tracker type: bytetrack_ultralytics
    # Default values:
    BYTETRACK_ULTRALYTICS_CONFIG = {
        "track_high_thresh": 0.25,  # threshold for the first association
        "track_low_thresh": 0.1,  # threshold for the second association
        "new_track_thresh": 0.25,  # threshold for init new track if the detection does not match any tracks
        "track_buffer": 30,  # buffer to calculate the time when to remove tracks
        "match_thresh": 0.8,  # threshold for matching tracks
        "fuse_score": True,  # Whether to fuse confidence scores with the iou distances before matching
    }

    # BotSort Ultralytics configuration
    # Tracker type: botsort_ultralytics
    # Default values:
    BOTSORT_ULTRALYTICS_CONFIG = {
        "track_high_thresh": 0.25,  # threshold for the first association
        "track_low_thresh": 0.1,  # threshold for the second association
        "new_track_thresh": 0.25,  # threshold for init new track if the detection does not match any tracks
        "track_buffer": 30,  # buffer to calculate the time when to remove tracks
        "match_thresh": 0.8,  # threshold for matching tracks
        "fuse_score": True,  # Whether to fuse confidence scores with the iou distances before matching
        # BoT-SORT settings
        "gmc_method": "sparseOptFlow",
        # ReID model related thresh
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.25,
        "with_reid": True,
    }

    @staticmethod
    def create_tracker(
        tracker_type: str | None,
        tracker_config: dict | None = None,
        predictor: AIPredictor | None = None,
    ) -> BaseTracker:
        if tracker_type is None:
            tracker_type = DEFAULT_TRACKER_TYPE

        if tracker_config is None:
            tracker_config = {}

        if tracker_type == "botsort" or tracker_type == "botsort_ultralytics":
            from trackers.ultralytics_trackers import BotSortUltralyticsTracker

            # Merge default config with user-provided config
            config = {**TrackerFactory.BOTSORT_ULTRALYTICS_CONFIG, **tracker_config}
            config["model"] = "auto"  # we are using features from predictor
            logger.info(
                "Initializing BotSortUltralyticsTracker",
                config=config,
            )
            args = argparse.Namespace(**config)
            return BotSortUltralyticsTracker(args, predictor=predictor)

        elif tracker_type == "bytetrack" or tracker_type == "bytetrack_ultralytics":
            from trackers.ultralytics_trackers import ByteTrackUltralyticsTracker

            # Merge default config with user-provided config
            config = {**TrackerFactory.BYTETRACK_ULTRALYTICS_CONFIG, **tracker_config}
            logger.info(
                "Initializing ByteTrackUltralyticsTracker",
                config=config,
            )
            args = argparse.Namespace(**config)
            return ByteTrackUltralyticsTracker(args)

        elif tracker_type == "bytetrack_sv":
            from trackers.bytetrack import ByteTrackTracker

            # Merge default config with user-provided config
            config = {**TrackerFactory.BYTETRACK_CONFIG, **tracker_config}
            logger.info(
                "Initializing ByteTrackTracker",
                config=config,
            )
            return ByteTrackTracker(config)

        else:
            raise ValueError(f"Invalid tracker type: {tracker_type}")
