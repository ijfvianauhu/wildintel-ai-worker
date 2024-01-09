from predictors.DarknetPredictor import DarknetPredictor


from pathlib import Path


class YoloRPredictor(DarknetPredictor):
    def __init__(
        self,
        weights_path: Path,
        image_size: int,
        use_cpu: bool = False,
        config_name: str = "yolor_csp",
        swap_bgr: bool = True,
    ):
        super().__init__(
            weights_path=weights_path,
            image_size=image_size,
            use_cpu=use_cpu,
            config_name=config_name,
            swap_bgr=swap_bgr,
        )
