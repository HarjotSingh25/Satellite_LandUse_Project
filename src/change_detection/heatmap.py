import cv2
import numpy as np
from pathlib import Path


class ChangeHeatmap:

    def __init__(self):

        Path("outputs/figures").mkdir(
            parents=True,
            exist_ok=True
        )

    def generate(
        self,
        image1_path,
        image2_path,
        output_name="change_heatmap.png"
    ):

        image1 = cv2.imread(image1_path)

        image2 = cv2.imread(image2_path)

        image1 = cv2.resize(
            image1,
            (224,224)
        )

        image2 = cv2.resize(
            image2,
            (224,224)
        )

        difference = cv2.absdiff(
            image1,
            image2
        )

        gray = cv2.cvtColor(
            difference,
            cv2.COLOR_BGR2GRAY
        )

        heatmap = cv2.applyColorMap(
            gray,
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(
            image2,
            0.6,
            heatmap,
            0.4,
            0
        )

        save_path = (
            "outputs/figures/"
            + output_name
        )

        cv2.imwrite(
            save_path,
            overlay
        )

        return save_path