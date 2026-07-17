import json
import os

import folder_paths
import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from transformers import pipeline


class NSFWDetectorSaveImage:
    """
    Detects NSFW content using Freepik/nsfw_image_detector and saves images
    with detection result in the filename prefix.

    Model labels: neutral, low, medium, high
    If detected level >= threshold → prefix: "{prefix}_flagged_{level}"
    Otherwise → prefix: "{prefix}"

    Model loading priority:
    1. ComfyUI models dir: {comfyui}/models/nsfw_detector/
    2. HuggingFace hub: Freepik/nsfw_image_detector
    """

    _classifier = None
    LEVEL_ORDER = {"neutral": 0, "low": 1, "medium": 2, "high": 3}
    HF_MODEL_ID = "Freepik/nsfw_image_detector"

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "nsfw_threshold": (["low", "medium", "high"], {"default": "medium"}),
            },
            "optional": {
                "format": (["png", "webp", "jpeg"], {"default": "png"}),
                "quality": ("INT", {"default": 90, "min": 1, "max": 100}),
                "lossless": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT")
    RETURN_NAMES = ("images", "nsfw_level", "nsfw_score")
    FUNCTION = "detect_and_save"
    OUTPUT_NODE = True
    CATEGORY = "image"

    @classmethod
    def _resolve_model_path(cls):
        """Check if model exists locally in ComfyUI models dir, otherwise use HF hub."""
        local_dir = os.path.join(folder_paths.models_dir, "nsfw_detector")
        if os.path.isdir(local_dir) and os.path.isfile(
            os.path.join(local_dir, "model.safetensors")
        ):
            return local_dir
        return cls.HF_MODEL_ID

    @classmethod
    def _load_classifier(cls):
        if cls._classifier is None:
            model_path = cls._resolve_model_path()
            device = 0 if torch.cuda.is_available() else -1
            cls._classifier = pipeline(
                "image-classification",
                model=model_path,
                device=device,
            )
        return cls._classifier

    @torch.compiler.disable
    def _classify(self, pil_img):
        return self._load_classifier()(pil_img)

    def detect_and_save(
        self,
        images,
        filename_prefix,
        nsfw_threshold,
        format="png",
        quality=90,
        lossless=False,
        prompt=None,
        extra_pnginfo=None,
    ):
        # Detect on all images in the batch, use the worst result
        worst_level = "neutral"
        worst_score = 0.0

        for img_tensor in images:
            pil_img = Image.fromarray(
                np.clip(255.0 * img_tensor.cpu().numpy(), 0, 255).astype(np.uint8)
            )
            results = self._classify(pil_img)
            top = max(results, key=lambda x: x["score"])
            if self.LEVEL_ORDER.get(top["label"], 0) > self.LEVEL_ORDER.get(
                worst_level, 0
            ):
                worst_level = top["label"]
                worst_score = top["score"]

        # Determine if NSFW based on threshold
        is_nsfw = self.LEVEL_ORDER.get(worst_level, 0) >= self.LEVEL_ORDER[
            nsfw_threshold
        ]

        # Build filename prefix with marker
        if is_nsfw:
            save_prefix = f"{filename_prefix}_flagged_{worst_level}"
        else:
            save_prefix = f"{filename_prefix}"

        # Save images following ComfyUI's SaveImage pattern
        (
            full_output_folder,
            filename,
            counter,
            subfolder,
            save_prefix,
        ) = folder_paths.get_save_image_path(
            save_prefix, self.output_dir, images[0].shape[1], images[0].shape[0]
        )

        ui_results = []
        for batch_number, image in enumerate(images):
            i = 255.0 * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))

            metadata = PngInfo()
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt))
            if extra_pnginfo is not None:
                for x in extra_pnginfo:
                    metadata.add_text(x, json.dumps(extra_pnginfo[x]))
            metadata.add_text("nsfw_level", worst_level)
            metadata.add_text("nsfw_score", str(worst_score))

            ext = {"png": "png", "webp": "webp", "jpeg": "jpg"}[format]
            fname = filename.replace("%batch_num%", str(batch_number))
            file = f"{fname}_{counter:05}_.{ext}"
            path = os.path.join(full_output_folder, file)
            if format == "png":
                img.save(path, pnginfo=metadata, compress_level=self.compress_level)
            elif format == "webp":
                img.save(path, format="WEBP", quality=quality, lossless=lossless)
            else:  # jpeg
                img.convert("RGB").save(path, format="JPEG", quality=quality)
            ui_results.append(
                {"filename": file, "subfolder": subfolder, "type": self.type}
            )
            counter += 1

        return {
            "ui": {"images": ui_results},
            "result": (images, worst_level, worst_score),
        }


NODE_CLASS_MAPPINGS = {
    "NSFWDetectorSaveImage": NSFWDetectorSaveImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NSFWDetectorSaveImage": "NSFW Detector + Save Image",
}
