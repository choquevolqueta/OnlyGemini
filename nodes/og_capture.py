import json
import os
from pathlib import Path


class OGCapture:
    """Save a video together with its Omni interaction ID and response JSON."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "interaction_id": ("STRING", {"forceInput": True}),
                "filename_prefix": ("STRING", {"default": "og/capture"}),
                "save_json": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "response_json": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "interaction_id")
    FUNCTION = "save"
    CATEGORY = "video"
    OUTPUT_NODE = True

    def save(self, video, interaction_id, filename_prefix, save_json, response_json=""):
        import folder_paths
        from comfy_api.latest import Types

        width, height = video.get_dimensions()
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            width,
            height,
        )

        base = f"{filename}_{counter:05}"
        video_file = f"{base}_.mp4"
        video.save_to(
            os.path.join(full_output_folder, video_file),
            format=Types.VideoContainer.MP4,
            codec=Types.VideoCodec.AUTO,
        )

        Path(os.path.join(full_output_folder, f"{base}_.txt")).write_text(interaction_id, encoding="utf-8")

        if save_json and response_json:
            try:
                payload = json.dumps(json.loads(response_json), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                payload = response_json
            Path(os.path.join(full_output_folder, f"{base}_.json")).write_text(payload, encoding="utf-8")

        return {
            "ui": {
                "text": [interaction_id],
                "images": [
                    {
                        "filename": video_file,
                        "subfolder": subfolder,
                        "type": "output",
                        "animated": [True],
                    }
                ],
            },
            "result": (video, interaction_id),
        }


NODE_CLASS_MAPPINGS = {"OGCapture": OGCapture}
NODE_DISPLAY_NAME_MAPPINGS = {"OGCapture": "OG Capture"}
