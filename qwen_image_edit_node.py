import io
import json
import os
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


API_BASE = "https://platform.wuli.art/api/v1/platform"
TERMINAL_FAILURE_STATES = {"FAILED", "REVIEW_FAILED", "REVIEWFAILED", "TIMEOUT", "CANCELLED"}


class WuliQwenImageEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_token": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "dynamicPrompts": False,
                        "tooltip": "Wuli API token. Leave empty to use WULI_API_TOKEN env var.",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                    },
                ),
                "negative_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                    },
                ),
                "mode": (["auto", "txt2img", "img2img"], {"default": "auto"}),
                "model_name": (["Qwen Image 2.0", "Qwen Image Turbo"], {"default": "Qwen Image 2.0"}),
                "aspect_ratio": (
                    ["1:1", "4:3", "3:2", "16:9", "21:9", "3:4", "2:3", "9:16", "9:21"],
                    {"default": "1:1"},
                ),
                "resolution": (["2K", "4K"], {"default": "2K"}),
                "n": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "optimize_prompt": ("BOOLEAN", {"default": True}),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 2147483647,
                        "step": 1,
                        "tooltip": "-1 means random seed",
                    },
                ),
                "poll_interval": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 15.0, "step": 0.5}),
                "timeout_seconds": ("INT", {"default": 300, "min": 10, "max": 1800, "step": 10}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "urls", "record_id")
    FUNCTION = "generate"
    CATEGORY = "Wuli"

    def _api_request(
        self,
        method: str,
        path_or_url: str,
        token: str,
        data: Optional[Dict[str, Any]] = None,
        content_type: str = "application/json",
    ) -> Dict[str, Any]:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            url = path_or_url
        else:
            url = f"{API_BASE}{path_or_url}"

        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

        body = None
        if data is not None:
            if content_type == "application/json":
                body = json.dumps(data).encode("utf-8")
            else:
                body = data
            headers["Content-Type"] = content_type

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                content = resp.read().decode("utf-8")
                return json.loads(content)
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {err.code} when calling {url}: {raw}") from err
        except urllib.error.URLError as err:
            raise RuntimeError(f"Network error when calling {url}: {err.reason}") from err

    def _tensor_to_png_bytes(self, image_tensor: torch.Tensor) -> bytes:
        if image_tensor.ndim == 4:
            image_tensor = image_tensor[0]

        image_np = image_tensor.detach().cpu().numpy()
        image_np = np.clip(image_np, 0.0, 1.0)
        image_np = (image_np * 255.0).astype(np.uint8)

        if image_np.shape[-1] == 4:
            pil_img = Image.fromarray(image_np, mode="RGBA")
        elif image_np.shape[-1] == 1:
            pil_img = Image.fromarray(image_np[:, :, 0], mode="L")
        else:
            pil_img = Image.fromarray(image_np[:, :, :3], mode="RGB")

        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        return buffer.getvalue()

    def _upload_tensor_image(self, image_tensor: torch.Tensor, token: str, idx: int) -> str:
        filename = urllib.parse.quote(f"comfyui_ref_{int(time.time())}_{idx}.png")
        upload_meta = self._api_request("GET", f"/image/getUploadUrl?filename={filename}", token)
        if not upload_meta.get("success"):
            raise RuntimeError(f"Failed to get upload URL: {json.dumps(upload_meta, ensure_ascii=False)}")

        upload_url = upload_meta["data"]["uploadUrl"]
        png_data = self._tensor_to_png_bytes(image_tensor)

        put_req = urllib.request.Request(upload_url, data=png_data, method="PUT")
        put_req.add_header("Content-Type", "application/octet-stream")
        try:
            with urllib.request.urlopen(put_req, timeout=120):
                pass
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Upload failed for ref_image_{idx}: HTTP {err.code}, {raw}") from err

        parsed = urllib.parse.urlparse(upload_url)
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    def _download_image_to_tensor(self, url: str) -> torch.Tensor:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=120) as resp:
            img_bytes = resp.read()

        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.array(pil_img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)
        return tensor

    def _normalize_batch_sizes(self, image_tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        if not image_tensors:
            return image_tensors

        first = image_tensors[0]
        _, target_h, target_w, _ = first.shape
        normalized: List[torch.Tensor] = []

        for tensor in image_tensors:
            _, h, w, _ = tensor.shape
            if h == target_h and w == target_w:
                normalized.append(tensor)
                continue

            pil_img = Image.fromarray((tensor[0].numpy() * 255.0).astype(np.uint8), mode="RGB")
            pil_img = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            arr = np.array(pil_img).astype(np.float32) / 255.0
            normalized.append(torch.from_numpy(arr).unsqueeze(0))

        return normalized

    def _get_no_watermark_url(self, task_id: str, token: str) -> Optional[str]:
        resp = self._api_request(
            "POST",
            "/predict/noWatermarkImage",
            token,
            data={"taskId": task_id},
        )
        if resp.get("success"):
            return resp.get("data", {}).get("url")
        return None

    def _poll_until_done(
        self,
        record_id: str,
        token: str,
        poll_interval: float,
        timeout_seconds: int,
    ) -> Dict[str, Any]:
        started = time.time()
        while True:
            query = self._api_request(
                "GET",
                f"/predict/query?recordId={urllib.parse.quote(record_id)}",
                token,
            )
            if not query.get("success"):
                raise RuntimeError(f"Query failed: {json.dumps(query, ensure_ascii=False)}")

            data = query.get("data", {})
            status = data.get("recordStatus", "UNKNOWN")
            if status == "SUCCEED":
                return data

            if status in TERMINAL_FAILURE_STATES:
                details = []
                for item in data.get("results", []):
                    msg = item.get("errorMsg")
                    if msg:
                        details.append(msg)
                detail_text = " | ".join(details) if details else "No extra error details"
                raise RuntimeError(f"Generation failed with status {status}: {detail_text}")

            if time.time() - started > timeout_seconds:
                raise RuntimeError(f"Generation timed out after {timeout_seconds} seconds")

            time.sleep(poll_interval)

    def generate(
        self,
        api_token: str,
        prompt: str,
        negative_prompt: str,
        mode: str,
        model_name: str,
        aspect_ratio: str,
        resolution: str,
        n: int,
        optimize_prompt: bool,
        seed: int,
        poll_interval: float,
        timeout_seconds: int,
        ref_image_1: Optional[torch.Tensor] = None,
        ref_image_2: Optional[torch.Tensor] = None,
        ref_image_3: Optional[torch.Tensor] = None,
        ref_image_4: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, str, str]:
        token = (api_token or "").strip() or os.environ.get("WULI_API_TOKEN", "").strip()
        if not token:
            raise RuntimeError("Missing API token. Provide api_token input or set WULI_API_TOKEN.")

        all_refs = [img for img in [ref_image_1, ref_image_2, ref_image_3, ref_image_4] if img is not None]
        if len(all_refs) > 4:
            raise RuntimeError("At most 4 reference images are supported.")

        if mode == "txt2img":
            predict_type = "TXT_2_IMG"
            refs: List[torch.Tensor] = []
        elif mode == "img2img":
            predict_type = "REF_2_IMG"
            refs = all_refs
            if not refs:
                raise RuntimeError("mode=img2img requires at least one reference image")
        else:
            refs = all_refs
            predict_type = "REF_2_IMG" if refs else "TXT_2_IMG"

        input_image_list: List[Dict[str, str]] = []
        for idx, ref_tensor in enumerate(refs, start=1):
            ref_url = self._upload_tensor_image(ref_tensor, token, idx)
            input_image_list.append({"imageUrl": ref_url})

        body: Dict[str, Any] = {
            "modelName": model_name,
            "prompt": prompt,
            "mediaType": "IMAGE",
            "predictType": predict_type,
            "aspectRatio": aspect_ratio,
            "resolution": resolution,
            "n": n,
            "optimizePrompt": optimize_prompt,
        }

        if input_image_list:
            body["inputImageList"] = input_image_list
        if negative_prompt.strip():
            body["negativePrompt"] = negative_prompt
        if seed >= 0:
            body["seed"] = seed

        submit_resp = self._api_request("POST", "/predict/submit", token, data=body)
        if not submit_resp.get("success"):
            raise RuntimeError(f"Submit failed: {json.dumps(submit_resp, ensure_ascii=False)}")

        record_id = submit_resp.get("data", {}).get("recordId")
        if not record_id:
            raise RuntimeError(f"Missing recordId in submit response: {json.dumps(submit_resp, ensure_ascii=False)}")

        result_data = self._poll_until_done(record_id, token, poll_interval, timeout_seconds)
        results = result_data.get("results", [])
        if not results:
            raise RuntimeError("No image result returned from API")

        image_urls: List[str] = []
        image_tensors: List[torch.Tensor] = []

        for item in results:
            fallback_url = item.get("imageUrl")
            task_id = item.get("taskId")
            no_watermark_url = None
            if task_id:
                try:
                    no_watermark_url = self._get_no_watermark_url(task_id, token)
                except Exception:
                    no_watermark_url = None
            final_url = no_watermark_url or fallback_url

            if not final_url:
                continue

            image_urls.append(final_url)
            image_tensors.append(self._download_image_to_tensor(final_url))

        if not image_tensors:
            raise RuntimeError("API returned results but no downloadable image URL was found")

        image_tensors = self._normalize_batch_sizes(image_tensors)
        output_batch = torch.cat(image_tensors, dim=0)

        return output_batch, "\n".join(image_urls), record_id


NODE_CLASS_MAPPINGS = {
    "WuliQwenImageEdit": WuliQwenImageEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WuliQwenImageEdit": "Wuli Qwen Image Edit 2.0",
}
