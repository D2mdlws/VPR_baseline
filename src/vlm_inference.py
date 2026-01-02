"""
VPR Baseline: VLM Inference Module
支持Qwen3-VL (vLLM本地推理)、ChatGPT和Gemini
"""

import os
import base64
import time
import json
import re
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Optional
import httpx
from PIL import Image
import io


def encode_image_base64(image_path: str) -> str:
    """将图像编码为base64"""
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def resize_image_if_needed(image_path: str, max_size: int = 512) -> str:
    """如果图像太大，调整大小并返回base64编码"""
    img = Image.open(image_path)
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.standard_b64encode(buffer.getvalue()).decode("utf-8")


class VLMBase(ABC):
    """VLM基类"""

    @abstractmethod
    def select_best_match(self, query_image_path: str, candidate_image_paths: List[str]) -> int:
        """
        从候选图像中选择与查询图像最相似的一张

        Args:
            query_image_path: 查询图像路径
            candidate_image_paths: 候选图像路径列表

        Returns:
            最佳匹配的索引 (0-based)
        """
        pass


class Qwen3VLVLLM(VLMBase):
    """使用vLLM直接加载Qwen3-VL模型进行推理"""

    def __init__(self, model_path: str, device: str = "cuda:3",
                 max_tokens: int = 512, temperature: float = 0.0,
                 gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 32768):
        self.model_path = model_path
        self.device = device
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.llm = None
        self.processor = None
        self._initialized = False

    def _lazy_init(self):
        """延迟初始化模型，仅在第一次使用时加载"""
        if self._initialized:
            return

        import os
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

        # 设置CUDA设备
        gpu_id = self.device.split(':')[-1] if ':' in self.device else '0'
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id

        from vllm import LLM, SamplingParams
        from modelscope import AutoProcessor
        from qwen_vl_utils import process_vision_info

        print(f"Loading Qwen3-VL processor from {self.model_path}...")
        self.processor = AutoProcessor.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        print(f"Loading Qwen3-VL model with vLLM on {self.device}...")
        print(f"  max_model_len: {self.max_model_len}")
        print(f"  gpu_memory_utilization: {self.gpu_memory_utilization}")
        self.llm = LLM(
            model=self.model_path,
            trust_remote_code=True,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            enforce_eager=False,
            tensor_parallel_size=1,
            seed=42,
        )

        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_k=-1,
        )

        self._initialized = True
        print("Qwen3-VL model loaded successfully!")

    def _build_vpr_prompt(self, query_image_path: str, candidate_image_paths: List[str]) -> dict:
        """构建VPR任务的prompt"""
        from qwen_vl_utils import process_vision_info

        content = []

        # 添加查询图像
        content.append({"type": "text", "text": "Query Image (night scene):"})
        content.append({"type": "image", "image": f"file://{query_image_path}"})

        # 添加候选图像
        content.append({"type": "text", "text": "\nCandidate Images from database:"})
        for i, cand_path in enumerate(candidate_image_paths):
            content.append({"type": "text", "text": f"\nCandidate {i+1}:"})
            content.append({"type": "image", "image": f"file://{cand_path}"})

        # 添加任务说明
        content.append({
            "type": "text",
            "text": f"""

Task: Visual Place Recognition
The query image shows a night-time street scene. The candidate images are daytime views from a database.
Your task is to identify which candidate image shows the SAME LOCATION as the query image.

Look for matching:
- Buildings and architecture
- Road layout and intersections
- Landmarks and signs
- Relative positions of elements

Answer with ONLY a single number (1-{len(candidate_image_paths)}) indicating which candidate best matches the query location.
Do not explain, just output the number."""
        })

        messages = [{"role": "user", "content": content}]

        # 准备vLLM输入
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=True
        )

        mm_data = {}
        if image_inputs is not None:
            mm_data['image'] = image_inputs
        if video_inputs is not None:
            mm_data['video'] = video_inputs

        return {
            'prompt': text,
            'multi_modal_data': mm_data,
            'mm_processor_kwargs': video_kwargs
        }

    def select_best_match(self, query_image_path: str, candidate_image_paths: List[str]) -> int:
        self._lazy_init()

        # 构建输入
        inputs = [self._build_vpr_prompt(query_image_path, candidate_image_paths)]

        # 运行推理
        outputs = self.llm.generate(inputs, sampling_params=self.sampling_params)

        # 解析响应
        answer = outputs[0].outputs[0].text.strip()

        # 提取数字
        numbers = re.findall(r'\d+', answer)
        if numbers:
            idx = int(numbers[0]) - 1  # 转换为0-based索引
            return max(0, min(idx, len(candidate_image_paths) - 1))
        return 0  # 默认返回第一个


class Qwen3VLVLLMServer(VLMBase):
    """通过vLLM API服务器调用Qwen3-VL模型（可选方式）"""

    def __init__(self, base_url: str, model: str = "Qwen/Qwen3-VL-30B-A3B-Thinking-FP8",
                 max_tokens: int = 512, temperature: float = 0.0):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = httpx.Client(timeout=300.0)

    def select_best_match(self, query_image_path: str, candidate_image_paths: List[str]) -> int:
        # 构建包含所有图像的消息
        content = []

        # 添加查询图像
        content.append({"type": "text", "text": "Query Image (night scene):"})
        query_b64 = resize_image_if_needed(query_image_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{query_b64}"}
        })

        # 添加候选图像
        content.append({"type": "text", "text": "\nCandidate Images from database:"})
        for i, cand_path in enumerate(candidate_image_paths):
            content.append({"type": "text", "text": f"\nCandidate {i+1}:"})
            cand_b64 = resize_image_if_needed(cand_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"}
            })

        # 添加任务说明
        content.append({
            "type": "text",
            "text": f"""

Task: Visual Place Recognition
The query image shows a night-time street scene. The candidate images are daytime views from a database.
Your task is to identify which candidate image shows the SAME LOCATION as the query image.

Look for matching:
- Buildings and architecture
- Road layout and intersections
- Landmarks and signs
- Relative positions of elements

Answer with ONLY a single number (1-{len(candidate_image_paths)}) indicating which candidate best matches the query location.
Do not explain, just output the number."""
        })

        messages = [{"role": "user", "content": content}]

        # 调用vLLM API
        response = self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }
        )
        response.raise_for_status()
        result = response.json()

        # 解析响应
        answer = result["choices"][0]["message"]["content"].strip()
        # 提取数字
        numbers = re.findall(r'\d+', answer)
        if numbers:
            idx = int(numbers[0]) - 1  # 转换为0-based索引
            return max(0, min(idx, len(candidate_image_paths) - 1))
        return 0  # 默认返回第一个


class OpenAIVLM(VLMBase):
    """OpenAI GPT-4o/GPT-4V"""

    def __init__(self, api_key: str, model: str = "gpt-4o",
                 base_url: str = "https://api.openai.com/v1",
                 rate_limit: int = 10, proxy: Optional[dict] = None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.rate_limit = rate_limit
        self.last_request_time = 0
        self.min_interval = 60.0 / rate_limit

        # 配置代理
        if proxy:
            self.client = httpx.Client(
                timeout=120.0,
                proxies=proxy
            )
        else:
            self.client = httpx.Client(timeout=120.0)

    def _rate_limit_wait(self):
        """等待以满足速率限制"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()

    def select_best_match(self, query_image_path: str, candidate_image_paths: List[str]) -> int:
        self._rate_limit_wait()

        content = []

        # 添加查询图像
        content.append({"type": "text", "text": "Query Image (night scene):"})
        query_b64 = resize_image_if_needed(query_image_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{query_b64}", "detail": "low"}
        })

        # 添加候选图像
        content.append({"type": "text", "text": "\nCandidate Images from database:"})
        for i, cand_path in enumerate(candidate_image_paths):
            content.append({"type": "text", "text": f"\nCandidate {i+1}:"})
            cand_b64 = resize_image_if_needed(cand_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}", "detail": "low"}
            })

        content.append({
            "type": "text",
            "text": f"""

Task: Visual Place Recognition
The query image shows a night-time street scene. The candidate images are daytime views from a database.
Your task is to identify which candidate image shows the SAME LOCATION as the query image.

Look for matching:
- Buildings and architecture
- Road layout and intersections
- Landmarks and signs
- Relative positions of elements

Answer with ONLY a single number (1-{len(candidate_image_paths)}) indicating which candidate best matches the query location.
Do not explain, just output the number."""
        })

        messages = [{"role": "user", "content": content}]

        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": 50,
                "temperature": 0.0,
            }
        )
        response.raise_for_status()
        result = response.json()

        answer = result["choices"][0]["message"]["content"].strip()
        import re
        numbers = re.findall(r'\d+', answer)
        if numbers:
            idx = int(numbers[0]) - 1
            return max(0, min(idx, len(candidate_image_paths) - 1))
        return 0


class GeminiVLM(VLMBase):
    """Google Gemini"""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash-exp",
                 rate_limit: int = 10, proxy: Optional[dict] = None):
        self.api_key = api_key
        self.model = model
        self.rate_limit = rate_limit
        self.last_request_time = 0
        self.min_interval = 60.0 / rate_limit

        if proxy:
            self.client = httpx.Client(timeout=120.0, proxies=proxy)
        else:
            self.client = httpx.Client(timeout=120.0)

    def _rate_limit_wait(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()

    def select_best_match(self, query_image_path: str, candidate_image_paths: List[str]) -> int:
        self._rate_limit_wait()

        parts = []

        # 添加查询图像
        parts.append({"text": "Query Image (night scene):"})
        query_b64 = resize_image_if_needed(query_image_path)
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": query_b64
            }
        })

        # 添加候选图像
        parts.append({"text": "\nCandidate Images from database:"})
        for i, cand_path in enumerate(candidate_image_paths):
            parts.append({"text": f"\nCandidate {i+1}:"})
            cand_b64 = resize_image_if_needed(cand_path)
            parts.append({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": cand_b64
                }
            })

        parts.append({
            "text": f"""

Task: Visual Place Recognition
The query image shows a night-time street scene. The candidate images are daytime views from a database.
Your task is to identify which candidate image shows the SAME LOCATION as the query image.

Look for matching:
- Buildings and architecture
- Road layout and intersections
- Landmarks and signs
- Relative positions of elements

Answer with ONLY a single number (1-{len(candidate_image_paths)}) indicating which candidate best matches the query location.
Do not explain, just output the number."""
        })

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        response = self.client.post(
            url,
            json={
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 50,
                }
            }
        )
        response.raise_for_status()
        result = response.json()

        answer = result["candidates"][0]["content"]["parts"][0]["text"].strip()
        import re
        numbers = re.findall(r'\d+', answer)
        if numbers:
            idx = int(numbers[0]) - 1
            return max(0, min(idx, len(candidate_image_paths) - 1))
        return 0


def create_vlm(vlm_type: str, config: dict) -> VLMBase:
    """工厂函数创建VLM实例"""
    proxy = None
    if 'proxy' in config:
        proxy = {
            "http://": config['proxy'].get('http'),
            "https://": config['proxy'].get('https'),
        }

    if vlm_type == "qwen":
        # 本地直接加载模型
        return Qwen3VLVLLM(
            model_path=config['vlm']['local']['model_path'],
            device=config['vlm']['local'].get('device', 'cuda:3'),
            max_tokens=config['vlm']['local'].get('max_tokens', 512),
            temperature=config['vlm']['local'].get('temperature', 0.0),
            gpu_memory_utilization=config['vlm']['local'].get('gpu_memory_utilization', 0.85),
            max_model_len=config['vlm']['local'].get('max_model_len', 32768),
        )
    elif vlm_type == "qwen_server":
        # 通过vLLM服务器API调用
        return Qwen3VLVLLMServer(
            base_url=f"http://127.0.0.1:{config['vlm']['local']['vllm_port']}",
            model=config['vlm']['local']['model_path'],
            max_tokens=config['vlm']['local'].get('max_tokens', 512),
            temperature=config['vlm']['local'].get('temperature', 0.0),
        )
    elif vlm_type == "openai":
        api_key = config['vlm']['openai'].get('api_key', os.environ.get('OPENAI_API_KEY', ''))
        return OpenAIVLM(
            api_key=api_key,
            model=config['vlm']['openai']['model'],
            base_url=config['vlm']['openai']['base_url'],
            rate_limit=config['vlm']['openai']['rate_limit'],
            proxy=proxy,
        )
    elif vlm_type == "gemini":
        api_key = config['vlm']['gemini'].get('api_key', os.environ.get('GEMINI_API_KEY', ''))
        return GeminiVLM(
            api_key=api_key,
            model=config['vlm']['gemini']['model'],
            rate_limit=config['vlm']['gemini']['rate_limit'],
            proxy=proxy,
        )
    else:
        raise ValueError(f"Unknown VLM type: {vlm_type}. Valid options: qwen, qwen_server, openai, gemini")
