import os
import random
import re
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def auto_device(device: Optional[str] = None) -> torch.device:
    if device not in (None, "auto"):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def _last_boxed_content(text: str) -> Optional[str]:
    """Return the content of the last \\boxed{...}, matching nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth, j = 1, i
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    if depth != 0:
        return None
    return text[i : j - 1]


# this is to extract answer in \boxed{}
def extract_gsm8k_answer(text: str) -> Optional[str]:
    content = _last_boxed_content(text)
    if content is not None:
        cleaned = content.replace(",", "").replace("\\,", "").replace("\\!", "")
        number = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
        return number.group(0) if number else content.strip()

    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    if numbers:
        return numbers[-1]
    return None


def extract_gold(text: str) -> Optional[str]:
    match = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", text)
    return match.group(1) if match else None


_NUM_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def normalize_answer(ans: Optional[str]) -> Optional[str]:
    if ans is None:
        return None
    out = ans.strip().lower()
    out = re.sub(r"\\text\{([^}]*)\}", r"\1", out)  # \text{B} -> b
    out = out.replace("$", "").replace("\\,", "").strip()
    out = out.strip("()[] ").rstrip(".").strip()
    num = out.replace(",", "")
    if _NUM_RE.match(num):
        # "18.0" -> "18", "+5" -> "5"; keep real decimals as-is
        try:
            value = float(num)
            return str(int(value)) if value == int(value) else num
        except (ValueError, OverflowError):
            return num
    return out


def extract_markdown_python_block(text: str) -> Optional[str]:
    pattern = r"```python(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return None


# to run python
import traceback
from multiprocessing import Process, Manager


def _exec_worker(ns, code):
    # module level so that it is picklable under the "spawn" start method (Windows/macOS)
    try:
        local_ns = {}
        exec(code, local_ns)
        ns['ok'] = True
        ns['error'] = None
    except Exception:
        ns['ok'] = False
        ns['error'] = traceback.format_exc()


def run_with_timeout(code, timeout):
    with Manager() as manager:
        ns = manager.dict()
        p = Process(target=_exec_worker, args=(ns, code))
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.terminate()
            ns['ok'] = False
            ns['error'] = f"TimeoutError: Execution exceeded {timeout} seconds"
        return ns.get('ok', False), ns.get('error', None)
