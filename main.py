import platform
import subprocess
import sys

import psutil
import torch
import torchvision


def get_cpu_name():
    system = platform.system()

    if system == "Windows":
        name = _query_windows_registry_cpu_name()
        return name or platform.processor()

    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
        except Exception:
            return platform.processor()

    elif system == "Darwin":
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], universal_newlines=True
            ).strip()
            return output
        except Exception:
            return platform.processor()

    return platform.processor()


def _query_windows_registry_cpu_name():
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0")
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return value.strip()
    except Exception:
        return None


def print_system_config() -> None:
    print("=" * 60)
    print("System & PyTorch Configuration")
    print("=" * 60)

    # System Info
    print(f"Python Version:  {sys.version.split()[0]}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"TorchVision Ver: {torchvision.__version__}")
    print(f"OS:              {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Architecture:    {platform.machine()}")
    print(f"Processor:       {get_cpu_name()}")
    print(f"CPU Cores:       {psutil.cpu_count(logical=False)} Physical / {psutil.cpu_count(logical=True)} Logical")
    print(f"RAM:             {psutil.virtual_memory().total / (1024**3):.2f} GB")
    print(f"CUDA Available:  {torch.cuda.is_available()}")

    # Device Check
    if torch.cuda.is_available():
        try:
            device_idx: int = torch.cuda.current_device()

            # ---------------------------------------------------------
            # 1. Hardware Information
            # ---------------------------------------------------------
            print("-" * 60)
            print("Hardware Status")
            print("-" * 60)
            print(f"Device Index:      {device_idx}")
            print(f"Device Count:      {torch.cuda.device_count()}")
            print(f"Device Name:       {torch.cuda.get_device_name(device_idx)}")
            print(f"CUDA Driver Ver:   {torch.version.cuda}")
            print(
                f"cuDNN Version:     {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}"
            )

            # Compute Capability
            capability: tuple[int, int] = torch.cuda.get_device_capability(device_idx)
            print(f"Compute Cap:       {capability[0]}.{capability[1]}")

            # VRAM
            free_mem, total_mem = torch.cuda.mem_get_info(device_idx)
            gb: float = 1024**3
            used_mem = total_mem - free_mem
            print(
                f"VRAM Status:       {free_mem / gb:.2f} GB Free / {used_mem / gb:.2f} GB Used / {total_mem / gb:.2f} GB Total"
            )
            print(f"VRAM Usage:        {(used_mem / total_mem) * 100:.1f}%")

            # ---------------------------------------------------------
            # 2. CUDA Backend (General Matrix Math)
            # ---------------------------------------------------------
            print("-" * 60)
            print("CUDA Backend (Matrix Multiplication)")
            print("-" * 60)
            # Controls precision for Linear Layers (MatMul)
            print(f"TF32 (MatMul):     {torch.backends.cuda.matmul.allow_tf32}")
            print(f"FP16 Reduced:      {torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}")
            print(f"BF16 Supported:    {torch.cuda.is_bf16_supported()}")

            # Flash Attention Support Check
            if hasattr(torch.backends.cuda, "flash_sdp_enabled"):
                print(f"Flash SDP Enabled: {torch.backends.cuda.flash_sdp_enabled()}")
            if hasattr(torch.backends.cuda, "mem_efficient_sdp_enabled"):
                print(f"Mem Eff SDP:       {torch.backends.cuda.mem_efficient_sdp_enabled()}")
            if hasattr(torch.backends.cuda, "math_sdp_enabled"):
                print(f"Math SDP:          {torch.backends.cuda.math_sdp_enabled()}")

            # ---------------------------------------------------------
            # 3. cuDNN Backend (Convolutions & Primitives)
            # ---------------------------------------------------------
            print("-" * 60)
            print("cuDNN Backend (Convolutions)")
            print("-" * 60)

            version: int = torch.backends.cudnn.version()
            print(f"cuDNN Version:     {version}")
            print(f"cuDNN Enabled:     {torch.backends.cudnn.enabled}")

            # Controls precision for Convolutions
            print(f"TF32 (cuDNN):      {torch.backends.cudnn.allow_tf32}")

            # Heuristics settings
            print(f"Benchmark:         {torch.backends.cudnn.benchmark}")
            print(f"Deterministic:     {torch.backends.cudnn.deterministic}")

        except (AttributeError, RuntimeError) as e:
            print(f"Error retrieving CUDA/cuDNN details: {e}")

    else:
        print("-" * 60)
        print("No GPU/CUDA Detected")
        print("-" * 60)

    print("=" * 60)


if __name__ == "__main__":
    print_system_config()
