import importlib.util
import json
import platform
import shutil
import subprocess
import sys


def command_output(command):
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, *command[1:]],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return (result.stdout or result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def inspect_environment():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "transformers", "accelerate", "datasets", "peft", "bitsandbytes")
        },
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
    }
    if report["packages"]["torch"]:
        try:
            import torch
            report["torch_version"] = torch.__version__
            report["cuda_build"] = torch.version.cuda
            report["cuda_available"] = torch.cuda.is_available()
            if report["cuda_available"]:
                properties = torch.cuda.get_device_properties(0)
                report["gpu_name"] = properties.name
                report["gpu_vram_gb"] = round(properties.total_memory / (1024 ** 3), 2)
        except Exception as exc:
            report["torch_error"] = str(exc)

    missing = [name for name, installed in report["packages"].items() if not installed and name != "bitsandbytes"]
    if missing:
        report["readiness"] = "missing_ml_dependencies"
        report["next_step"] = "Install a PyTorch build from the official PyTorch selector, then install requirements-ml.txt."
    elif not report["cuda_available"]:
        report["readiness"] = "cpu_only_or_cuda_unavailable"
        report["next_step"] = "Check the NVIDIA driver and install a CUDA-enabled PyTorch build before model loading."
    elif report["gpu_vram_gb"] and report["gpu_vram_gb"] <= 8.5 and platform.system() == "Windows":
        report["readiness"] = "gpu_detected_8gb_native_windows"
        report["next_step"] = "Try baseline inference first. For memory-efficient 4-bit QLoRA, use WSL2/Linux; native Windows standard LoRA may be attempted only after a successful model-load test."
    else:
        report["readiness"] = "gpu_detected"
        report["next_step"] = "Run the base-model evaluation before starting training."
    return report


def main():
    report = inspect_environment()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
